#pragma once

// JSON Guard: keeps tool-call arguments and `response_format` replies inside their JSON schema.
//
// A compiled schema is matched byte by byte with a small pushdown matcher, so any tokenization is
// accepted and no vocabulary-sized mask is needed: only tokens the model actually proposes are
// checked. Header-only, no CUDA: unit-tested in tests/test_json_guard.cpp.
//
// The matcher never rejects a value the schema allows. Keywords it does not model (pattern, format,
// minimum, allOf with several parts, ...) are treated as "no restriction", so output is always
// valid JSON of the right shape, but those keywords are not enforced.

#include "json_min.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chonk {

class JsonGrammar {
public:
    enum TypeBit : uint8_t { kObject = 1, kArray = 2, kString = 4, kNumber = 8, kInteger = 16, kBool = 32, kNull = 64, kAll = 127 };
    struct Prop { std::string key; int node = 0; bool required = false; };
    struct Node {
        uint8_t types = kAll;
        std::vector<std::string> literals; // enum / const, in serialized form
        std::vector<Prop> props;
        bool additional = true;
        int additional_node = 0;
        int items = 0;
        int64_t min_items = 0, max_items = -1;
        std::vector<int> alts;             // anyOf / oneOf
    };

    // Node 0 accepts any JSON value.
    JsonGrammar() : nodes_(1) {}
    static std::shared_ptr<const JsonGrammar> compile(const json::Value& schema) {
        auto g = std::make_shared<JsonGrammar>();
        g->doc_ = &schema;
        g->root_ = g->add(schema, 0);
        g->doc_ = nullptr;
        g->refs_.clear();
        return g;
    }
    // `response_format: {"type": "json_object"}` and tools without parameters.
    static std::shared_ptr<const JsonGrammar> any_object() {
        auto g = std::make_shared<JsonGrammar>();
        g->nodes_.emplace_back();
        g->nodes_.back().types = kObject;
        g->root_ = 1;
        return g;
    }

    const Node& node(int i) const { return nodes_[static_cast<size_t>(i)]; }
    int root() const { return root_; }

    static std::string quote(std::string_view s) {
        std::string out = "\"";
        static constexpr char kHex[] = "0123456789abcdef";
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                default:
                    if (c < 0x20) { out += "\\u00"; out += kHex[c >> 4]; out += kHex[c & 15]; }
                    else out += static_cast<char>(c);
            }
        }
        return out += '"';
    }

private:
    static constexpr int kMaxDepth = 64;

    static uint8_t type_bit(const std::string& t) {
        if (t == "object") return kObject;
        if (t == "array") return kArray;
        if (t == "string") return kString;
        if (t == "number") return kNumber | kInteger;
        if (t == "integer") return kInteger;
        if (t == "boolean") return kBool;
        if (t == "null") return kNull;
        return kAll;
    }

    const json::Value* resolve(const std::string& ref) const {
        if (ref.empty() || ref[0] != '#') return nullptr;
        const json::Value* v = doc_;
        size_t i = 1;
        while (v && i < ref.size()) {
            if (ref[i] != '/') return nullptr;
            const size_t e = std::min(ref.find('/', i + 1), ref.size());
            std::string part = ref.substr(i + 1, e - i - 1);
            for (size_t k; (k = part.find("~1")) != std::string::npos;) part.replace(k, 2, "/");
            for (size_t k; (k = part.find("~0")) != std::string::npos;) part.replace(k, 2, "~");
            v = v->get(part);
            i = e;
        }
        return v;
    }

    static void add_literal(Node& n, const json::Value& v) {
        switch (v.type) {
            case json::Type::String: n.literals.push_back(quote(v.s_val)); break;
            case json::Type::Bool:   n.literals.push_back(v.b_val ? "true" : "false"); break;
            case json::Type::Null:   n.literals.push_back("null"); break;
            case json::Type::Int:    n.literals.push_back(std::to_string(v.i_val)); break;
            // Several spellings are possible for these: restrict the type only.
            case json::Type::Float:  n.types |= kNumber | kInteger; break;
            case json::Type::Array:  n.types |= kArray; break;
            case json::Type::Object: n.types |= kObject; break;
        }
    }

    int add(const json::Value& s, int depth) {
        if (!s.is_object() || s.o_val.empty() || depth > kMaxDepth) return 0;
        if (const auto* r = s.get("$ref"); r && r->is_string()) {
            if (auto it = refs_.find(r->s_val); it != refs_.end()) return it->second;
            const json::Value* target = resolve(r->s_val);
            if (!target || !target->is_object() || target == &s) return 0;
            const int id = static_cast<int>(nodes_.size());
            nodes_.emplace_back();          // reserve first: the target may refer to itself
            refs_[r->s_val] = id;
            const int real = add(*target, depth + 1);
            Node alias;
            alias.types = 0;
            alias.alts.push_back(real);
            nodes_[static_cast<size_t>(id)] = std::move(alias);
            return id;
        }
        if (const auto* all = s.get("allOf"); all && all->is_array()) {
            return all->a_val.size() == 1 && !s.has("properties") ? add(all->a_val[0], depth + 1) : 0;
        }
        Node n;
        for (const char* k : {"anyOf", "oneOf"}) {
            const auto* alts = s.get(k);
            if (!alts || !alts->is_array() || alts->a_val.empty()) continue;
            n.types = 0;
            for (const auto& a : alts->a_val) {
                const int id = add(a, depth + 1);
                if (id == 0) return 0;
                n.alts.push_back(id);
            }
            return push(std::move(n));
        }
        const auto* en = s.get("enum");
        const auto* co = s.get("const");
        if ((en && en->is_array() && !en->a_val.empty()) || co) {
            n.types = 0;
            if (co) add_literal(n, *co);
            else for (const auto& v : en->a_val) add_literal(n, v);
            return push(std::move(n));
        }
        if (const auto* t = s.get("type")) {
            if (t->is_string()) n.types = type_bit(t->s_val);
            else if (t->is_array() && !t->a_val.empty()) {
                n.types = 0;
                for (const auto& x : t->a_val) n.types |= type_bit(x.as_string_or(""));
            }
        } else if (s.has("properties")) {
            n.types = kObject;
        } else if (s.has("items")) {
            n.types = kArray;
        }
        if (const auto* nl = s.get("nullable"); nl && nl->as_bool()) n.types |= kNull;
        if (const auto* ps = s.get("properties"); ps && ps->is_object()) {
            for (const auto& [k, v] : ps->o_val) {
                const int id = add(v, depth + 1);
                n.props.push_back(Prop{k, id, false});
            }
        }
        if (const auto* rq = s.get("required"); rq && rq->is_array()) {
            for (const auto& r : rq->a_val) {
                if (!r.is_string()) continue;
                auto it = std::find_if(n.props.begin(), n.props.end(), [&](const Prop& p) { return p.key == r.s_val; });
                if (it == n.props.end()) n.props.push_back(Prop{r.s_val, 0, true});
                else it->required = true;
            }
        }
        for (auto& p : n.props) p.key = quote(p.key).substr(1); // raw form incl. the closing quote
        std::sort(n.props.begin(), n.props.end(), [](const Prop& a, const Prop& b) { return a.key < b.key; });
        if (const auto* ap = s.get("additionalProperties")) {
            if (ap->is_bool()) n.additional = ap->b_val;
            else n.additional_node = add(*ap, depth + 1);
        }
        if (s.has("patternProperties")) { n.additional = true; n.additional_node = 0; }
        if (const auto* it = s.get("items")) n.items = add(*it, depth + 1);
        if (const auto* m = s.get("minItems")) n.min_items = std::max<int64_t>(0, m->as_int());
        if (const auto* m = s.get("maxItems"); m && m->is_number()) n.max_items = m->as_int();
        return push(std::move(n));
    }

    int push(Node n) {
        nodes_.push_back(std::move(n));
        return static_cast<int>(nodes_.size()) - 1;
    }

    std::vector<Node> nodes_;
    int root_ = 0;
    const json::Value* doc_ = nullptr;
    std::unordered_map<std::string, int> refs_;
};

// Incremental matcher. Holds a set of stacks because anyOf branches can share a prefix.
class JsonMatcher {
public:
    void reset(std::shared_ptr<const JsonGrammar> g) {
        g_ = std::move(g);
        states_.clear();
        fresh_ = true;
        if (g_) states_.push_back(State{{Frame::value(g_->root())}, 0});
    }
    bool fresh() const { return fresh_; }

    // Advance over `bytes`; on failure the matcher is left unchanged.
    bool accept(std::string_view bytes) {
        std::vector<State> cur;
        if (!run(bytes, cur)) return false;
        states_ = std::move(cur);
        fresh_ = false;
        return true;
    }
    bool would_accept(std::string_view bytes) const {
        std::vector<State> cur;
        return run(bytes, cur);
    }
    // A whole value has been read (a number may still be extended).
    bool complete() const {
        return std::any_of(states_.begin(), states_.end(), [&](const State& s) {
            return s.stack.empty() || (s.stack.size() == 1 && ended(s.stack.back()));
        });
    }

private:
    // A whitespace run may hold one newline plus indentation, and the value starts almost at once.
    // This keeps pretty-printing and stops blank-space loops.
    static constexpr int kMaxWhitespace = 64, kMaxLeadingWhitespace = 2, kNewlineSeen = 1000;
    // Longest number written; integers stay inside int64 and exponents inside double.
    static constexpr int kMaxDigits = 32, kMaxIntDigits = 18, kMaxExpDigits = 2;
    static constexpr size_t kMaxStates = 64;

    enum class Phase : uint8_t { Value, Literal, Keyword, String, Number, ObjFirst, ObjKey, InKey, Colon, ObjNext, ArrFirst, ArrNext };
    struct Frame {
        int node = 0;
        Phase phase = Phase::Value;
        int pos = 0;                 // escape state in strings, DFA state in numbers, offset in keywords
        int64_t count = 0;           // array items, number length
        std::string text;            // current key, literal or keyword
        std::vector<uint8_t> used;   // properties already written
        static Frame value(int node) { Frame f; f.node = node; return f; }
    };
    struct State { std::vector<Frame> stack; int ws = 0; };

    static bool is_ws(unsigned char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

    bool run(std::string_view bytes, std::vector<State>& cur) const {
        if (!g_ || bytes.empty()) return false;
        std::vector<State> next;
        const std::vector<State>* from = &states_;
        for (unsigned char c : bytes) {
            next.clear();
            for (const State& s : *from) {
                if (next.size() >= kMaxStates) break;
                step(s, c, next);
            }
            if (next.empty()) return false;
            cur.swap(next);
            from = &cur;
        }
        return true;
    }

    bool ended(const Frame& f) const {
        if (f.phase == Phase::Number) return f.pos == 1 || f.pos == 2 || f.pos == 4 || f.pos == 7;
        if (f.phase == Phase::Literal) {
            const auto& l = g_->node(f.node).literals;
            return std::find(l.begin(), l.end(), f.text) != l.end();
        }
        return false;
    }

    // String body shared by values and keys. Returns -1 reject, 0 continue, 1 closing quote.
    static int string_byte(int& esc, unsigned char c) {
        if (esc == 1) {
            if (c == 'u') { esc = 2; return 0; }
            esc = 0;
            return std::string_view("\"\\/bfnrt").find(static_cast<char>(c)) == std::string_view::npos ? -1 : 0;
        }
        if (esc >= 2) {
            const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            if (!hex) return -1;
            esc = esc == 5 ? 0 : esc + 1;
            return 0;
        }
        if (c == '\\') { esc = 1; return 0; }
        if (c == '"') return 1;
        return c < 0x20 ? -1 : 0;
    }

    static bool number_byte(Frame& f, unsigned char c, bool integer_only) {
        const bool d = c >= '0' && c <= '9';
        if (f.count >= (integer_only ? kMaxIntDigits : kMaxDigits)) return false;
        int to = -1;
        switch (f.pos) {
            case 0: to = c == '0' ? 1 : d ? 2 : -1; break;
            case 1: to = c == '.' ? 3 : (c == 'e' || c == 'E') ? 5 : -1; break;
            case 2: to = d ? 2 : c == '.' ? 3 : (c == 'e' || c == 'E') ? 5 : -1; break;
            case 3: to = d ? 4 : -1; break;
            case 4: to = d ? 4 : (c == 'e' || c == 'E') ? 5 : -1; break;
            case 5: to = (c == '+' || c == '-') ? 6 : d ? 7 : -1; break;
            case 6: to = d ? 7 : -1; break;
            case 7: to = d && f.text.size() < kMaxExpDigits ? 7 : -1; break;
        }
        if (to < 0 || (integer_only && to >= 3)) return false;
        f.pos = to;
        ++f.count;
        if (to == 7) f.text += 'x'; // exponent length
        return true;
    }

    bool required_done(const Frame& f) const {
        const auto& ps = g_->node(f.node).props;
        for (size_t i = 0; i < ps.size(); ++i) if (ps[i].required && !f.used[i]) return false;
        return true;
    }

    void step(const State& s, unsigned char c, std::vector<State>& out) const {
        if (s.stack.empty()) return; // value finished: nothing may follow
        const Frame& top = s.stack.back();
        const JsonGrammar::Node& n = g_->node(top.node);
        auto with = [&](auto&& edit) { State t = s; t.ws = 0; if (edit(t)) out.push_back(std::move(t)); };
        auto pop = [](State& t) { t.stack.pop_back(); return true; };
        auto pop_and_retry = [&] { State t = s; t.stack.pop_back(); t.ws = 0; step(t, c, out); };

        const bool structural = top.phase == Phase::Value || top.phase == Phase::ObjFirst || top.phase == Phase::ObjKey ||
                                top.phase == Phase::Colon || top.phase == Phase::ObjNext || top.phase == Phase::ArrFirst ||
                                top.phase == Phase::ArrNext;
        if (structural && is_ws(c)) {
            const bool leading = s.stack.size() == 1 && top.phase == Phase::Value;
            if (s.ws % kNewlineSeen >= (leading ? kMaxLeadingWhitespace : kMaxWhitespace)) return;
            if (c == '\n' && s.ws >= kNewlineSeen) return;
            State t = s;
            t.ws += c == '\n' ? 1 + kNewlineSeen : 1;
            out.push_back(std::move(t));
            return;
        }
        switch (top.phase) {
            case Phase::Value: {
                for (int a : n.alts) {
                    State t = s; t.stack.back().node = a; step(t, c, out);
                }
                if (std::any_of(n.literals.begin(), n.literals.end(), [&](const std::string& l) { return static_cast<unsigned char>(l[0]) == c; })) {
                    with([&](State& t) { auto& f = t.stack.back(); f.phase = Phase::Literal; f.text.assign(1, static_cast<char>(c)); return true; });
                }
                if (c == '"' && (n.types & JsonGrammar::kString)) with([&](State& t) { t.stack.back().phase = Phase::String; return true; });
                if (c == '{' && (n.types & JsonGrammar::kObject)) with([&](State& t) { auto& f = t.stack.back(); f.phase = Phase::ObjFirst; f.used.assign(n.props.size(), 0); return true; });
                if (c == '[' && (n.types & JsonGrammar::kArray)) with([&](State& t) { t.stack.back().phase = Phase::ArrFirst; return true; });
                if ((c == '-' || (c >= '0' && c <= '9')) && (n.types & (JsonGrammar::kNumber | JsonGrammar::kInteger))) {
                    with([&](State& t) { auto& f = t.stack.back(); f.phase = Phase::Number; f.pos = c == '-' ? 0 : c == '0' ? 1 : 2; f.count = 1; return true; });
                }
                const char* kw = (n.types & JsonGrammar::kBool) && c == 't' ? "true" : (n.types & JsonGrammar::kBool) && c == 'f' ? "false"
                               : (n.types & JsonGrammar::kNull) && c == 'n' ? "null" : nullptr;
                if (kw) with([&](State& t) { auto& f = t.stack.back(); f.phase = Phase::Keyword; f.text = kw; f.pos = 1; return true; });
                return;
            }
            case Phase::Literal: {
                const std::string ext = top.text + static_cast<char>(c);
                bool prefix = false, exact = false, longer = false;
                for (const auto& l : n.literals) {
                    if (l.compare(0, ext.size(), ext) != 0) continue;
                    prefix = true;
                    (l.size() == ext.size() ? exact : longer) = true;
                }
                if (prefix) with([&](State& t) { if (exact && !longer) return pop(t); t.stack.back().text = ext; return true; });
                else if (ended(top)) pop_and_retry();
                return;
            }
            case Phase::Keyword:
                if (static_cast<unsigned char>(top.text[static_cast<size_t>(top.pos)]) != c) return;
                with([&](State& t) { auto& f = t.stack.back(); return ++f.pos == static_cast<int>(f.text.size()) ? pop(t) : true; });
                return;
            case Phase::String:
                with([&](State& t) { const int r = string_byte(t.stack.back().pos, c); return r < 0 ? false : r == 1 ? pop(t) : true; });
                return;
            case Phase::Number: {
                State t = s;
                t.ws = 0;
                if (number_byte(t.stack.back(), c, !(n.types & JsonGrammar::kNumber))) out.push_back(std::move(t));
                else if (ended(top)) pop_and_retry();
                return;
            }
            case Phase::ObjFirst:
            case Phase::ObjKey:
                if (c == '"') with([&](State& t) { auto& f = t.stack.back(); f.phase = Phase::InKey; f.pos = 0; f.text.clear(); return true; });
                else if (c == '}' && top.phase == Phase::ObjFirst && required_done(top)) with(pop);
                return;
            case Phase::InKey:
                with([&](State& t) {
                    auto& f = t.stack.back();
                    const int r = string_byte(f.pos, c);
                    if (r < 0) return false;
                    f.text += static_cast<char>(c);
                    bool open = n.additional;
                    int child = n.additional_node;
                    for (size_t i = 0; i < n.props.size(); ++i) {
                        if (r == 1 ? n.props[i].key != f.text : n.props[i].key.compare(0, f.text.size(), f.text) != 0) continue;
                        if (r == 1) {
                            if (f.used[i]) return false; // duplicate key
                            f.used[i] = 1;
                            child = n.props[i].node;
                            open = true;
                        } else if (!f.used[i]) {
                            open = true;
                        }
                    }
                    if (!open) return false;
                    if (r == 1) { f.phase = Phase::Colon; f.pos = child; f.text.clear(); }
                    return true;
                });
                return;
            case Phase::Colon:
                if (c == ':') with([&](State& t) { auto& f = t.stack.back(); const int child = f.pos; f.phase = Phase::ObjNext; f.pos = 0; t.stack.push_back(Frame::value(child)); return true; });
                return;
            case Phase::ObjNext:
                if (c == '}' && required_done(top)) with(pop);
                if (c == ',' && (n.additional || std::find(top.used.begin(), top.used.end(), 0) != top.used.end())) {
                    with([&](State& t) { t.stack.back().phase = Phase::ObjKey; return true; });
                }
                return;
            case Phase::ArrFirst:
                if (c == ']') { if (n.min_items == 0) with(pop); return; }
                if (n.max_items == 0) return;
                { State t = s; t.ws = 0; auto& f = t.stack.back(); f.phase = Phase::ArrNext; f.count = 1; t.stack.push_back(Frame::value(n.items)); step(t, c, out); }
                return;
            case Phase::ArrNext:
                if (c == ']' && top.count >= n.min_items) with(pop);
                if (c == ',' && (n.max_items < 0 || top.count < n.max_items)) {
                    with([&](State& t) { ++t.stack.back().count; t.stack.push_back(Frame::value(n.items)); return true; });
                }
                return;
        }
    }

    std::shared_ptr<const JsonGrammar> g_;
    std::vector<State> states_;
    bool fresh_ = true;
};

// What one request constrains.
struct JsonConstraints {
    std::unordered_map<std::string, std::shared_ptr<const JsonGrammar>> tool_args; // by tool name
    std::shared_ptr<const JsonGrammar> response;                                  // null: free text
    bool starts_in_think = false;  // the prompt ends with an open [THINK]
    bool think_allowed = true;     // false when the prompt already closed the thinking block
    bool tools_allowed = false;    // a tool call may replace the response
};

struct JsonGuardTokens { int32_t eos = -1, think = -1, think_end = -1, tool_calls = -1, args = -1; };

// Per-slot state: follows the emitted tokens and is active while a constrained value is written.
class JsonGuard {
public:
    void start(std::shared_ptr<const JsonConstraints> c) {
        c_ = std::move(c);
        mode_ = Mode::Free;
        name_.clear();
        if (c_ && c_->response) {
            if (c_->starts_in_think) mode_ = Mode::Think;
            else begin(Mode::Response, c_->response);
        }
    }
    bool enabled() const { return static_cast<bool>(c_); }
    bool active() const { return mode_ == Mode::Args || mode_ == Mode::Response; }

    void observe(int32_t tok, std::string_view piece, const JsonGuardTokens& t) {
        if (!c_) return;
        if (tok == t.tool_calls) { mode_ = Mode::Name; name_.clear(); return; }
        switch (mode_) {
            case Mode::Free: return;
            case Mode::Think:
                if (tok == t.think_end) begin(Mode::Response, c_->response);
                return;
            case Mode::Name:
                if (tok == t.args) {
                    auto it = c_->tool_args.find(name_);
                    if (it == c_->tool_args.end()) mode_ = Mode::Free;
                    else begin(Mode::Args, it->second);
                } else {
                    name_.append(piece.data(), piece.size());
                }
                return;
            case Mode::Response:
                if (tok == t.think && m_.fresh()) { mode_ = Mode::Think; return; }
                [[fallthrough]];
            case Mode::Args:
                if (piece.empty() || !m_.accept(piece)) mode_ = Mode::Free;
                return;
        }
    }

    bool allows(int32_t tok, std::string_view piece, const JsonGuardTokens& t) const {
        if (!active()) return true;
        if (tok == t.eos) return m_.complete();
        if (tok == t.tool_calls) return mode_ == Mode::Args ? m_.complete() : c_->tools_allowed && m_.fresh();
        if (tok == t.think) return mode_ == Mode::Response && m_.fresh() && c_->think_allowed;
        return !piece.empty() && m_.would_accept(piece);
    }

    // Most likely candidate that fits, or -1.
    template <class PieceFn>
    int32_t best(const int32_t* ids, const float* vals, int n, const JsonGuardTokens& t, PieceFn&& piece_of) const {
        std::vector<int> order(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return vals[a] > vals[b]; });
        for (int i : order) if (ids[i] >= 0 && allows(ids[i], piece_of(ids[i]), t)) return ids[i];
        return -1;
    }

    // One byte that keeps the value valid, for when no candidate fits. 0 when the value is complete.
    char fallback_byte() const {
        if (m_.complete()) return 0;
        static constexpr char kOrder[] = "\"}],:{[0123456789.-etfnrulsabcdghijkmopqvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_ \\/";
        for (const char* p = kOrder; *p; ++p) if (m_.would_accept(std::string_view(p, 1))) return *p;
        for (int c = 33; c < 256; ++c) { const char b = static_cast<char>(c); if (m_.would_accept(std::string_view(&b, 1))) return b; }
        return 0;
    }

private:
    enum class Mode : uint8_t { Free, Think, Name, Args, Response };
    void begin(Mode m, const std::shared_ptr<const JsonGrammar>& g) { mode_ = m; m_.reset(g); }

    std::shared_ptr<const JsonConstraints> c_;
    JsonMatcher m_;
    Mode mode_ = Mode::Free;
    std::string name_;
};

} // namespace chonk
