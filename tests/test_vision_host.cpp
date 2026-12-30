// =============================================================================
// Host Unit Test for spark.cu Vision Preprocessing & Image Decoding
// =============================================================================
// Compile & run (no CUDA required):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc tests/test_vision_host.cpp -o /tmp/test_vision_host
//   /tmp/test_vision_host [/tmp/vision_host_test]
// =============================================================================

#define CHONK_IMAGE_DECODE_IMPLEMENTATION
#include "image_decode.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Cannot open file: " << path << "\n";
        std::exit(1);
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(ifs), {});
}

static std::string read_file_text(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::cerr << "Cannot open file: " << path << "\n";
        std::exit(1);
    }
    return std::string(std::istreambuf_iterator<char>(ifs), {});
}

// Valid 1x1 baseline RGB JPEG (pixel ~(120, 180, 220)) to verify JPEG decode path
static const uint8_t kTinyJpeg[] = {
    0xFF,0xD8,0xFF,0xE0,0x00,0x10,0x4A,0x46,0x49,0x46,0x00,0x01,0x01,0x00,0x00,0x48,
    0x00,0x48,0x00,0x00,0xFF,0xE1,0x00,0x4C,0x45,0x78,0x69,0x66,0x00,0x00,0x4D,0x4D,
    0x00,0x2A,0x00,0x00,0x00,0x08,0x00,0x01,0x87,0x69,0x00,0x04,0x00,0x00,0x00,0x01,
    0x00,0x00,0x00,0x1A,0x00,0x00,0x00,0x00,0x00,0x03,0xA0,0x01,0x00,0x03,0x00,0x00,
    0x00,0x01,0x00,0x01,0x00,0x00,0xA0,0x02,0x00,0x04,0x00,0x00,0x00,0x01,0x00,0x00,
    0x00,0x01,0xA0,0x03,0x00,0x04,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x01,0x00,0x00,
    0x00,0x00,0xFF,0xED,0x00,0x38,0x50,0x68,0x6F,0x74,0x6F,0x73,0x68,0x6F,0x70,0x20,
    0x33,0x2E,0x30,0x00,0x38,0x42,0x49,0x4D,0x04,0x04,0x00,0x00,0x00,0x00,0x00,0x00,
    0x38,0x42,0x49,0x4D,0x04,0x25,0x00,0x00,0x00,0x00,0x00,0x10,0xD4,0x1D,0x8C,0xD9,
    0x8F,0x00,0xB2,0x04,0xE9,0x80,0x09,0x98,0xEC,0xF8,0x42,0x7E,0xFF,0xC0,0x00,0x11,
    0x08,0x00,0x01,0x00,0x01,0x03,0x01,0x22,0x00,0x02,0x11,0x01,0x03,0x11,0x01,0xFF,
    0xC4,0x00,0x1F,0x00,0x00,0x01,0x05,0x01,0x01,0x01,0x01,0x01,0x01,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00,0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0A,0x0B,
    0xFF,0xC4,0x00,0xB5,0x10,0x00,0x02,0x01,0x03,0x03,0x02,0x04,0x03,0x05,0x05,0x04,
    0x04,0x00,0x00,0x01,0x7D,0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,
    0x06,0x13,0x51,0x61,0x07,0x22,0x71,0x14,0x32,0x81,0x91,0xA1,0x08,0x23,0x42,0xB1,
    0xC1,0x15,0x52,0xD1,0xF0,0x24,0x33,0x62,0x72,0x82,0x09,0x0A,0x16,0x17,0x18,0x19,
    0x1A,0x25,0x26,0x27,0x28,0x29,0x2A,0x34,0x35,0x36,0x37,0x38,0x39,0x3A,0x43,0x44,
    0x45,0x46,0x47,0x48,0x49,0x4A,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5A,0x63,0x64,
    0x65,0x66,0x67,0x68,0x69,0x6A,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7A,0x83,0x84,
    0x85,0x86,0x87,0x88,0x89,0x8A,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9A,0xA2,
    0xA3,0xA4,0xA5,0xA6,0xA7,0xA8,0xA9,0xAA,0xB2,0xB3,0xB4,0xB5,0xB6,0xB7,0xB8,0xB9,
    0xBA,0xC2,0xC3,0xC4,0xC5,0xC6,0xC7,0xC8,0xC9,0xCA,0xD2,0xD3,0xD4,0xD5,0xD6,0xD7,
    0xD8,0xD9,0xDA,0xE1,0xE2,0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xF1,0xF2,0xF3,
    0xF4,0xF5,0xF6,0xF7,0xF8,0xF9,0xFA,0xFF,0xC4,0x00,0x1F,0x01,0x00,0x03,0x01,0x01,
    0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x02,0x03,
    0x04,0x05,0x06,0x07,0x08,0x09,0x0A,0x0B,0xFF,0xC4,0x00,0xB5,0x11,0x00,0x02,0x01,
    0x02,0x04,0x04,0x03,0x04,0x07,0x05,0x04,0x04,0x00,0x01,0x02,0x77,0x00,0x01,0x02,
    0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,0x13,0x22,0x32,
    0x81,0x08,0x14,0x42,0x91,0xA1,0xB1,0xC1,0x09,0x23,0x33,0x52,0xF0,0x15,0x62,0x72,
    0xD1,0x0A,0x16,0x24,0x34,0xE1,0x25,0xF1,0x17,0x18,0x19,0x1A,0x26,0x27,0x28,0x29,
    0x2A,0x35,0x36,0x37,0x38,0x39,0x3A,0x43,0x44,0x45,0x46,0x47,0x48,0x49,0x4A,0x53,
    0x54,0x55,0x56,0x57,0x58,0x59,0x5A,0x63,0x64,0x65,0x66,0x67,0x68,0x69,0x6A,0x73,
    0x74,0x75,0x76,0x77,0x78,0x79,0x7A,0x82,0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8A,
    0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9A,0xA2,0xA3,0xA4,0xA5,0xA6,0xA7,0xA8,
    0xA9,0xAA,0xB2,0xB3,0xB4,0xB5,0xB6,0xB7,0xB8,0xB9,0xBA,0xC2,0xC3,0xC4,0xC5,0xC6,
    0xC7,0xC8,0xC9,0xCA,0xD2,0xD3,0xD4,0xD5,0xD6,0xD7,0xD8,0xD9,0xDA,0xE2,0xE3,0xE4,
    0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xF2,0xF3,0xF4,0xF5,0xF6,0xF7,0xF8,0xF9,0xFA,0xFF,
    0xDB,0x00,0x43,0x00,0x02,0x02,0x02,0x02,0x02,0x02,0x03,0x02,0x02,0x03,0x05,0x03,
    0x03,0x03,0x05,0x06,0x05,0x05,0x05,0x05,0x06,0x08,0x06,0x06,0x06,0x06,0x06,0x08,
    0x0A,0x08,0x08,0x08,0x08,0x08,0x08,0x0A,0x0A,0x0A,0x0A,0x0A,0x0A,0x0A,0x0A,0x0C,
    0x0C,0x0C,0x0C,0x0C,0x0C,0x0E,0x0E,0x0E,0x0E,0x0E,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,
    0x0F,0x0F,0x0F,0x0F,0xFF,0xDB,0x00,0x43,0x01,0x02,0x02,0x02,0x04,0x04,0x04,0x07,
    0x04,0x04,0x07,0x10,0x0B,0x09,0x0B,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
    0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
    0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
    0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0xFF,0xDD,0x00,0x04,0x00,0x01,0xFF,
    0xDA,0x00,0x0C,0x03,0x01,0x00,0x02,0x11,0x03,0x11,0x00,0x3F,0x00,0xFA,0x72,0x8A,
    0x28,0xAF,0xDE,0x0F,0xE7,0xB3,0xFF,0xD9
};

static void test_base64_and_data_uri() {
    std::vector<uint8_t> out;
    std::string err;

    // Standard base64 + whitespace
    assert(chonk::decode_base64("SGVsbG8sIFdvcmxkIQ==\n", out, &err));
    assert(std::string(out.begin(), out.end()) == "Hello, World!");

    // Unpadded base64
    assert(chonk::decode_base64("SGVsbG8", out, &err));
    assert(std::string(out.begin(), out.end()) == "Hello");

    // Data URI (case-insensitive)
    assert(chonk::parse_data_uri("DATA:image/png;BASE64,SGVsbG8=", out, &err));
    assert(std::string(out.begin(), out.end()) == "Hello");

    // Reject invalid base64
    assert(!chonk::decode_base64("!!!invalid!!!", out, &err));
    assert(!err.empty());

    // Reject non-base64 data URI
    assert(!chonk::parse_data_uri("data:text/plain,hello", out, &err));

    // Every real decoder/parser failure is classified as client input
    assert(!chonk::decode_base64("AB!C", out, &err));
    assert(chonk::image_error_is_client_input(err));
    assert(!chonk::parse_data_uri("data:text/plain,hello", out, &err));
    assert(chonk::image_error_is_client_input(err));
    chonk::DecodedImage img;
    assert(!chonk::decode_image_rgb(kTinyJpeg, sizeof(kTinyJpeg) - 4, img, &err));
    assert(chonk::image_error_is_client_input(err));

    // Backend / CUDA style failures are not client input
    assert(!chonk::image_error_is_client_input("PixtralVisionEncoder: encoder not loaded"));
    assert(!chonk::image_error_is_client_input("cudaMalloc failed"));
    assert(!chonk::image_error_is_client_input(""));
    // Prefix must be at the start: the backend wraps it as "Vision encode failed: <verr>"
    assert(!chonk::image_error_is_client_input("Vision encode failed: decode_base64: bad"));

    std::cout << "[PASS] test_base64_and_data_uri\n";
}

static void test_pixtral_grid_and_tokens() {
    // 1. Exact 28-multiple: 336x224 -> grid 12x8 = 96 tokens, 104 placeholders
    {
        auto g = chonk::compute_pixtral_grid(336, 224);
        assert(g.grid_w == 12 && g.grid_h == 8);
        assert(g.patch_w == 24 && g.patch_h == 16);
        assert(g.resized_w == 336 && g.resized_h == 224);
        assert(g.n_tokens == 96 && g.n_patches == 384);

        auto toks = chonk::build_pixtral_placeholder_tokens(g.grid_h, g.grid_w);
        assert(toks.size() == 8u * 13u); // 104
        int img_cnt = 0, brk_cnt = 0, end_cnt = 0;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 12; ++c) {
                assert(toks[r * 13 + c] == 10);
                ++img_cnt;
            }
            int32_t row_term = toks[r * 13 + 12];
            if (r < 7) { assert(row_term == 12); ++brk_cnt; }
            else       { assert(row_term == 13); ++end_cnt; }
        }
        assert(img_cnt == 96 && brk_cnt == 7 && end_cnt == 1);
    }

    // 2. Non-28-multiple: 400x275 -> ceil(400/28)=15, ceil(275/28)=10 -> 420x280
    {
        auto g = chonk::compute_pixtral_grid(400, 275);
        assert(g.grid_w == 15 && g.grid_h == 10);
        assert(g.resized_w == 420 && g.resized_h == 280);
    }

    // 3. Max resolution clamp: 3080x1540 -> ratio=2.0 -> 1540x770 -> grid 55x28
    {
        auto g = chonk::compute_pixtral_grid(3080, 1540);
        assert(g.grid_w == 55 && g.grid_h == 28);
        assert(g.resized_w == 1540 && g.resized_h == 784);
    }

    // 4. Extreme aspect ratio: 4000x10 -> ratio=4000/1540=2.597 -> w=1540, h=4 -> grid 55x1
    {
        auto g = chonk::compute_pixtral_grid(4000, 10);
        assert(g.grid_w == 55 && g.grid_h == 1);
        auto toks = chonk::build_pixtral_placeholder_tokens(g.grid_h, g.grid_w);
        assert(toks.size() == 56u);
        assert(toks.back() == 13); // [IMG_END], zero [IMG_BREAK] for 1-row grid
    }

    // 5. Tiny 1x1 image -> grid 1x1 -> 28x28
    {
        auto g = chonk::compute_pixtral_grid(1, 1);
        assert(g.grid_w == 1 && g.grid_h == 1 && g.resized_w == 28 && g.resized_h == 28);
    }

    std::cout << "[PASS] test_pixtral_grid_and_tokens\n";
}

#ifdef CHONK_IMAGE_CODECS
#include "vision_samples.hpp"

static void test_image_codecs() {
    for (const char* sample : kVisionSamples) {
        std::vector<uint8_t> bytes;
        std::string err;
        // A CDN may serve WebP even for a .jpg URL.
        assert(chonk::parse_data_uri(std::string("data:image/jpeg;base64,") + sample, bytes, &err));
        chonk::DecodedImage img;
        assert(chonk::decode_image_rgb(bytes.data(), bytes.size(), img, &err));
        assert(img.width == 8 && img.height == 4 && img.rgb.size() == 96);
        for (size_t i = 0; i < img.rgb.size(); i += 3) {
            assert(std::abs(img.rgb[i] - 247) <= 5);
            assert(std::abs(img.rgb[i + 1] - 142) <= 5);
            assert(std::abs(img.rgb[i + 2] - 135) <= 5);
        }
        assert(!chonk::decode_image_rgb(bytes.data(), 16, img, &err));
        assert(!err.empty());
    }
    std::cout << "[PASS] WebP, AVIF, HEIC (alpha, stride, truncation)\n";
}
#endif

static void test_jpeg_decode() {
    chonk::DecodedImage img;
    std::string err;
    assert(chonk::decode_image_rgb(kTinyJpeg, sizeof(kTinyJpeg), img, &err));
    assert(img.width == 1 && img.height == 1 && img.rgb.size() == 3);
    auto prep = chonk::preprocess_pixtral_image(img);
    assert(prep.grid.grid_w == 1 && prep.grid.grid_h == 1);
    assert(prep.chw_norm.size() == 3u * 28u * 28u);
    std::cout << "[PASS] test_jpeg_decode\n";
}

static void test_synthetic_pngs(const std::string& dir) {
    // 1. Primary 336x224 PNG + data URI roundtrip
    {
        std::string uri = read_file_text(dir + "/test_image_data_uri.txt");
        std::vector<uint8_t> raw;
        std::string err;
        assert(chonk::parse_data_uri(uri, raw, &err));
        auto file_bytes = read_file_bytes(dir + "/test_image.png");
        assert(raw == file_bytes);

        chonk::DecodedImage img;
        assert(chonk::decode_image_rgb(raw.data(), raw.size(), img, &err));
        assert(img.width == 336 && img.height == 224);

        // Verify center pixel is bright green circle (30, 210, 75)
        const size_t center = (static_cast<size_t>(112) * 336u + 168u) * 3u;
        assert(img.rgb[center + 0] == 30);
        assert(img.rgb[center + 1] == 210);
        assert(img.rgb[center + 2] == 75);

        // Identity resize + exact CLIP normalization check
        auto prep = chonk::preprocess_pixtral_image(img);
        assert(prep.grid.n_tokens == 96);
        assert(prep.placeholder_tokens.size() == 104u);
        const size_t plane = 224u * 336u;
        const size_t p_off = 112u * 336u + 168u;
        const float exp_r = (30.0f  / 255.0f - chonk::PIXTRAL_MEAN[0]) / chonk::PIXTRAL_STD[0];
        const float exp_g = (210.0f / 255.0f - chonk::PIXTRAL_MEAN[1]) / chonk::PIXTRAL_STD[1];
        const float exp_b = (75.0f  / 255.0f - chonk::PIXTRAL_MEAN[2]) / chonk::PIXTRAL_STD[2];
        assert(std::fabs(prep.chw_norm[0 * plane + p_off] - exp_r) < 1e-5f);
        assert(std::fabs(prep.chw_norm[1 * plane + p_off] - exp_g) < 1e-5f);
        assert(std::fabs(prep.chw_norm[2 * plane + p_off] - exp_b) < 1e-5f);
    }

    // 2. Non-28-aligned 400x275 PNG -> resized to 420x280 (INTER_AREA upsample)
    {
        auto raw = read_file_bytes(dir + "/test_image_resize.png");
        chonk::DecodedImage img;
        std::string err;
        assert(chonk::decode_image_rgb(raw.data(), raw.size(), img, &err));
        assert(img.width == 400 && img.height == 275);
        auto prep = chonk::preprocess_pixtral_image(img);
        assert(prep.grid.resized_w == 420 && prep.grid.resized_h == 280);
        assert(prep.chw_norm.size() == 3u * 280u * 420u);
        for (float v : prep.chw_norm) assert(std::isfinite(v));
    }

    // 3. Downsampling INTER_AREA exact box-average test (4x4 -> 2x2 synthetic)
    {
        chonk::DecodedImage img;
        img.width = 56;
        img.height = 56;
        img.rgb.resize(56u * 56u * 3u);
        // Fill uniform (100, 150, 200) -> downsample to 28x28 must preserve exact constant
        for (size_t i = 0; i < 56u * 56u; ++i) {
            img.rgb[i * 3 + 0] = 100;
            img.rgb[i * 3 + 1] = 150;
            img.rgb[i * 3 + 2] = 200;
        }
        auto prep = chonk::preprocess_pixtral_image(img, 14, 2, 28); // force downsample to 28x28
        assert(prep.grid.resized_w == 28 && prep.grid.resized_h == 28);
        const float exp_r = (100.0f / 255.0f - chonk::PIXTRAL_MEAN[0]) / chonk::PIXTRAL_STD[0];
        const float exp_g = (150.0f / 255.0f - chonk::PIXTRAL_MEAN[1]) / chonk::PIXTRAL_STD[1];
        const float exp_b = (200.0f / 255.0f - chonk::PIXTRAL_MEAN[2]) / chonk::PIXTRAL_STD[2];
        const size_t plane = 28u * 28u;
        for (size_t i = 0; i < plane; ++i) {
            assert(std::fabs(prep.chw_norm[0 * plane + i] - exp_r) < 1e-4f);
            assert(std::fabs(prep.chw_norm[1 * plane + i] - exp_g) < 1e-4f);
            assert(std::fabs(prep.chw_norm[2 * plane + i] - exp_b) < 1e-4f);
        }
    }

    // 4. RGBA alpha-over-white compositing test (56x56 PNG)
    {
        auto raw = read_file_bytes(dir + "/test_image_rgba.png");
        chonk::DecodedImage img;
        std::string err;
        assert(chonk::decode_image_rgb(raw.data(), raw.size(), img, &err));
        assert(img.width == 56 && img.height == 56);

        // Left third (x=5): alpha=0 -> pure white (255, 255, 255)
        const size_t p_left = (10u * 56u + 5u) * 3u;
        assert(img.rgb[p_left + 0] == 255 && img.rgb[p_left + 1] == 255 && img.rgb[p_left + 2] == 255);

        // Middle third (x=28): (0, 0, 255, 128) over white -> (127, 127, 255)
        const size_t p_mid = (10u * 56u + 28u) * 3u;
        assert(img.rgb[p_mid + 0] == 127 && img.rgb[p_mid + 1] == 127 && img.rgb[p_mid + 2] == 255);

        // Right third (x=48): opaque (240, 120, 20)
        const size_t p_right = (10u * 56u + 48u) * 3u;
        assert(img.rgb[p_right + 0] == 240 && img.rgb[p_right + 1] == 120 && img.rgb[p_right + 2] == 20);
    }

    std::cout << "[PASS] test_synthetic_pngs (RGB, data URI, resize, INTER_AREA, RGBA->white)\n";
}

int main(int argc, char** argv) {
    test_base64_and_data_uri();
    test_pixtral_grid_and_tokens();
    test_jpeg_decode();
#ifdef CHONK_IMAGE_CODECS
    test_image_codecs();
#endif
    if (argc >= 2) {
        test_synthetic_pngs(argv[1]);
    }
    std::cout << "ALL VISION HOST TESTS PASSED!\n";
    return 0;
}
