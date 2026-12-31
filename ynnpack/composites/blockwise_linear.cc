// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ynnpack/composites/composites.h"
#include "ynnpack/composites/composites_internal.h"

namespace ynn {
namespace {

constexpr size_t NR_TILE = 32;

} // namespace

bool is_blockwise_linear_supported(int32_t bits) { return detail::arch_is_blockwise_linear_supported(bits); }

size_t blockwise_linear_tile_count(size_t n) { return (n + NR_TILE - 1) / NR_TILE; }

size_t packed_blockwise_linear_size(int32_t bits, size_t n, size_t k, size_t block_size, bool has_zero) {
    if (!is_blockwise_linear_supported(bits) || block_size == 0 || k == 0 || n == 0) return 0;
    return detail::arch_packed_blockwise_linear_size(bits, n, k, block_size, has_zero);
}

void pack_blockwise_linear_tiles(int32_t bits, size_t n, size_t k, size_t block_size, const void* weights,
                                 const void* scales, bool scales_fp16, const void* zeros, bool zeros_fp16,
                                 size_t tile_start, size_t tile_end, void* packed_tiles) {
    if (!is_blockwise_linear_supported(bits) || block_size == 0) return;
    detail::arch_pack_blockwise_linear_tiles(bits, n, k, block_size, weights, scales, scales_fp16, zeros, zeros_fp16,
                                             tile_start, tile_end, packed_tiles);
}

void quantize_blockwise_blocks_f32(int32_t bits, size_t m, size_t k, size_t block_size, bool compute_bsum,
                                   const float* input, int8_t* quantized_input, float* input_scales, float* input_bsums,
                                   size_t block_start, size_t block_end) {
    if (!is_blockwise_linear_supported(bits) || block_size == 0) return;
    detail::arch_quantize_blockwise_blocks_f32(bits, m, k, block_size, compute_bsum, input, quantized_input,
                                               input_scales, input_bsums, block_start, block_end);
}

void quantize_blockwise_activations_f32(int32_t bits, size_t m, size_t k, size_t block_size, bool compute_bsum,
                                        const float* input, int8_t* quantized_input, float* input_scales,
                                        float* input_bsums, size_t row_start, size_t row_end) {
    if (block_size == 0) return;
    const size_t B = k / block_size;
    row_end = std::min(row_end, m);
    if (row_start >= row_end) return;
    quantize_blockwise_blocks_f32(bits, m, k, block_size, compute_bsum, input, quantized_input, input_scales,
                                  input_bsums, row_start * B, row_end * B);
}

void blockwise_linear_f32(int32_t bits, size_t m, size_t n, size_t k, size_t block_size, bool has_zero,
                          float output_scale, const void* packed_tiles, const int8_t* quantized_input,
                          const float* input_scales, const float* input_bsums, float* output, size_t tile_start,
                          size_t tile_end) {
    if (!is_blockwise_linear_supported(bits) || block_size == 0 || m == 0) return;
    detail::arch_blockwise_linear_f32(bits, m, n, k, block_size, has_zero, output_scale, packed_tiles, quantized_input,
                                      input_scales, input_bsums, output, tile_start, tile_end);
}

bool is_symmetric_linear_supported(int32_t bits) { return detail::arch_is_symmetric_linear_supported(bits); }

size_t symmetric_linear_padded_block(size_t block_size) { return ((block_size + 31) / 32) * 32; }

size_t packed_symmetric_linear_size(int32_t bits, size_t n, size_t k, size_t block_size) {
    if (!is_symmetric_linear_supported(bits) || block_size == 0 || k == 0 || n == 0) return 0;
    return detail::arch_packed_symmetric_linear_size(bits, n, k, block_size);
}

void pack_symmetric_linear_tiles(int32_t bits, size_t n, size_t k, size_t row_offset, size_t block_size,
                                 const void* weights, const void* scales, bool scales_fp16, size_t tile_start,
                                 size_t tile_end, void* packed_tiles) {
    if (!is_symmetric_linear_supported(bits) || block_size == 0) return;
    detail::arch_pack_symmetric_linear_tiles(bits, n, k, row_offset, block_size, weights, scales, scales_fp16,
                                             tile_start, tile_end, packed_tiles);
}

void quantize_symmetric_blocks_f32(int32_t bits, size_t m, size_t k, size_t block_size, float static_scale,
                                   const float* input, int8_t* quantized_input, float* input_scales, size_t block_start,
                                   size_t block_end) {
    const size_t B = k / block_size;
    const size_t total_blocks = m * B;
    block_end = std::min(block_end, total_blocks);
    if (block_start >= block_end) return;
    if (detail::arch_quantize_symmetric_blocks_f32(bits, m, k, block_size, static_scale, input, quantized_input,
                                                   input_scales, block_start, block_end)) {
        return;
    }

    const size_t padded_block = symmetric_linear_padded_block(block_size);
    for (size_t fb = block_start; fb < block_end; ++fb) {
        const size_t row = fb / B;
        const size_t b = fb % B;
        const float* x_block = input + row * k + b * block_size;
        float scale = static_scale;
        float inv_scale = 0.0f;
        if (static_scale <= 0.0f) {
            float amax = 0.0f;
            for (size_t col = 0; col < block_size; ++col) amax = std::max(amax, std::abs(x_block[col]));
            scale = amax / 127.0f;
            inv_scale = amax > 0.0f ? 127.0f / amax : 0.0f;
        }
        input_scales[fb] = scale;
        int8_t* qp = quantized_input + fb * padded_block;
        std::memset(qp, 0, padded_block);
        for (size_t col = 0; col < block_size; ++col) {
            const float v = static_scale > 0.0f ? (x_block[col] / scale) : (x_block[col] * inv_scale);
            qp[col] = static_cast<int8_t>(std::clamp(std::nearbyint(v), -128.0f, 127.0f));
        }
    }
}

void symmetric_linear_f32(int32_t bits, size_t m, size_t n, size_t k, size_t block_size, float output_scale,
                          const void* packed_tiles, const int8_t* quantized_input, const float* input_scales,
                          float* output, size_t output_stride, size_t tile_start, size_t tile_end) {
    if (!is_symmetric_linear_supported(bits) || block_size == 0) return;
    const size_t tiles = blockwise_linear_tile_count(n);
    tile_end = std::min(tile_end, tiles);
    if (tile_start >= tile_end || m == 0) return;
    detail::arch_symmetric_linear_f32(bits, m, n, k, block_size, output_scale, packed_tiles, quantized_input,
                                      input_scales, output, output_stride, tile_start, tile_end);
}

} // namespace ynn
