// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ynnpack/base/arch.h"
#include "ynnpack/composites/composites_internal.h"
#include "ynnpack/composites/x86_dot.h"

namespace ynn::detail {
namespace {

template <bool BFloat>
YNN_X86_TARGET_AVX512 inline __m512 load_avx512_row(const void* row, size_t col) noexcept {
    if constexpr (BFloat) {
        const auto* bytes = static_cast<const uint8_t*>(row);
        const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bytes + col * sizeof(uint16_t)));
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(packed), 16));
    } else {
        return _mm512_loadu_ps(static_cast<const float*>(row) + col);
    }
}

template <bool BFloat>
YNN_X86_TARGET_AVX512 float dot_avx512(const float* query, const void* row, size_t width) {
    __m512 sum = _mm512_setzero_ps();
    size_t column = 0;
    for (; column + 16 <= width; column += 16) {
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(query + column), load_avx512_row<BFloat>(row, column), sum);
    }
    float tail = 0.0f;
    for (; column < width; ++column) {
        tail = std::fma(query[column], hnsw_weight_elem<BFloat>(row, column), tail);
    }
    return _mm512_reduce_add_ps(sum) + tail;
}

template <bool BFloat>
YNN_X86_TARGET_AVX512 void dot4_avx512(const float* query, const void* r0, const void* r1, const void* r2,
                                       const void* r3, size_t width, float out[4]) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    size_t column = 0;
    for (; column + 16 <= width; column += 16) {
        const __m512 q = _mm512_loadu_ps(query + column);
        s0 = _mm512_fmadd_ps(q, load_avx512_row<BFloat>(r0, column), s0);
        s1 = _mm512_fmadd_ps(q, load_avx512_row<BFloat>(r1, column), s1);
        s2 = _mm512_fmadd_ps(q, load_avx512_row<BFloat>(r2, column), s2);
        s3 = _mm512_fmadd_ps(q, load_avx512_row<BFloat>(r3, column), s3);
    }
    out[0] = _mm512_reduce_add_ps(s0);
    out[1] = _mm512_reduce_add_ps(s1);
    out[2] = _mm512_reduce_add_ps(s2);
    out[3] = _mm512_reduce_add_ps(s3);
    for (; column < width; ++column) {
        const float q = query[column];
        out[0] = std::fma(q, hnsw_weight_elem<BFloat>(r0, column), out[0]);
        out[1] = std::fma(q, hnsw_weight_elem<BFloat>(r1, column), out[1]);
        out[2] = std::fma(q, hnsw_weight_elem<BFloat>(r2, column), out[2]);
        out[3] = std::fma(q, hnsw_weight_elem<BFloat>(r3, column), out[3]);
    }
}

template <bool BFloat>
YNN_X86_TARGET_AVX512 float dot_rows_avx512(const void* left, const void* right, size_t width) {
    __m512 sum = _mm512_setzero_ps();
    size_t column = 0;
    for (; column + 16 <= width; column += 16) {
        sum = _mm512_fmadd_ps(load_avx512_row<BFloat>(left, column), load_avx512_row<BFloat>(right, column), sum);
    }
    float tail = 0.0f;
    for (; column < width; ++column) {
        tail = std::fma(hnsw_weight_elem<BFloat>(left, column), hnsw_weight_elem<BFloat>(right, column), tail);
    }
    return _mm512_reduce_add_ps(sum) + tail;
}

template <bool BFloat>
YNN_X86_TARGET_AVX512 void dot_rows4_avx512(const void* query, const void* r0, const void* r1, const void* r2,
                                            const void* r3, size_t width, float out[4]) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    size_t column = 0;
    for (; column + 16 <= width; column += 16) {
        const __m512 q = load_avx512_row<BFloat>(query, column);
        s0 = _mm512_fmadd_ps(q, load_avx512_row<BFloat>(r0, column), s0);
        s1 = _mm512_fmadd_ps(q, load_avx512_row<BFloat>(r1, column), s1);
        s2 = _mm512_fmadd_ps(q, load_avx512_row<BFloat>(r2, column), s2);
        s3 = _mm512_fmadd_ps(q, load_avx512_row<BFloat>(r3, column), s3);
    }
    out[0] = _mm512_reduce_add_ps(s0);
    out[1] = _mm512_reduce_add_ps(s1);
    out[2] = _mm512_reduce_add_ps(s2);
    out[3] = _mm512_reduce_add_ps(s3);
    for (; column < width; ++column) {
        const float q = hnsw_weight_elem<BFloat>(query, column);
        out[0] = std::fma(q, hnsw_weight_elem<BFloat>(r0, column), out[0]);
        out[1] = std::fma(q, hnsw_weight_elem<BFloat>(r1, column), out[1]);
        out[2] = std::fma(q, hnsw_weight_elem<BFloat>(r2, column), out[2]);
        out[3] = std::fma(q, hnsw_weight_elem<BFloat>(r3, column), out[3]);
    }
}

inline __mmask64 first_bytes(size_t count) noexcept {
    return count >= 64 ? ~__mmask64{0} : (__mmask64{1} << count) - 1;
}

namespace vnni {
#define YNN_KERNEL_TARGET YNN_X86_TARGET_VNNI
#include "ynnpack/composites/hnsw_kernels_x86.inc"
#undef YNN_KERNEL_TARGET
} // namespace vnni

namespace avx512 {
#define YNN_KERNEL_TARGET YNN_X86_TARGET_AVX512_F16C
#include "ynnpack/composites/hnsw_kernels_x86.inc"
#undef YNN_KERNEL_TARGET
} // namespace avx512

} // namespace

void arch_select_hnsw_dot_kernels(bool bf16, hnsw_dot_kernels& kernels) noexcept {
    if (is_arch_supported(arch_flag::avx512f | arch_flag::avx512bw | arch_flag::fma3)) {
        kernels.dot = bf16 ? dot_avx512<true> : dot_avx512<false>;
        kernels.dot4 = bf16 ? dot4_avx512<true> : dot4_avx512<false>;
        kernels.row_dot = bf16 ? dot_rows_avx512<true> : dot_rows_avx512<false>;
        kernels.row_dot4 = bf16 ? dot_rows4_avx512<true> : dot_rows4_avx512<false>;
    }
}

bool arch_hnsw_interleave_int4() noexcept { return false; }

bool arch_is_hnsw_quantized_supported(int32_t bits) noexcept {
    return (bits == 2 || bits == 4 || bits == 8) && has_x86_avx512();
}

float arch_hnsw_quantized_slice_dot(const uint8_t* slice_ptr, size_t width, int32_t bits, int32_t group_size,
                                    bool scale_fp16, bool zero_fp16, bool has_zero, const int8_t* q_i8,
                                    const float* q_scale, const float* q_bsum) noexcept {
    const auto score = has_x86_vnni() ? vnni::score_slices<1> : avx512::score_slices<1>;
    float out = 0.0f;
    score(&slice_ptr, width, bits, group_size, scale_fp16, zero_fp16, has_zero, q_i8, q_scale, q_bsum, &out);
    return out;
}

bool arch_hnsw_quantized_slices4_dot(const uint8_t* s0, const uint8_t* s1, const uint8_t* s2, const uint8_t* s3,
                                     size_t width, int32_t bits, int32_t group_size, bool scale_fp16, bool zero_fp16,
                                     bool has_zero, const int8_t* q_i8, const float* q_scale, const float* q_bsum,
                                     float out[4]) noexcept {
    const auto score = has_x86_vnni() ? vnni::score_slices<4> : avx512::score_slices<4>;
    const uint8_t* const slices[] = {s0, s1, s2, s3};
    score(slices, width, bits, group_size, scale_fp16, zero_fp16, has_zero, q_i8, q_scale, q_bsum, out);
    return true;
}

} // namespace ynn::detail
