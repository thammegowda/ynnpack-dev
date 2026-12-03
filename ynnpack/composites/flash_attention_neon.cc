// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <arm_neon.h>

#include <cstddef>
#include <cstdint>

#include "ynnpack/base/arch.h"
#include "ynnpack/composites/composites_internal.h"

namespace ynn::detail {
namespace {

// Computes sum_i (query[i] - query_zero_point) * (key[i] - key_zero_point) using NEON SDOT.
YNN_NEON_TARGET_DOTPROD int32_t dot_i8_neon_dotprod(size_t size, const int8_t* query, const int8_t* key,
                                                    int32_t query_zero_point, int32_t key_zero_point) noexcept {
    int32_t query_sum = 0;
    int32_t key_sum = 0;
    int32x4_t dot = vdupq_n_s32(0);
    size_t channel = 0;
    for (; channel + 16 <= size; channel += 16) {
        const int8x16_t query_values = vld1q_s8(query + channel);
        const int8x16_t key_values = vld1q_s8(key + channel);
        dot = vdotq_s32(dot, query_values, key_values);
        if (key_zero_point != 0) {
            query_sum += vaddlvq_s8(query_values);
        }
        key_sum += vaddlvq_s8(key_values);
    }
    int32_t result = vaddvq_s32(dot);
    if (channel + 8 <= size) {
        const int8x8_t query_values = vld1_s8(query + channel);
        const int8x8_t key_values = vld1_s8(key + channel);
        result += vaddlvq_s16(vmull_s8(query_values, key_values));
        if (key_zero_point != 0) {
            query_sum += vaddlv_s8(query_values);
        }
        key_sum += vaddlv_s8(key_values);
        channel += 8;
    }
    for (; channel < size; ++channel) {
        result += query[channel] * key[channel];
        if (key_zero_point != 0) {
            query_sum += query[channel];
        }
        key_sum += key[channel];
    }
    return result - query_zero_point * key_sum - key_zero_point * query_sum +
           static_cast<int32_t>(size) * query_zero_point * key_zero_point;
}

} // namespace

// Computes the zero-point-adjusted INT8 dot product into *out_dot; returns false if NEON dotprod is unavailable.
bool arch_dot_i8_with_zp(size_t size, const int8_t* query, const int8_t* key, int32_t query_zero_point,
                         int32_t key_zero_point, int32_t* out_dot) noexcept {
    if (!is_arch_supported(arch_flag::neondot)) return false;
    *out_dot = dot_i8_neon_dotprod(size, query, key, query_zero_point, key_zero_point);
    return true;
}

// Scales output[0..n) in place by `scale` in 8-float chunks; returns the number of elements processed.
size_t arch_scale_f32(size_t size, float scale, float* output) noexcept {
    const float32x4_t scale_vector = vdupq_n_f32(scale);
    size_t channel = 0;
    for (; channel + 8 <= size; channel += 8) {
        vst1q_f32(output + channel, vmulq_f32(vld1q_f32(output + channel), scale_vector));
        vst1q_f32(output + channel + 4, vmulq_f32(vld1q_f32(output + channel + 4), scale_vector));
    }
    return channel;
}

// Accumulates output[i] += weight * scale * (value[i] - zero_point) for INT8 values in 8-element chunks;
// returns the number of elements processed.
size_t arch_accumulate_i8_value_f32(size_t size, const int8_t* value, int32_t zero_point, float scale, float weight,
                                    float* output) noexcept {
    const int32x4_t zero = vdupq_n_s32(zero_point);
    const float32x4_t multiplier = vdupq_n_f32(scale * weight);
    size_t channel = 0;
    for (; channel + 8 <= size; channel += 8) {
        const int16x8_t value_i16 = vmovl_s8(vld1_s8(value + channel));
        const float32x4_t value0 = vcvtq_f32_s32(vsubq_s32(vmovl_s16(vget_low_s16(value_i16)), zero));
        const float32x4_t value1 = vcvtq_f32_s32(vsubq_s32(vmovl_s16(vget_high_s16(value_i16)), zero));
        vst1q_f32(output + channel, vfmaq_f32(vld1q_f32(output + channel), value0, multiplier));
        vst1q_f32(output + channel + 4, vfmaq_f32(vld1q_f32(output + channel + 4), value1, multiplier));
    }
    return channel;
}

// Computes an FP32 dot product using 8 fixed reduction lanes with FP contraction disabled to match scalar parity.
bool arch_dot_f32_lanes8(const float* left, const float* right, size_t count, float* out_sum) noexcept {
    YNN_DISABLE_FP_CONTRACT
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        acc0 = vaddq_f32(acc0, vmulq_f32(vld1q_f32(left + index), vld1q_f32(right + index)));
        acc1 = vaddq_f32(acc1, vmulq_f32(vld1q_f32(left + index + 4), vld1q_f32(right + index + 4)));
    }
    float lanes[8];
    vst1q_f32(lanes, acc0);
    vst1q_f32(lanes + 4, acc1);
    float sum = 0.0f;
    for (size_t lane = 0; lane < 8; ++lane) sum += lanes[lane];
    for (; index < count; ++index) sum += left[index] * right[index];
    *out_sum = sum;
    return true;
}

// Accumulates dst[i] += weight * src[i] for FP32 rows in 8-float chunks (FP contraction disabled);
// returns the number of elements processed.
size_t arch_accumulate_weighted_f32(float* dst, const float* src, float weight, size_t count) noexcept {
    YNN_DISABLE_FP_CONTRACT
    const float32x4_t vw = vdupq_n_f32(weight);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        vst1q_f32(dst + index, vaddq_f32(vld1q_f32(dst + index), vmulq_f32(vld1q_f32(src + index), vw)));
        vst1q_f32(dst + index + 4, vaddq_f32(vld1q_f32(dst + index + 4), vmulq_f32(vld1q_f32(src + index + 4), vw)));
    }
    return index;
}

// Computes the FP32-query x symmetric-INT8-key dot product with one FP32 scale per `group` channels (group % 16 == 0).
bool arch_dot_f32_i8_grouped(const float* query, const int8_t* key, const float* scales, size_t group, size_t count,
                             float* out_sum) noexcept {
    if (group % 16 != 0 || count % group != 0) return false;
    float32x4_t total = vdupq_n_f32(0.0f);
    for (size_t start = 0; start < count; start += group) {
        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        for (size_t index = start; index < start + group; index += 16) {
            const int8x16_t codes = vld1q_s8(key + index);
            const int16x8_t low = vmovl_s8(vget_low_s8(codes));
            const int16x8_t high = vmovl_high_s8(codes);
            acc0 = vfmaq_f32(acc0, vld1q_f32(query + index), vcvtq_f32_s32(vmovl_s16(vget_low_s16(low))));
            acc1 = vfmaq_f32(acc1, vld1q_f32(query + index + 4), vcvtq_f32_s32(vmovl_high_s16(low)));
            acc0 = vfmaq_f32(acc0, vld1q_f32(query + index + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(high))));
            acc1 = vfmaq_f32(acc1, vld1q_f32(query + index + 12), vcvtq_f32_s32(vmovl_high_s16(high)));
        }
        total = vfmaq_n_f32(total, vaddq_f32(acc0, acc1), scales[start / group]);
    }
    *out_sum = vaddvq_f32(total);
    return true;
}

// Computes the FP32-query x BF16-key dot product by widening raw BF16 bits to FP32 in registers.
bool arch_dot_f32_bf16(const float* query, const uint16_t* key, size_t count, float* out_sum) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        const uint16x8_t raw = vld1q_u16(key + index);
        const float32x4_t k0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
        const float32x4_t k1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
        acc0 = vfmaq_f32(acc0, vld1q_f32(query + index), k0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(query + index + 4), k1);
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; index < count; ++index) {
        const uint32_t bits = static_cast<uint32_t>(key[index]) << 16;
        float k = 0.0f;
        std::memcpy(&k, &bits, sizeof(k));
        sum += query[index] * k;
    }
    *out_sum = sum;
    return true;
}

// Accumulates output[i] += weight * bf16_to_f32(value[i]) in 8-element chunks; returns elements processed.
size_t arch_accumulate_bf16_value_f32(size_t size, const uint16_t* value, float weight, float* output) noexcept {
    const float32x4_t vw = vdupq_n_f32(weight);
    size_t index = 0;
    for (; index + 8 <= size; index += 8) {
        const uint16x8_t raw = vld1q_u16(value + index);
        const float32x4_t v0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
        const float32x4_t v1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
        vst1q_f32(output + index, vfmaq_f32(vld1q_f32(output + index), v0, vw));
        vst1q_f32(output + index + 4, vfmaq_f32(vld1q_f32(output + index + 4), v1, vw));
    }
    return index;
}

} // namespace ynn::detail
