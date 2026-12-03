// Copyright 2026 Google LLC
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.
//
// The one-chunk online-softmax structure is adapted from llama.cpp's
// ggml_compute_forward_flash_attn_ext_f16_one_chunk. See
// LICENSES/llama.cpp.txt.

#include "ynnpack/composites/composites.h"
#include "ynnpack/composites/composites_internal.h"
#include "ynnpack/base/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace ynn {

void quantized_attention_prefill_f32(const quantized_attention_f32_params& params, const float* query,
                                     const int8_t* key, const int8_t* value, const float* mask, float* output,
                                     size_t row_start, size_t row_end, void* scratch);

namespace {

constexpr size_t QUERY_BLOCK_SIZE = 8;

size_t block_count(size_t width, const blockwise_quantization_f32_params& quantization) {
    if (quantization.block_size == 0) {
        return 0;
    }
    return (width + quantization.block_size - 1) / quantization.block_size;
}

bool valid_quantization(size_t width, const blockwise_quantization_f32_params& quantization) {
    return quantization.scales != nullptr && quantization.zero_points != nullptr &&
           quantization.num_blocks >= block_count(width, quantization);
}

int32_t dot_i8(size_t size, const int8_t* query, const int8_t* key, int32_t query_zero_point, int32_t key_zero_point) {
    int32_t fast_dot = 0;
    if (detail::arch_dot_i8_with_zp(size, query, key, query_zero_point, key_zero_point, &fast_dot)) {
        return fast_dot;
    }
    int32_t result = 0;
    int32_t query_sum = 0;
    int32_t key_sum = 0;
    for (size_t channel = 0; channel < size; ++channel) {
        result += query[channel] * key[channel];
        if (key_zero_point != 0) {
            query_sum += query[channel];
        }
        key_sum += key[channel];
    }
    return result - query_zero_point * key_sum - key_zero_point * query_sum +
           static_cast<int32_t>(size) * query_zero_point * key_zero_point;
}

void quantize_query(size_t size, const float* input, int8_t* output, float& scale, int32_t& zero_point) {
    float minimum = 0.0f;
    float maximum = 0.0f;
    for (size_t channel = 0; channel < size; ++channel) {
        minimum = std::min(minimum, input[channel]);
        maximum = std::max(maximum, input[channel]);
    }
    const float range = maximum - minimum;
    scale = range == 0.0f ? 1.0f : range / 255.0f;
    zero_point =
        range == 0.0f ? 0 : static_cast<int32_t>(std::clamp(std::nearbyint(-minimum / scale), 0.0f, 255.0f)) - 128;
    for (size_t channel = 0; channel < size; ++channel) {
        const auto quantized = static_cast<int32_t>(
            std::clamp(std::nearbyint(input[channel] / scale) + static_cast<float>(zero_point), -128.0f, 127.0f));
        output[channel] = static_cast<int8_t>(quantized);
    }
}

void scale_output(size_t size, float scale, float* output) {
    for (size_t channel = detail::arch_scale_f32(size, scale, output); channel < size; ++channel) {
        output[channel] *= scale;
    }
}

void accumulate_value(size_t size, const int8_t* value, int32_t zero_point, float scale, float weight, float* output) {
    size_t channel = detail::arch_accumulate_i8_value_f32(size, value, zero_point, scale, weight, output);
    for (; channel < size; ++channel) {
        output[channel] += weight * (static_cast<float>(value[channel] - zero_point) * scale);
    }
}

void compute_row(const quantized_attention_f32_params& params, const float* query, const int8_t* key,
                 const int8_t* value, const float* mask, size_t row, float* output, void* scratch) {
    uintptr_t cursor = (reinterpret_cast<uintptr_t>(scratch) + 63) & ~uintptr_t{63};
    auto* quantized_query = reinterpret_cast<int8_t*>(cursor);
    cursor += params.head_dim * sizeof(int8_t);
    cursor = (cursor + alignof(float) - 1) & ~uintptr_t{alignof(float) - 1};
    auto* query_scales = reinterpret_cast<float*>(cursor);
    const size_t query_blocks = (params.head_dim + QUERY_BLOCK_SIZE - 1) / QUERY_BLOCK_SIZE;
    cursor += query_blocks * sizeof(float);
    auto* query_zero_points = reinterpret_cast<int32_t*>(cursor);

    const size_t heads_per_group = params.query_heads / params.key_value_heads;
    const size_t key_sequence_stride = params.key_value_heads * params.head_dim;
    const size_t query_head = row % params.query_heads;
    const size_t query_row = row / params.query_heads;
    const size_t query_index = query_row % params.query_length;
    const size_t batch = query_row / params.query_length;
    const size_t key_value_head = query_head / heads_per_group;
    const size_t key_batch = params.key_batch_stride == 0 ? 0 : batch;
    const float* query_data = query + row * params.head_dim;
    std::fill(output, output + params.head_dim, 0.0f);

    for (size_t block = 0; block < query_blocks; ++block) {
        const size_t channel_start = block * QUERY_BLOCK_SIZE;
        const size_t channel_end = std::min(params.head_dim, channel_start + QUERY_BLOCK_SIZE);
        quantize_query(channel_end - channel_start, query_data + channel_start, quantized_query + channel_start,
                       query_scales[block], query_zero_points[block]);
    }

    const size_t key_base = key_batch * params.key_batch_stride + key_value_head * params.head_dim;
    const size_t mask_base = batch * params.mask_batch_stride + query_head * params.mask_head_stride +
                             query_index * params.mask_query_stride;
    float sum = 0.0f;
    float maximum = -std::numeric_limits<float>::infinity();
    size_t key_begin = 0;
    size_t key_end = params.key_length;
    if (params.causal) {
        detail::causal_key_range(params.key_start, params.key_length, params.query_positions[query_index],
                                 params.causal_window, &key_begin, &key_end);
        mask = nullptr;
    }
    for (size_t token = key_begin; token < key_end; ++token) {
        const float mask_value = mask == nullptr ? 0.0f : mask[mask_base + token * params.mask_key_stride];
        if (mask_value == -std::numeric_limits<float>::infinity()) {
            continue;
        }

        const size_t key_offset = key_base + (params.key_start + token) * key_sequence_stride;
        float score = 0.0f;
        for (size_t query_block = 0; query_block < query_blocks; ++query_block) {
            const size_t query_start = query_block * QUERY_BLOCK_SIZE;
            const size_t query_end = std::min(params.head_dim, query_start + QUERY_BLOCK_SIZE);
            for (size_t channel_start = query_start; channel_start < query_end;) {
                const size_t key_block = channel_start / params.key_quantization.block_size;
                const size_t channel_end = std::min(query_end, (key_block + 1) * params.key_quantization.block_size);
                const int32_t dot = dot_i8(channel_end - channel_start, quantized_query + channel_start,
                                           key + key_offset + channel_start, query_zero_points[query_block],
                                           params.key_quantization.zero_points[key_block]);
                score +=
                    static_cast<float>(dot) * query_scales[query_block] * params.key_quantization.scales[key_block];
                channel_start = channel_end;
            }
        }
        score = score * params.scale + mask_value;

        const float old_maximum = maximum;
        float output_scale = 1.0f;
        float weight = 1.0f;
        if (score > maximum) {
            maximum = score;
            output_scale = std::exp(old_maximum - maximum);
            scale_output(params.head_dim, output_scale, output);
        } else {
            weight = std::exp(score - maximum);
        }

        const size_t value_offset = key_base + (params.key_start + token) * key_sequence_stride;
        for (size_t block = 0; block < block_count(params.head_dim, params.value_quantization); ++block) {
            const size_t channel_start = block * params.value_quantization.block_size;
            const size_t channel_end = std::min(params.head_dim, channel_start + params.value_quantization.block_size);
            accumulate_value(channel_end - channel_start, value + value_offset + channel_start,
                             params.value_quantization.zero_points[block], params.value_quantization.scales[block],
                             weight, output + channel_start);
        }
        sum = sum * output_scale + weight;
    }
    scale_output(params.head_dim, sum == 0.0f ? 0.0f : 1.0f / sum, output);
}

} // namespace

size_t quantized_attention_f32_scratch_size(const quantized_attention_f32_params& params) {
    if (params.query_length > 1) {
        if (params.key_value_heads == 0 || params.query_heads % params.key_value_heads != 0) {
            return 0;
        }
        const size_t heads_per_group = params.query_heads / params.key_value_heads;
        return (params.key_length + params.head_dim) * heads_per_group * sizeof(float) + 64;
    }
    const size_t query_blocks = (params.head_dim + QUERY_BLOCK_SIZE - 1) / QUERY_BLOCK_SIZE;
    return params.head_dim * sizeof(int8_t) + query_blocks * (sizeof(float) + sizeof(int32_t)) + 128;
}

size_t quantized_attention_f32_work_items(const quantized_attention_f32_params& params) {
    const size_t heads = params.query_length > 1 ? params.key_value_heads : params.query_heads;
    return params.batch_size * params.query_length * heads;
}

void quantized_attention_f32(const quantized_attention_f32_params& params, const float* query, const int8_t* key,
                             const int8_t* value, const float* mask, float* output, size_t row_start, size_t row_end,
                             void* scratch) {
    if (params.query_length > 1) {
        quantized_attention_prefill_f32(params, query, key, value, mask, output, row_start, row_end, scratch);
        return;
    }
    if (scratch == nullptr || !valid_quantization(params.head_dim, params.key_quantization) ||
        !valid_quantization(params.head_dim, params.value_quantization) || params.query_heads == 0 ||
        params.key_value_heads == 0 || params.query_heads % params.key_value_heads != 0) {
        return;
    }
    const size_t rows = quantized_attention_f32_work_items(params);
    row_end = std::min(row_end, rows);
    for (size_t row = row_start; row < row_end; ++row) {
        float* output_data = output + row * params.head_dim;
        compute_row(params, query, key, value, mask, row, output_data, scratch);
    }
}

namespace {

float dot_f32_lanes8(const float* left, const float* right, size_t count) {
    YNN_DISABLE_FP_CONTRACT
    float fast_sum = 0.0f;
    if (detail::arch_dot_f32_lanes8(left, right, count, &fast_sum)) return fast_sum;

    size_t index = 0;
    float lanes[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (; index + 8 <= count; index += 8) {
        for (size_t lane = 0; lane < 8; ++lane) {
            lanes[lane] += left[index + lane] * right[index + lane];
        }
    }
    float sum = 0.0f;
    for (size_t lane = 0; lane < 8; ++lane) sum += lanes[lane];
    for (; index < count; ++index) sum += left[index] * right[index];
    return sum;
}

inline void accumulate_weighted_f32(float* dst, const float* src, float weight, size_t count) {
    YNN_DISABLE_FP_CONTRACT
    for (size_t index = detail::arch_accumulate_weighted_f32(dst, src, weight, count); index < count; ++index) {
        dst[index] += weight * src[index];
    }
}

inline float bf16_to_f32(uint16_t raw) {
    const uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Key or value cache rows: F32, BF16, or INT8 codes with one scale per `group` channels. Offsets are element indices
// of a head's first channel, so they stay aligned to scale groups.
struct cache_rows {
    const void* data;
    const float* scales;
    size_t group;
    bool bf16;

    float dot(const float* query, size_t offset, size_t count) const {
        if (bf16) {
            const auto* raw = static_cast<const uint16_t*>(data) + offset;
            float sum = 0.0f;
            if (detail::arch_dot_f32_bf16(query, raw, count, &sum)) return sum;
            for (size_t index = 0; index < count; ++index) sum += query[index] * bf16_to_f32(raw[index]);
            return sum;
        }
        if (scales == nullptr) return dot_f32_lanes8(query, static_cast<const float*>(data) + offset, count);
        const auto* codes = static_cast<const int8_t*>(data) + offset;
        const float* row_scales = scales + offset / group;
        float sum = 0.0f;
        if (detail::arch_dot_f32_i8_grouped(query, codes, row_scales, group, count, &sum)) return sum;
        for (size_t start = 0; start < count; start += group) {
            float partial = 0.0f;
            for (size_t index = start; index < start + group; ++index) {
                partial += query[index] * static_cast<float>(codes[index]);
            }
            sum += row_scales[start / group] * partial;
        }
        return sum;
    }

    void accumulate(float* output, size_t offset, float weight, size_t count) const {
        if (bf16) {
            const auto* raw = static_cast<const uint16_t*>(data) + offset;
            for (size_t index = detail::arch_accumulate_bf16_value_f32(count, raw, weight, output); index < count;
                 ++index) {
                output[index] += weight * bf16_to_f32(raw[index]);
            }
            return;
        }
        if (scales == nullptr) {
            accumulate_weighted_f32(output, static_cast<const float*>(data) + offset, weight, count);
            return;
        }
        const auto* codes = static_cast<const int8_t*>(data) + offset;
        const float* row_scales = scales + offset / group;
        for (size_t start = 0; start < count; start += group) {
            accumulate_value(group, codes + start, 0, row_scales[start / group], weight, output + start);
        }
    }

    void load(float* output, size_t offset, size_t count) const {
        if (bf16) {
            convert_bf16_to_f32_rows(1, count, static_cast<const uint16_t*>(data) + offset, count, output, count, 0, 1);
            return;
        }
        if (scales == nullptr) {
            std::memcpy(output, static_cast<const float*>(data) + offset, count * sizeof(float));
            return;
        }
        const auto* codes = static_cast<const int8_t*>(data) + offset;
        const float* row_scales = scales + offset / group;
        for (size_t start = 0; start < count; start += group) {
            const float scale = row_scales[start / group];
            for (size_t index = start; index < start + group; ++index) {
                output[index] = scale * static_cast<float>(codes[index]);
            }
        }
    }
};

bool valid_cache_format(const attention_f32_params& params) {
    if (params.key_scales == nullptr && params.value_scales == nullptr) return true;
    return !params.kv_bf16 && params.key_scales != nullptr && params.value_scales != nullptr &&
           params.scale_group != 0 && params.head_dim % params.scale_group == 0;
}

bool is_single_gqa8_step(const attention_f32_params& params) {
    return params.batch_size == 1 && params.query_length == 1 && params.key_value_heads == 1 &&
           params.query_heads == 8 && params.mask_head_stride == 0;
}

} // namespace

size_t attention_f32_work_items(const attention_f32_params& params) {
    if (is_single_gqa8_step(params)) return 4;
    return params.batch_size * params.query_length * params.query_heads;
}

size_t attention_f32_scratch_size(const attention_f32_params& params) {
    const size_t keys = params.key_length ? params.key_length : params.total_keys;
    return (is_single_gqa8_step(params) ? 2 : 1) * keys;
}

void attention_f32(const attention_f32_params& params, const float* query, const void* key_data, const void* value_data,
                   const float* mask, float* output_data, size_t item_start, size_t item_end, float* scratch) {
    if (params.query_heads == 0 || params.key_value_heads == 0 || params.query_heads % params.key_value_heads != 0 ||
        !valid_cache_format(params)) {
        return;
    }
    const size_t rows = params.query_length;
    const size_t heads = params.query_heads;
    const size_t key_heads = params.key_value_heads;
    const size_t head_width = params.head_dim;
    const size_t width = heads * head_width;
    const size_t kv_width = key_heads * head_width;
    const size_t group_size = heads / key_heads;
    const size_t keys = params.key_length ? params.key_length : params.total_keys;
    if (params.causal) mask = nullptr;

    const cache_rows keys_in{key_data, params.key_scales, params.scale_group, params.kv_bf16};
    const cache_rows values_in{value_data, params.value_scales, params.scale_group, params.kv_bf16};

    if (is_single_gqa8_step(params)) {
        item_end = std::min<size_t>(item_end, 4);
        if (item_start >= item_end) return;
        size_t kv_base = params.key_start * head_width;
        size_t active_keys = keys;
        if (params.causal) {
            size_t first = 0;
            detail::causal_key_range(params.key_start, keys, params.query_positions[0], params.causal_window, &first,
                                     &active_keys);
            kv_base += first * head_width;
            active_keys -= first;
        } else if (mask != nullptr) {
            while (active_keys > 0 && mask[(active_keys - 1) * params.mask_key_stride] <= -1e8f) --active_keys;
        }
        for (size_t item = item_start; item < item_end; ++item) {
            const size_t h_begin = item * 2;
            if (active_keys == 0) {
                std::fill_n(output_data + h_begin * head_width, 2 * head_width, 0.0f);
                continue;
            }
            float largest0 = -std::numeric_limits<float>::infinity();
            float largest1 = -std::numeric_limits<float>::infinity();
            float* scores0 = scratch;
            float* scores1 = scratch + active_keys;
            const float* q0 = query + h_begin * head_width;
            const float* q1 = q0 + head_width;
            for (size_t k_idx = 0; k_idx < active_keys; ++k_idx) {
                const float b = mask != nullptr ? mask[k_idx * params.mask_key_stride] : 0.0f;
                if (b <= -1e8f) {
                    scores0[k_idx] = -std::numeric_limits<float>::infinity();
                    scores1[k_idx] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const size_t row_offset = kv_base + k_idx * head_width;
                const float s0 = keys_in.dot(q0, row_offset, head_width) * params.scale + b;
                const float s1 = keys_in.dot(q1, row_offset, head_width) * params.scale + b;
                scores0[k_idx] = s0;
                scores1[k_idx] = s1;
                largest0 = std::max(largest0, s0);
                largest1 = std::max(largest1, s1);
            }
            float total0 = 0.0f;
            float total1 = 0.0f;
            for (size_t k_idx = 0; k_idx < active_keys; ++k_idx) {
                scores0[k_idx] = scores0[k_idx] == -std::numeric_limits<float>::infinity()
                                     ? 0.0f
                                     : std::exp(scores0[k_idx] - largest0);
                scores1[k_idx] = scores1[k_idx] == -std::numeric_limits<float>::infinity()
                                     ? 0.0f
                                     : std::exp(scores1[k_idx] - largest1);
                total0 += scores0[k_idx];
                total1 += scores1[k_idx];
            }
            const float inv_total0 = 1.0f / total0;
            const float inv_total1 = 1.0f / total1;
            float* out0 = output_data + h_begin * head_width;
            float* out1 = out0 + head_width;
            std::fill_n(out0, 2 * head_width, 0.0f);
            for (size_t k_idx = 0; k_idx < active_keys; ++k_idx) {
                const float b = mask != nullptr ? mask[k_idx * params.mask_key_stride] : 0.0f;
                if (b <= -1e8f) continue;
                const size_t row_offset = kv_base + k_idx * head_width;
                values_in.accumulate(out0, row_offset, scores0[k_idx] * inv_total0, head_width);
                values_in.accumulate(out1, row_offset, scores1[k_idx] * inv_total1, head_width);
            }
        }
        return;
    }

    const size_t items = params.batch_size * rows * heads;
    item_end = std::min(item_end, items);
    for (size_t item = item_start; item < item_end; ++item) {
        const size_t row = item % rows;
        const size_t head = (item / rows) % heads;
        const size_t sample = item / (rows * heads);
        const size_t kv_head = head / group_size;
        const float* q = query + (sample * rows + row) * width + head * head_width;
        size_t kv_offset = sample * params.key_batch_stride + (params.key_start * key_heads + kv_head) * head_width;
        const float* bias = mask != nullptr ? mask + sample * params.mask_batch_stride +
                                                  head * params.mask_head_stride + row * params.mask_query_stride
                                            : nullptr;
        size_t active_keys = keys;
        if (params.causal) {
            size_t first = 0;
            detail::causal_key_range(params.key_start, keys, params.query_positions[row], params.causal_window, &first,
                                     &active_keys);
            kv_offset += first * kv_width;
            active_keys -= first;
        } else if (bias != nullptr) {
            while (active_keys > 0 && bias[(active_keys - 1) * params.mask_key_stride] <= -1e8f) --active_keys;
        }
        if (active_keys == 0) {
            std::fill_n(output_data + (sample * rows + row) * width + head * head_width, head_width, 0.0f);
            continue;
        }
        float largest = -std::numeric_limits<float>::infinity();
        for (size_t k_idx = 0; k_idx < active_keys; ++k_idx) {
            const float b = bias != nullptr ? bias[k_idx * params.mask_key_stride] : 0.0f;
            if (b <= -1e8f) {
                scratch[k_idx] = -std::numeric_limits<float>::infinity();
                continue;
            }
            scratch[k_idx] = keys_in.dot(q, kv_offset + k_idx * kv_width, head_width) * params.scale + b;
            largest = std::max(largest, scratch[k_idx]);
        }
        float total = 0.0f;
        for (size_t k_idx = 0; k_idx < active_keys; ++k_idx) {
            scratch[k_idx] =
                scratch[k_idx] == -std::numeric_limits<float>::infinity() ? 0.0f : std::exp(scratch[k_idx] - largest);
            total += scratch[k_idx];
        }
        const float inv_total = 1.0f / total;
        float* out = output_data + (sample * rows + row) * width + head * head_width;
        std::fill_n(out, head_width, 0.0f);
        for (size_t k_idx = 0; k_idx < active_keys; ++k_idx) {
            if (scratch[k_idx] == 0.0f) continue;
            const float weight = scratch[k_idx] * inv_total;
            values_in.accumulate(out, kv_offset + k_idx * kv_width, weight, head_width);
        }
    }
}

void attention_prefill_f32(const attention_f32_params& params, const float* query_data, const void* key_data,
                           const void* value_data, const float* mask, float* output_data) {
    if (params.query_heads == 0 || params.key_value_heads == 0 || params.query_heads % params.key_value_heads != 0 ||
        !valid_cache_format(params)) {
        return;
    }
    const size_t batch = params.batch_size;
    const size_t rows = params.query_length;
    const size_t heads = params.query_heads;
    const size_t key_heads = params.key_value_heads;
    const size_t head_width = params.head_dim;
    const size_t width = heads * head_width;
    const size_t kv_width = key_heads * head_width;
    const size_t keys = params.key_length ? params.key_length : params.total_keys;
    const size_t group_size = heads / key_heads;
    const size_t q_group_rows = group_size * rows;
    const size_t kv_groups = batch * key_heads;
    if (rows == 0 || keys == 0 || head_width == 0) return;

    struct PrefillScratch {
        std::vector<float> q_buf;
        std::vector<float> k_buf;
        std::vector<float> v_buf;
        std::vector<float> scores;
        std::vector<float> out_buf;
    };
    thread_local PrefillScratch tls;
    // Each key/value head is gathered (and BF16/INT8 converted) into contiguous F32 rows for the GEMMs.
    const bool gather = key_heads > 1 || params.key_scales != nullptr || params.kv_bf16;
    tls.q_buf.resize(q_group_rows * head_width);
    if (gather) {
        tls.k_buf.resize(keys * head_width);
        tls.v_buf.resize(keys * head_width);
    }
    tls.scores.resize(q_group_rows * keys);
    tls.out_buf.resize(q_group_rows * head_width);
    auto& q_buf = tls.q_buf;
    auto& k_buf = tls.k_buf;
    auto& v_buf = tls.v_buf;
    auto& scores = tls.scores;
    auto& out_buf = tls.out_buf;

    for (size_t g = 0; g < kv_groups; ++g) {
        const size_t sample = g / key_heads;
        const size_t kv_head = g % key_heads;
        const size_t first_q_head = kv_head * group_size;

        const float* q_src = query_data + sample * rows * width + first_q_head * head_width;
        for (size_t gh = 0; gh < group_size; ++gh) {
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(q_buf.data() + (gh * rows + r) * head_width, q_src + r * width + gh * head_width,
                            head_width * sizeof(float));
            }
        }

        const size_t kv_offset =
            sample * params.key_batch_stride + (params.key_start * key_heads + kv_head) * head_width;
        const float* k_mat = static_cast<const float*>(key_data) + kv_offset;
        const float* v_mat = static_cast<const float*>(value_data) + kv_offset;
        if (gather) {
            const cache_rows keys_in{key_data, params.key_scales, params.scale_group, params.kv_bf16};
            const cache_rows values_in{value_data, params.value_scales, params.scale_group, params.kv_bf16};
            for (size_t t = 0; t < keys; ++t) {
                keys_in.load(k_buf.data() + t * head_width, kv_offset + t * kv_width, head_width);
                values_in.load(v_buf.data() + t * head_width, kv_offset + t * kv_width, head_width);
            }
            k_mat = k_buf.data();
            v_mat = v_buf.data();
        }

        if (!detail::arch_sgemm_f32(true, q_group_rows, keys, head_width, params.scale, q_buf.data(), head_width, k_mat,
                                    head_width, scores.data(), keys)) {
            dense_linear_plan qk_plan{};
            if (make_dense_linear_plan(ynn_type_fp32, ynn_type_fp32, ynn_type_fp32, keys, head_width, &qk_plan) !=
                ynn_status_success) {
                return;
            }
            aligned_byte_buffer packed_k(qk_plan.total_bytes);
            pack_dense_linear_tiles(qk_plan, true, k_mat, head_width * sizeof(float), 0, qk_plan.blocks_n,
                                    packed_k.data());
            bool ta = false;
            size_t tm = 1, ab = 0;
            dense_linear_select_kernel(qk_plan, q_group_rows, &ta, &tm, &ab);
            aligned_byte_buffer pa(ab);
            const void* eff_q = q_buf.data();
            if (ta) {
                dense_linear_pack_a(qk_plan, q_group_rows, tm, eff_q, head_width * sizeof(float), pa.data());
                eff_q = pa.data();
            }
            dense_linear_run_tiles(qk_plan, q_group_rows, ta, tm, eff_q, head_width * sizeof(float), packed_k.data(),
                                   nullptr, scores.data(), keys, 0, qk_plan.blocks_n);
            if (params.scale != 1.0f) {
                for (float& s : scores) s *= params.scale;
            }
        }

        const auto mask_and_softmax = [&](size_t row_begin, size_t row_end) {
            for (size_t row_idx = row_begin; row_idx < row_end; ++row_idx) {
                const size_t gh = row_idx / rows;
                const size_t r = row_idx % rows;
                const size_t head = first_q_head + gh;
                float* s_row = scores.data() + row_idx * keys;
                if (params.causal) {
                    size_t key_begin = 0;
                    size_t key_end = 0;
                    detail::causal_key_range(params.key_start, keys, params.query_positions[r], params.causal_window,
                                             &key_begin, &key_end);
                    if (key_begin >= key_end) {
                        std::fill_n(s_row, keys, 0.0f);
                    } else {
                        softmax_f32(1, key_end - key_begin, false, s_row + key_begin, s_row + key_begin, 0, 1);
                        if (key_begin > 0) std::fill_n(s_row, key_begin, 0.0f);
                        if (key_end < keys) std::fill_n(s_row + key_end, keys - key_end, 0.0f);
                    }
                    continue;
                }
                if (mask != nullptr) {
                    const float* m_row = mask + sample * params.mask_batch_stride + head * params.mask_head_stride +
                                         r * params.mask_query_stride;
                    if (params.mask_key_stride == 1) {
                        for (size_t t = 0; t < keys; ++t) s_row[t] += m_row[t];
                    } else if (params.mask_key_stride == 0) {
                        const float mv = m_row[0];
                        for (size_t t = 0; t < keys; ++t) s_row[t] += mv;
                    } else {
                        for (size_t t = 0; t < keys; ++t) s_row[t] += m_row[t * params.mask_key_stride];
                    }
                }
                bool any_valid = false;
                for (size_t t = 0; t < keys; ++t) {
                    if (s_row[t] > -1e8f) {
                        any_valid = true;
                        break;
                    }
                }
                if (!any_valid) {
                    std::fill_n(s_row, keys, 0.0f);
                } else {
                    softmax_f32(1, keys, false, s_row, s_row, 0, 1);
                }
            }
        };
        if (q_group_rows * keys < 2048 || thread_count() <= 1) {
            mask_and_softmax(0, q_group_rows);
        } else {
            struct SoftmaxCtx {
                decltype(mask_and_softmax)* fn;
            } sctx{&mask_and_softmax};
            parallel_ranges(q_group_rows, 1, &sctx, [](void* raw, size_t begin, size_t end) {
                (*static_cast<SoftmaxCtx*>(raw)->fn)(begin, end);
            });
        }

        if (!detail::arch_sgemm_f32(false, q_group_rows, head_width, keys, 1.0f, scores.data(), keys, v_mat, head_width,
                                    out_buf.data(), head_width)) {
            dense_linear_plan pv_plan{};
            if (make_dense_linear_plan(ynn_type_fp32, ynn_type_fp32, ynn_type_fp32, head_width, keys, &pv_plan) !=
                ynn_status_success) {
                return;
            }
            aligned_byte_buffer packed_v(pv_plan.total_bytes);
            pack_dense_linear_tiles(pv_plan, false, v_mat, head_width * sizeof(float), 0, pv_plan.blocks_n,
                                    packed_v.data());
            bool ta2 = false;
            size_t tm2 = 1, ab2 = 0;
            dense_linear_select_kernel(pv_plan, q_group_rows, &ta2, &tm2, &ab2);
            aligned_byte_buffer pa2(ab2);
            const void* eff_p = scores.data();
            if (ta2) {
                dense_linear_pack_a(pv_plan, q_group_rows, tm2, eff_p, keys * sizeof(float), pa2.data());
                eff_p = pa2.data();
            }
            dense_linear_run_tiles(pv_plan, q_group_rows, ta2, tm2, eff_p, keys * sizeof(float), packed_v.data(),
                                   nullptr, out_buf.data(), head_width, 0, pv_plan.blocks_n);
        }

        float* out_dst = output_data + sample * rows * width + first_q_head * head_width;
        for (size_t gh = 0; gh < group_size; ++gh) {
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(out_dst + r * width + gh * head_width, out_buf.data() + (gh * rows + r) * head_width,
                            head_width * sizeof(float));
            }
        }
    }
}

} // namespace ynn
