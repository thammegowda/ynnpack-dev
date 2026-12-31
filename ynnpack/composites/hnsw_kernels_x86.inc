// Quantized HNSW distances of one query to R rows, included by hnsw_kernels_x86.cc once per instruction set.
// 4-bit and 2-bit weights are offset to unsigned, so their correction depends only on the query.

template <size_t R>
YNN_KERNEL_TARGET inline void dot_rows_i8(const uint8_t* const* rows, const int8_t* query, size_t bytes,
                                          int32_t* dots) noexcept {
    const __m512i flip = _mm512_set1_epi8(-128);
    __m512i sums[R];
    for (size_t r = 0; r < R; ++r) sums[r] = _mm512_setzero_si512();
    for (size_t c = 0; c < bytes; c += 64) {
        const __mmask64 mask = first_bytes(bytes - c);
        const __m512i q = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mask, query + c), flip);
        for (size_t r = 0; r < R; ++r) sums[r] = dot_i8(sums[r], q, _mm512_maskz_loadu_epi8(mask, rows[r] + c));
    }
    for (size_t r = 0; r < R; ++r) dots[r] = _mm512_reduce_add_epi32(sums[r]);
}

/// Every 16 weight bytes pair their low nibbles with 16 query bytes and their high nibbles with the next 16.
template <size_t R>
YNN_KERNEL_TARGET inline void dot_rows_i4(const uint8_t* const* rows, const int8_t* query, size_t bytes,
                                          int32_t* dots) noexcept {
    const __m512i flip = _mm512_set1_epi8(-0x78), low = _mm512_set1_epi8(0x0F), one = _mm512_set1_epi8(1);
    __m512i query_sum = _mm512_setzero_si512();
    __m512i sums[R];
    for (size_t r = 0; r < R; ++r) sums[r] = _mm512_setzero_si512();
    for (size_t c = 0; c < bytes; c += 64) {
        const size_t left = 2 * (bytes - c);
        const __m512i q0 = _mm512_maskz_loadu_epi8(first_bytes(left), query + 2 * c);
        const __m512i q1 = _mm512_maskz_loadu_epi8(first_bytes(left > 64 ? left - 64 : 0), query + 2 * c + 64);
        const __m512i q_low = _mm512_shuffle_i64x2(q0, q1, 0x88), q_high = _mm512_shuffle_i64x2(q0, q1, 0xDD);
        query_sum = dot_i4(dot_i4(query_sum, one, q0), one, q1);
        for (size_t r = 0; r < R; ++r) {
            const __m512i w = _mm512_xor_si512(_mm512_maskz_loadu_epi8(first_bytes(bytes - c), rows[r] + c), flip);
            sums[r] = dot_i4(sums[r], _mm512_and_si512(w, low), q_low);
            sums[r] = dot_i4(sums[r], _mm512_and_si512(_mm512_srli_epi16(w, 4), low), q_high);
        }
    }
    const int32_t correction = 8 * _mm512_reduce_add_epi32(query_sum);
    for (size_t r = 0; r < R; ++r) dots[r] = _mm512_reduce_add_epi32(sums[r]) - correction;
}

/// Bit pair `j` of weight byte `c` belongs to query byte `j * bytes + c`.
template <size_t R>
YNN_KERNEL_TARGET inline void dot_rows_i2(const uint8_t* const* rows, const int8_t* query, size_t bytes,
                                          int32_t* dots) noexcept {
    const __m512i flip = _mm512_set1_epi8(-0x56), low = _mm512_set1_epi8(0x03), one = _mm512_set1_epi8(1);
    __m512i query_sum = _mm512_setzero_si512();
    __m512i sums[R];
    for (size_t r = 0; r < R; ++r) sums[r] = _mm512_setzero_si512();
    for (size_t c = 0; c < bytes; c += 64) {
        const __mmask64 mask = first_bytes(bytes - c);
        const __m512i q0 = _mm512_maskz_loadu_epi8(mask, query + c);
        const __m512i q1 = _mm512_maskz_loadu_epi8(mask, query + bytes + c);
        const __m512i q2 = _mm512_maskz_loadu_epi8(mask, query + 2 * bytes + c);
        const __m512i q3 = _mm512_maskz_loadu_epi8(mask, query + 3 * bytes + c);
        query_sum = dot_i4(dot_i4(dot_i4(dot_i4(query_sum, one, q0), one, q1), one, q2), one, q3);
        for (size_t r = 0; r < R; ++r) {
            const __m512i w = _mm512_xor_si512(_mm512_maskz_loadu_epi8(mask, rows[r] + c), flip);
            sums[r] = dot_i4(sums[r], _mm512_and_si512(w, low), q0);
            sums[r] = dot_i4(sums[r], _mm512_and_si512(_mm512_srli_epi16(w, 2), low), q1);
            sums[r] = dot_i4(sums[r], _mm512_and_si512(_mm512_srli_epi16(w, 4), low), q2);
            sums[r] = dot_i4(sums[r], _mm512_and_si512(_mm512_srli_epi16(w, 6), low), q3);
        }
    }
    const int32_t correction = 2 * _mm512_reduce_add_epi32(query_sum);
    for (size_t r = 0; r < R; ++r) dots[r] = _mm512_reduce_add_epi32(sums[r]) - correction;
}

template <size_t R>
YNN_KERNEL_TARGET void score_slices(const uint8_t* const* slices, size_t width, int32_t bits, int32_t group_size,
                                    bool scale_fp16, bool zero_fp16, bool has_zero, const int8_t* q_i8,
                                    const float* q_scale, const float* q_bsum, float* scores) noexcept {
    const size_t G = static_cast<size_t>(group_size);
    const size_t B = width / G;
    const size_t block_bytes = G * static_cast<size_t>(bits) / 8;
    const size_t scale_offset = B * block_bytes;
    const size_t zero_offset = scale_offset + B * (scale_fp16 ? 2u : 4u);
    const size_t wsum_offset = zero_offset + (has_zero ? B * (zero_fp16 ? 2u : 4u) : 0u);
    for (size_t r = 0; r < R; ++r) scores[r] = 0.0f;
    for (size_t b = 0; b < B; ++b) {
        const uint8_t* rows[R];
        int32_t dots[R];
        for (size_t r = 0; r < R; ++r) rows[r] = slices[r] + b * block_bytes;
        const int8_t* query = q_i8 + b * G;
        if (bits == 8) {
            dot_rows_i8<R>(rows, query, block_bytes, dots);
            const int32_t offset = static_cast<int32_t>(q_bsum[b]) + 128;
            for (size_t r = 0; r < R; ++r) {
                int32_t wsum = 0;
                std::memcpy(&wsum, slices[r] + wsum_offset + b * sizeof(wsum), sizeof(wsum));
                dots[r] -= offset * wsum;
            }
        } else if (bits == 4) {
            dot_rows_i4<R>(rows, query, block_bytes, dots);
        } else {
            dot_rows_i2<R>(rows, query, block_bytes, dots);
        }
        for (size_t r = 0; r < R; ++r) {
            const float scale = q_scale[b] * hnsw_read_meta(slices[r] + scale_offset, scale_fp16, b);
            scores[r] += static_cast<float>(dots[r]) * scale;
            if (has_zero) scores[r] += q_bsum[b] * hnsw_read_meta(slices[r] + zero_offset, zero_fp16, b);
        }
    }
}
