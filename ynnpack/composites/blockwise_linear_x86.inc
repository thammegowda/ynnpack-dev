// Packed-linear kernels, included by blockwise_linear_x86.cc once per instruction set.

YNN_KERNEL_TARGET void eval_i8_tile_32x1(size_t B, size_t block_size, const uint8_t* p, const uint8_t* qp,
                                         const float* a_scale_base, const float* a_zp_base, float* y_base,
                                         size_t n_valid, float output_scale) noexcept {
    __m512 acc_lo = _mm512_setzero_ps();
    __m512 acc_hi = _mm512_setzero_ps();
    for (size_t b = 0; b < B; ++b) {
        __m512i d0_lo = _mm512_setzero_si512(), d0_hi = _mm512_setzero_si512();
        __m512i d1_lo = _mm512_setzero_si512(), d1_hi = _mm512_setzero_si512();
        __m512i d2_lo = _mm512_setzero_si512(), d2_hi = _mm512_setzero_si512();
        __m512i d3_lo = _mm512_setzero_si512(), d3_hi = _mm512_setzero_si512();
        size_t k = 0;
        for (; k + 16 <= block_size; k += 16, p += 512, qp += 16) {
            int32_t q0, q1, q2, q3;
            std::memcpy(&q0, qp + 0, sizeof(int32_t));
            std::memcpy(&q1, qp + 4, sizeof(int32_t));
            std::memcpy(&q2, qp + 8, sizeof(int32_t));
            std::memcpy(&q3, qp + 12, sizeof(int32_t));
            const __m512i qa0 = _mm512_set1_epi32(q0);
            const __m512i qa1 = _mm512_set1_epi32(q1);
            const __m512i qa2 = _mm512_set1_epi32(q2);
            const __m512i qa3 = _mm512_set1_epi32(q3);
            d0_lo = dot_i8(d0_lo, qa0, _mm512_loadu_si512(p + 0));
            d0_hi = dot_i8(d0_hi, qa0, _mm512_loadu_si512(p + 64));
            d1_lo = dot_i8(d1_lo, qa1, _mm512_loadu_si512(p + 128));
            d1_hi = dot_i8(d1_hi, qa1, _mm512_loadu_si512(p + 192));
            d2_lo = dot_i8(d2_lo, qa2, _mm512_loadu_si512(p + 256));
            d2_hi = dot_i8(d2_hi, qa2, _mm512_loadu_si512(p + 320));
            d3_lo = dot_i8(d3_lo, qa3, _mm512_loadu_si512(p + 384));
            d3_hi = dot_i8(d3_hi, qa3, _mm512_loadu_si512(p + 448));
        }
        __m512i d_lo = _mm512_add_epi32(_mm512_add_epi32(d0_lo, d1_lo), _mm512_add_epi32(d2_lo, d3_lo));
        __m512i d_hi = _mm512_add_epi32(_mm512_add_epi32(d0_hi, d1_hi), _mm512_add_epi32(d2_hi, d3_hi));
        for (; k < block_size; k += 4, p += 128, qp += 4) {
            int32_t q0 = 0;
            std::memcpy(&q0, qp, sizeof(int32_t));
            const __m512i qa0 = _mm512_set1_epi32(q0);
            d_lo = dot_i8(d_lo, qa0, _mm512_loadu_si512(p + 0));
            d_hi = dot_i8(d_hi, qa0, _mm512_loadu_si512(p + 64));
        }
        const __m512 ws_lo = _mm512_loadu_ps(reinterpret_cast<const float*>(p + 0));
        const __m512 ws_hi = _mm512_loadu_ps(reinterpret_cast<const float*>(p + 64));
        p += 128;
        const __m512i wsum_lo = _mm512_loadu_si512(p + 0);
        const __m512i wsum_hi = _mm512_loadu_si512(p + 64);
        p += 128;
        const int32_t zp_u8 = a_zp_base != nullptr ? static_cast<int32_t>(a_zp_base[b]) : 128;
        const __m512i vzp = _mm512_set1_epi32(zp_u8);
        const __m512 vas = _mm512_set1_ps(a_scale_base[b]);
        const __m512i corr_lo = _mm512_sub_epi32(d_lo, _mm512_mullo_epi32(wsum_lo, vzp));
        const __m512i corr_hi = _mm512_sub_epi32(d_hi, _mm512_mullo_epi32(wsum_hi, vzp));
        acc_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(corr_lo), _mm512_mul_ps(ws_lo, vas), acc_lo);
        acc_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(corr_hi), _mm512_mul_ps(ws_hi, vas), acc_hi);
    }
    store_row32_x86(y_base, acc_lo, acc_hi, n_valid, output_scale);
}

YNN_KERNEL_TARGET void eval_i8_tile_64x1(size_t B, size_t block_size, const uint8_t* p0, const uint8_t* p1,
                                         const uint8_t* qp, const float* a_scale_base, const float* a_zp_base,
                                         float* y_base, float output_scale) noexcept {
    __m512 acc0_lo = _mm512_setzero_ps(), acc0_hi = _mm512_setzero_ps();
    __m512 acc1_lo = _mm512_setzero_ps(), acc1_hi = _mm512_setzero_ps();
    for (size_t b = 0; b < B; ++b) {
        __m512i t0_lo0 = _mm512_setzero_si512(), t0_hi0 = _mm512_setzero_si512();
        __m512i t1_lo0 = _mm512_setzero_si512(), t1_hi0 = _mm512_setzero_si512();
        __m512i t0_lo1 = _mm512_setzero_si512(), t0_hi1 = _mm512_setzero_si512();
        __m512i t1_lo1 = _mm512_setzero_si512(), t1_hi1 = _mm512_setzero_si512();
        size_t k = 0;
        for (; k + 16 <= block_size; k += 16, p0 += 512, p1 += 512, qp += 16) {
            int32_t q0, q1, q2, q3;
            std::memcpy(&q0, qp + 0, sizeof(int32_t));
            std::memcpy(&q1, qp + 4, sizeof(int32_t));
            std::memcpy(&q2, qp + 8, sizeof(int32_t));
            std::memcpy(&q3, qp + 12, sizeof(int32_t));
            const __m512i qa0 = _mm512_set1_epi32(q0);
            const __m512i qa1 = _mm512_set1_epi32(q1);
            const __m512i qa2 = _mm512_set1_epi32(q2);
            const __m512i qa3 = _mm512_set1_epi32(q3);
            t0_lo0 = dot_i8(t0_lo0, qa0, _mm512_loadu_si512(p0 + 0));
            t0_hi0 = dot_i8(t0_hi0, qa0, _mm512_loadu_si512(p0 + 64));
            t1_lo0 = dot_i8(t1_lo0, qa0, _mm512_loadu_si512(p1 + 0));
            t1_hi0 = dot_i8(t1_hi0, qa0, _mm512_loadu_si512(p1 + 64));
            t0_lo1 = dot_i8(t0_lo1, qa1, _mm512_loadu_si512(p0 + 128));
            t0_hi1 = dot_i8(t0_hi1, qa1, _mm512_loadu_si512(p0 + 192));
            t1_lo1 = dot_i8(t1_lo1, qa1, _mm512_loadu_si512(p1 + 128));
            t1_hi1 = dot_i8(t1_hi1, qa1, _mm512_loadu_si512(p1 + 192));
            t0_lo0 = dot_i8(t0_lo0, qa2, _mm512_loadu_si512(p0 + 256));
            t0_hi0 = dot_i8(t0_hi0, qa2, _mm512_loadu_si512(p0 + 320));
            t1_lo0 = dot_i8(t1_lo0, qa2, _mm512_loadu_si512(p1 + 256));
            t1_hi0 = dot_i8(t1_hi0, qa2, _mm512_loadu_si512(p1 + 320));
            t0_lo1 = dot_i8(t0_lo1, qa3, _mm512_loadu_si512(p0 + 384));
            t0_hi1 = dot_i8(t0_hi1, qa3, _mm512_loadu_si512(p0 + 448));
            t1_lo1 = dot_i8(t1_lo1, qa3, _mm512_loadu_si512(p1 + 384));
            t1_hi1 = dot_i8(t1_hi1, qa3, _mm512_loadu_si512(p1 + 448));
        }
        __m512i d0_lo = _mm512_add_epi32(t0_lo0, t0_lo1), d0_hi = _mm512_add_epi32(t0_hi0, t0_hi1);
        __m512i d1_lo = _mm512_add_epi32(t1_lo0, t1_lo1), d1_hi = _mm512_add_epi32(t1_hi0, t1_hi1);
        for (; k < block_size; k += 4, p0 += 128, p1 += 128, qp += 4) {
            int32_t q0 = 0;
            std::memcpy(&q0, qp, sizeof(int32_t));
            const __m512i qa0 = _mm512_set1_epi32(q0);
            d0_lo = dot_i8(d0_lo, qa0, _mm512_loadu_si512(p0 + 0));
            d0_hi = dot_i8(d0_hi, qa0, _mm512_loadu_si512(p0 + 64));
            d1_lo = dot_i8(d1_lo, qa0, _mm512_loadu_si512(p1 + 0));
            d1_hi = dot_i8(d1_hi, qa0, _mm512_loadu_si512(p1 + 64));
        }
        const int32_t zp_u8 = a_zp_base != nullptr ? static_cast<int32_t>(a_zp_base[b]) : 128;
        const __m512i vzp = _mm512_set1_epi32(zp_u8);
        const __m512 vas = _mm512_set1_ps(a_scale_base[b]);

        const __m512 ws0_lo = _mm512_loadu_ps(reinterpret_cast<const float*>(p0 + 0));
        const __m512 ws0_hi = _mm512_loadu_ps(reinterpret_cast<const float*>(p0 + 64));
        const __m512i wsum0_lo = _mm512_loadu_si512(p0 + 128);
        const __m512i wsum0_hi = _mm512_loadu_si512(p0 + 192);
        p0 += 256;

        const __m512 ws1_lo = _mm512_loadu_ps(reinterpret_cast<const float*>(p1 + 0));
        const __m512 ws1_hi = _mm512_loadu_ps(reinterpret_cast<const float*>(p1 + 64));
        const __m512i wsum1_lo = _mm512_loadu_si512(p1 + 128);
        const __m512i wsum1_hi = _mm512_loadu_si512(p1 + 192);
        p1 += 256;

        acc0_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(d0_lo, _mm512_mullo_epi32(wsum0_lo, vzp))),
                                  _mm512_mul_ps(ws0_lo, vas), acc0_lo);
        acc0_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(d0_hi, _mm512_mullo_epi32(wsum0_hi, vzp))),
                                  _mm512_mul_ps(ws0_hi, vas), acc0_hi);
        acc1_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(d1_lo, _mm512_mullo_epi32(wsum1_lo, vzp))),
                                  _mm512_mul_ps(ws1_lo, vas), acc1_lo);
        acc1_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(d1_hi, _mm512_mullo_epi32(wsum1_hi, vzp))),
                                  _mm512_mul_ps(ws1_hi, vas), acc1_hi);
    }
    store_row32_x86(y_base + 0, acc0_lo, acc0_hi, 32, output_scale);
    store_row32_x86(y_base + 32, acc1_lo, acc1_hi, 32, output_scale);
}

YNN_KERNEL_TARGET void eval_i8_tile_128x1(size_t B, size_t block_size, const uint8_t* p0, const uint8_t* p1,
                                          const uint8_t* p2, const uint8_t* p3, const uint8_t* qp,
                                          const float* a_scale_base, const float* a_zp_base, float* y_base,
                                          float output_scale) noexcept {
    __m512 acc0_lo = _mm512_setzero_ps(), acc0_hi = _mm512_setzero_ps();
    __m512 acc1_lo = _mm512_setzero_ps(), acc1_hi = _mm512_setzero_ps();
    __m512 acc2_lo = _mm512_setzero_ps(), acc2_hi = _mm512_setzero_ps();
    __m512 acc3_lo = _mm512_setzero_ps(), acc3_hi = _mm512_setzero_ps();
    for (size_t b = 0; b < B; ++b) {
        __m512i d0_lo = _mm512_setzero_si512(), d0_hi = _mm512_setzero_si512();
        __m512i d1_lo = _mm512_setzero_si512(), d1_hi = _mm512_setzero_si512();
        __m512i d2_lo = _mm512_setzero_si512(), d2_hi = _mm512_setzero_si512();
        __m512i d3_lo = _mm512_setzero_si512(), d3_hi = _mm512_setzero_si512();
        size_t k = 0;
        for (; k + 8 <= block_size; k += 8, p0 += 256, p1 += 256, p2 += 256, p3 += 256, qp += 8) {
            int32_t q0, q1;
            std::memcpy(&q0, qp + 0, sizeof(int32_t));
            std::memcpy(&q1, qp + 4, sizeof(int32_t));
            const __m512i qa0 = _mm512_set1_epi32(q0);
            const __m512i qa1 = _mm512_set1_epi32(q1);
            d0_lo = dot_i8(d0_lo, qa0, _mm512_loadu_si512(p0 + 0));
            d0_hi = dot_i8(d0_hi, qa0, _mm512_loadu_si512(p0 + 64));
            d1_lo = dot_i8(d1_lo, qa0, _mm512_loadu_si512(p1 + 0));
            d1_hi = dot_i8(d1_hi, qa0, _mm512_loadu_si512(p1 + 64));
            d2_lo = dot_i8(d2_lo, qa0, _mm512_loadu_si512(p2 + 0));
            d2_hi = dot_i8(d2_hi, qa0, _mm512_loadu_si512(p2 + 64));
            d3_lo = dot_i8(d3_lo, qa0, _mm512_loadu_si512(p3 + 0));
            d3_hi = dot_i8(d3_hi, qa0, _mm512_loadu_si512(p3 + 64));

            d0_lo = dot_i8(d0_lo, qa1, _mm512_loadu_si512(p0 + 128));
            d0_hi = dot_i8(d0_hi, qa1, _mm512_loadu_si512(p0 + 192));
            d1_lo = dot_i8(d1_lo, qa1, _mm512_loadu_si512(p1 + 128));
            d1_hi = dot_i8(d1_hi, qa1, _mm512_loadu_si512(p1 + 192));
            d2_lo = dot_i8(d2_lo, qa1, _mm512_loadu_si512(p2 + 128));
            d2_hi = dot_i8(d2_hi, qa1, _mm512_loadu_si512(p2 + 192));
            d3_lo = dot_i8(d3_lo, qa1, _mm512_loadu_si512(p3 + 128));
            d3_hi = dot_i8(d3_hi, qa1, _mm512_loadu_si512(p3 + 192));
        }
        for (; k < block_size; k += 4, p0 += 128, p1 += 128, p2 += 128, p3 += 128, qp += 4) {
            int32_t q0 = 0;
            std::memcpy(&q0, qp, sizeof(int32_t));
            const __m512i qa0 = _mm512_set1_epi32(q0);
            d0_lo = dot_i8(d0_lo, qa0, _mm512_loadu_si512(p0 + 0));
            d0_hi = dot_i8(d0_hi, qa0, _mm512_loadu_si512(p0 + 64));
            d1_lo = dot_i8(d1_lo, qa0, _mm512_loadu_si512(p1 + 0));
            d1_hi = dot_i8(d1_hi, qa0, _mm512_loadu_si512(p1 + 64));
            d2_lo = dot_i8(d2_lo, qa0, _mm512_loadu_si512(p2 + 0));
            d2_hi = dot_i8(d2_hi, qa0, _mm512_loadu_si512(p2 + 64));
            d3_lo = dot_i8(d3_lo, qa0, _mm512_loadu_si512(p3 + 0));
            d3_hi = dot_i8(d3_hi, qa0, _mm512_loadu_si512(p3 + 64));
        }
        const int32_t zp_u8 = a_zp_base != nullptr ? static_cast<int32_t>(a_zp_base[b]) : 128;
        const __m512i vzp = _mm512_set1_epi32(zp_u8);
        const __m512 vas = _mm512_set1_ps(a_scale_base[b]);

        acc0_lo = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(d0_lo, _mm512_mullo_epi32(_mm512_loadu_si512(p0 + 128), vzp))),
            _mm512_mul_ps(_mm512_loadu_ps(reinterpret_cast<const float*>(p0 + 0)), vas), acc0_lo);
        acc0_hi = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(d0_hi, _mm512_mullo_epi32(_mm512_loadu_si512(p0 + 192), vzp))),
            _mm512_mul_ps(_mm512_loadu_ps(reinterpret_cast<const float*>(p0 + 64)), vas), acc0_hi);
        p0 += 256;

        acc1_lo = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(d1_lo, _mm512_mullo_epi32(_mm512_loadu_si512(p1 + 128), vzp))),
            _mm512_mul_ps(_mm512_loadu_ps(reinterpret_cast<const float*>(p1 + 0)), vas), acc1_lo);
        acc1_hi = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(d1_hi, _mm512_mullo_epi32(_mm512_loadu_si512(p1 + 192), vzp))),
            _mm512_mul_ps(_mm512_loadu_ps(reinterpret_cast<const float*>(p1 + 64)), vas), acc1_hi);
        p1 += 256;

        acc2_lo = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(d2_lo, _mm512_mullo_epi32(_mm512_loadu_si512(p2 + 128), vzp))),
            _mm512_mul_ps(_mm512_loadu_ps(reinterpret_cast<const float*>(p2 + 0)), vas), acc2_lo);
        acc2_hi = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(d2_hi, _mm512_mullo_epi32(_mm512_loadu_si512(p2 + 192), vzp))),
            _mm512_mul_ps(_mm512_loadu_ps(reinterpret_cast<const float*>(p2 + 64)), vas), acc2_hi);
        p2 += 256;

        acc3_lo = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(d3_lo, _mm512_mullo_epi32(_mm512_loadu_si512(p3 + 128), vzp))),
            _mm512_mul_ps(_mm512_loadu_ps(reinterpret_cast<const float*>(p3 + 0)), vas), acc3_lo);
        acc3_hi = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_sub_epi32(d3_hi, _mm512_mullo_epi32(_mm512_loadu_si512(p3 + 192), vzp))),
            _mm512_mul_ps(_mm512_loadu_ps(reinterpret_cast<const float*>(p3 + 64)), vas), acc3_hi);
        p3 += 256;
    }
    store_row32_x86(y_base + 0, acc0_lo, acc0_hi, 32, output_scale);
    store_row32_x86(y_base + 32, acc1_lo, acc1_hi, 32, output_scale);
    store_row32_x86(y_base + 64, acc2_lo, acc2_hi, 32, output_scale);
    store_row32_x86(y_base + 96, acc3_lo, acc3_hi, 32, output_scale);
}

YNN_KERNEL_TARGET void dispatch_i8_tiles(size_t M, size_t N, size_t B, size_t a_row_stride, size_t block_size,
                                         float output_scale, const uint8_t* packed_ptr, const uint8_t* act_u8,
                                         const float* act_scale, const float* act_zp, float* y, size_t y_stride,
                                         size_t t_begin, size_t t_end) noexcept {
    const size_t block_bytes = block_size * 32 + 256;
    const size_t tile_bytes = B * block_bytes;

    if (M == 1) {
        size_t tile = t_begin;
        if (!(y_stride == 32 && t_end == t_begin + 1)) {
            for (; tile + 4 <= t_end && (tile + 4) * 32 <= N; tile += 4) {
                eval_i8_tile_128x1(B, block_size, packed_ptr + tile * tile_bytes, packed_ptr + (tile + 1) * tile_bytes,
                                   packed_ptr + (tile + 2) * tile_bytes, packed_ptr + (tile + 3) * tile_bytes, act_u8,
                                   act_scale, act_zp, y + tile * 32, output_scale);
            }
            for (; tile + 2 <= t_end && (tile + 2) * 32 <= N; tile += 2) {
                eval_i8_tile_64x1(B, block_size, packed_ptr + tile * tile_bytes, packed_ptr + (tile + 1) * tile_bytes,
                                  act_u8, act_scale, act_zp, y + tile * 32, output_scale);
            }
        }
        for (; tile < t_end; ++tile) {
            const size_t n0 = tile * 32;
            const size_t n_valid = std::min<size_t>(32, N - n0);
            const size_t col_off = (y_stride == 32 && t_end == t_begin + 1) ? 0 : n0;
            eval_i8_tile_32x1(B, block_size, packed_ptr + tile * tile_bytes, act_u8, act_scale, act_zp, y + col_off,
                              n_valid, output_scale);
        }
        return;
    }

    constexpr size_t M_TILE = 32;
    alignas(64) float acc_buf[M_TILE][32];
    for (size_t tile = t_begin; tile < t_end; ++tile) {
        const size_t n0 = tile * 32;
        const size_t n_valid = std::min<size_t>(32, N - n0);
        const size_t col_off = (y_stride == 32 && t_end == t_begin + 1) ? 0 : n0;
        const uint8_t* tile_ptr = packed_ptr + tile * tile_bytes;

        for (size_t m0 = 0; m0 < M; m0 += M_TILE) {
            const size_t m_count = std::min<size_t>(M_TILE, M - m0);
            std::memset(acc_buf, 0, m_count * 32 * sizeof(float));
            const uint8_t* p_block = tile_ptr;
            for (size_t b = 0; b < B; ++b, p_block += block_bytes) {
                const auto* sp = reinterpret_cast<const float*>(p_block + block_size * 32);
                const __m512 ws_lo = _mm512_loadu_ps(sp + 0);
                const __m512 ws_hi = _mm512_loadu_ps(sp + 16);
                const __m512i wsum_lo = _mm512_loadu_si512(p_block + block_size * 32 + 128);
                const __m512i wsum_hi = _mm512_loadu_si512(p_block + block_size * 32 + 192);

                size_t m = 0;
                for (; m + 4 <= m_count; m += 4) {
                    __m512i d0_lo = _mm512_setzero_si512(), d0_hi = _mm512_setzero_si512();
                    __m512i d1_lo = _mm512_setzero_si512(), d1_hi = _mm512_setzero_si512();
                    __m512i d2_lo = _mm512_setzero_si512(), d2_hi = _mm512_setzero_si512();
                    __m512i d3_lo = _mm512_setzero_si512(), d3_hi = _mm512_setzero_si512();
                    const uint8_t* p_k = p_block;
                    const uint8_t* q0 = act_u8 + (m0 + m + 0) * a_row_stride + b * block_size;
                    const uint8_t* q1 = act_u8 + (m0 + m + 1) * a_row_stride + b * block_size;
                    const uint8_t* q2 = act_u8 + (m0 + m + 2) * a_row_stride + b * block_size;
                    const uint8_t* q3 = act_u8 + (m0 + m + 3) * a_row_stride + b * block_size;
                    for (size_t k = 0; k < block_size; k += 4, p_k += 128) {
                        const __m512i w_lo = _mm512_loadu_si512(p_k + 0);
                        const __m512i w_hi = _mm512_loadu_si512(p_k + 64);
                        int32_t v0, v1, v2, v3;
                        std::memcpy(&v0, q0 + k, 4);
                        std::memcpy(&v1, q1 + k, 4);
                        std::memcpy(&v2, q2 + k, 4);
                        std::memcpy(&v3, q3 + k, 4);
                        const __m512i a0 = _mm512_set1_epi32(v0), a1 = _mm512_set1_epi32(v1);
                        const __m512i a2 = _mm512_set1_epi32(v2), a3 = _mm512_set1_epi32(v3);
                        d0_lo = dot_i8(d0_lo, a0, w_lo);
                        d0_hi = dot_i8(d0_hi, a0, w_hi);
                        d1_lo = dot_i8(d1_lo, a1, w_lo);
                        d1_hi = dot_i8(d1_hi, a1, w_hi);
                        d2_lo = dot_i8(d2_lo, a2, w_lo);
                        d2_hi = dot_i8(d2_hi, a2, w_hi);
                        d3_lo = dot_i8(d3_lo, a3, w_lo);
                        d3_hi = dot_i8(d3_hi, a3, w_hi);
                    }
                    const __m512i d_los[4]{d0_lo, d1_lo, d2_lo, d3_lo};
                    const __m512i d_his[4]{d0_hi, d1_hi, d2_hi, d3_hi};
                    for (size_t r = 0; r < 4; ++r) {
                        const size_t idx = (m0 + m + r) * B + b;
                        const int32_t zp_u8 = act_zp != nullptr ? static_cast<int32_t>(act_zp[idx]) : 128;
                        const __m512i vzp = _mm512_set1_epi32(zp_u8);
                        const __m512 vas = _mm512_set1_ps(act_scale[idx]);
                        _mm512_store_ps(acc_buf[m + r] + 0,
                                        _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(
                                                            d_los[r], _mm512_mullo_epi32(wsum_lo, vzp))),
                                                        _mm512_mul_ps(ws_lo, vas), _mm512_load_ps(acc_buf[m + r] + 0)));
                        _mm512_store_ps(
                            acc_buf[m + r] + 16,
                            _mm512_fmadd_ps(
                                _mm512_cvtepi32_ps(_mm512_sub_epi32(d_his[r], _mm512_mullo_epi32(wsum_hi, vzp))),
                                _mm512_mul_ps(ws_hi, vas), _mm512_load_ps(acc_buf[m + r] + 16)));
                    }
                }
                for (; m < m_count; ++m) {
                    __m512i d_lo = _mm512_setzero_si512(), d_hi = _mm512_setzero_si512();
                    const uint8_t* p_k = p_block;
                    const uint8_t* q0 = act_u8 + (m0 + m) * a_row_stride + b * block_size;
                    for (size_t k = 0; k < block_size; k += 4, p_k += 128) {
                        int32_t v0 = 0;
                        std::memcpy(&v0, q0 + k, 4);
                        const __m512i a0 = _mm512_set1_epi32(v0);
                        d_lo = dot_i8(d_lo, a0, _mm512_loadu_si512(p_k + 0));
                        d_hi = dot_i8(d_hi, a0, _mm512_loadu_si512(p_k + 64));
                    }
                    const size_t idx = (m0 + m) * B + b;
                    const int32_t zp_u8 = act_zp != nullptr ? static_cast<int32_t>(act_zp[idx]) : 128;
                    const __m512i vzp = _mm512_set1_epi32(zp_u8);
                    const __m512 vas = _mm512_set1_ps(act_scale[idx]);
                    _mm512_store_ps(
                        acc_buf[m] + 0,
                        _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(d_lo, _mm512_mullo_epi32(wsum_lo, vzp))),
                                        _mm512_mul_ps(ws_lo, vas), _mm512_load_ps(acc_buf[m] + 0)));
                    _mm512_store_ps(
                        acc_buf[m] + 16,
                        _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(d_hi, _mm512_mullo_epi32(wsum_hi, vzp))),
                                        _mm512_mul_ps(ws_hi, vas), _mm512_load_ps(acc_buf[m] + 16)));
                }
            }
            for (size_t m = 0; m < m_count; ++m) {
                store_row32_x86(y + (m0 + m) * y_stride + col_off, _mm512_load_ps(acc_buf[m] + 0),
                                _mm512_load_ps(acc_buf[m] + 16), n_valid, output_scale);
            }
        }
    }
}

template <bool HAS_ZERO>
YNN_KERNEL_TARGET void dispatch_i4_tiles(size_t M, size_t N, size_t B, size_t block_size, float output_scale,
                                         const uint8_t* packed_ptr, const uint8_t* act_u8, const float* act_scale,
                                         const float* act_bsum, float* y, size_t t_begin, size_t t_end) noexcept {
    const size_t chunks = block_size / 32;
    const size_t weight_bytes = chunks * 512;
    const size_t block_bytes = weight_bytes + 64 + (HAS_ZERO ? 64 : 0) + 128;
    const size_t tile_bytes = B * block_bytes;
    const __m512i low_mask = _mm512_set1_epi8(0x0F);
    const __m512i sign_lut = _mm512_set_epi8(-1, -2, -3, -4, -5, -6, -7, -8, 7, 6, 5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5,
                                             -6, -7, -8, 7, 6, 5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5, -6, -7, -8, 7, 6,
                                             5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5, -6, -7, -8, 7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i v128 = _mm512_set1_epi32(128);

    if (M == 1) {
        size_t tile = t_begin;
        for (; tile + 2 <= t_end && (tile + 2) * 32 <= N; tile += 2) {
            __m512 a0_lo = _mm512_setzero_ps(), a0_hi = _mm512_setzero_ps();
            __m512 a1_lo = _mm512_setzero_ps(), a1_hi = _mm512_setzero_ps();
            const uint8_t* p0 = packed_ptr + tile * tile_bytes;
            const uint8_t* p1 = packed_ptr + (tile + 1) * tile_bytes;
            const uint8_t* qp = act_u8;
            for (size_t b = 0; b < B; ++b) {
                __m512i d0_lo = _mm512_setzero_si512(), d0_hi = _mm512_setzero_si512();
                __m512i d1_lo = _mm512_setzero_si512(), d1_hi = _mm512_setzero_si512();
                for (size_t c = 0; c < chunks; ++c, qp += 32) {
                    for (size_t step = 0; step < 4; ++step, p0 += 128, p1 += 128) {
                        int32_t qe_dw = 0, qo_dw = 0;
                        std::memcpy(&qe_dw, qp + step * 4, 4);
                        std::memcpy(&qo_dw, qp + 16 + step * 4, 4);
                        const __m512i qe = _mm512_set1_epi32(qe_dw);
                        const __m512i qo = _mm512_set1_epi32(qo_dw);
                        const __m512i r0_lo = _mm512_loadu_si512(p0 + 0), r0_hi = _mm512_loadu_si512(p0 + 64);
                        const __m512i r1_lo = _mm512_loadu_si512(p1 + 0), r1_hi = _mm512_loadu_si512(p1 + 64);
                        d0_lo = dot_i4(d0_lo, qe, _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(r0_lo, low_mask)));
                        d0_hi = dot_i4(d0_hi, qe, _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(r0_hi, low_mask)));
                        d1_lo = dot_i4(d1_lo, qe, _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(r1_lo, low_mask)));
                        d1_hi = dot_i4(d1_hi, qe, _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(r1_hi, low_mask)));
                        d0_lo = dot_i4(
                            d0_lo, qo,
                            _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(_mm512_srli_epi16(r0_lo, 4), low_mask)));
                        d0_hi = dot_i4(
                            d0_hi, qo,
                            _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(_mm512_srli_epi16(r0_hi, 4), low_mask)));
                        d1_lo = dot_i4(
                            d1_lo, qo,
                            _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(_mm512_srli_epi16(r1_lo, 4), low_mask)));
                        d1_hi = dot_i4(
                            d1_hi, qo,
                            _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(_mm512_srli_epi16(r1_hi, 4), low_mask)));
                    }
                }
                const __m512 ws0_lo = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 0)));
                const __m512 ws0_hi = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 32)));
                const __m512 ws1_lo = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 0)));
                const __m512 ws1_hi = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 32)));
                p0 += 64;
                p1 += 64;
                __m512 wz0_lo = _mm512_setzero_ps(), wz0_hi = _mm512_setzero_ps();
                __m512 wz1_lo = _mm512_setzero_ps(), wz1_hi = _mm512_setzero_ps();
                if constexpr (HAS_ZERO) {
                    wz0_lo = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 0)));
                    wz0_hi = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 32)));
                    wz1_lo = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 0)));
                    wz1_hi = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 32)));
                    p0 += 64;
                    p1 += 64;
                }
                const __m512 vas = _mm512_set1_ps(act_scale[b]);
                a0_lo = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_sub_epi32(d0_lo, _mm512_mullo_epi32(_mm512_loadu_si512(p0 + 0), v128))),
                    _mm512_mul_ps(ws0_lo, vas), a0_lo);
                a0_hi = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_sub_epi32(d0_hi, _mm512_mullo_epi32(_mm512_loadu_si512(p0 + 64), v128))),
                    _mm512_mul_ps(ws0_hi, vas), a0_hi);
                a1_lo = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_sub_epi32(d1_lo, _mm512_mullo_epi32(_mm512_loadu_si512(p1 + 0), v128))),
                    _mm512_mul_ps(ws1_lo, vas), a1_lo);
                a1_hi = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_sub_epi32(d1_hi, _mm512_mullo_epi32(_mm512_loadu_si512(p1 + 64), v128))),
                    _mm512_mul_ps(ws1_hi, vas), a1_hi);
                p0 += 128;
                p1 += 128;
                if constexpr (HAS_ZERO) {
                    const __m512 vaz = _mm512_set1_ps(act_bsum[b]);
                    a0_lo = _mm512_fmadd_ps(wz0_lo, vaz, a0_lo);
                    a0_hi = _mm512_fmadd_ps(wz0_hi, vaz, a0_hi);
                    a1_lo = _mm512_fmadd_ps(wz1_lo, vaz, a1_lo);
                    a1_hi = _mm512_fmadd_ps(wz1_hi, vaz, a1_hi);
                }
            }
            store_row32_x86(y + tile * 32 + 0, a0_lo, a0_hi, 32, output_scale);
            store_row32_x86(y + tile * 32 + 32, a1_lo, a1_hi, 32, output_scale);
        }
        for (; tile < t_end; ++tile) {
            const size_t n0 = tile * 32;
            const size_t n_valid = std::min<size_t>(32, N - n0);
            const uint8_t* tile_ptr = packed_ptr + tile * tile_bytes;
            __m512 acc_lo = _mm512_setzero_ps(), acc_hi = _mm512_setzero_ps();
            const uint8_t* p = tile_ptr;
            const uint8_t* qp = act_u8;
            for (size_t b = 0; b < B; ++b) {
                __m512i d0_lo = _mm512_setzero_si512(), d0_hi = _mm512_setzero_si512();
                __m512i d1_lo = _mm512_setzero_si512(), d1_hi = _mm512_setzero_si512();
                for (size_t c = 0; c < chunks; ++c, qp += 32) {
                    for (size_t step = 0; step < 4; ++step, p += 128) {
                        int32_t qe_dw = 0, qo_dw = 0;
                        std::memcpy(&qe_dw, qp + step * 4, 4);
                        std::memcpy(&qo_dw, qp + 16 + step * 4, 4);
                        const __m512i qe = _mm512_set1_epi32(qe_dw);
                        const __m512i qo = _mm512_set1_epi32(qo_dw);
                        const __m512i r_lo = _mm512_loadu_si512(p + 0);
                        const __m512i r_hi = _mm512_loadu_si512(p + 64);
                        const __m512i we_lo = _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(r_lo, low_mask));
                        const __m512i wo_lo =
                            _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(_mm512_srli_epi16(r_lo, 4), low_mask));
                        const __m512i we_hi = _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(r_hi, low_mask));
                        const __m512i wo_hi =
                            _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(_mm512_srli_epi16(r_hi, 4), low_mask));
                        d0_lo = dot_i4(d0_lo, qe, we_lo);
                        d0_hi = dot_i4(d0_hi, qe, we_hi);
                        d1_lo = dot_i4(d1_lo, qo, wo_lo);
                        d1_hi = dot_i4(d1_hi, qo, wo_hi);
                    }
                }
                const __m512 ws_lo = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0)));
                const __m512 ws_hi = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));
                p += 64;
                __m512 wz_lo = _mm512_setzero_ps(), wz_hi = _mm512_setzero_ps();
                if constexpr (HAS_ZERO) {
                    wz_lo = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0)));
                    wz_hi = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));
                    p += 64;
                }
                const __m512i wsum_lo = _mm512_loadu_si512(p + 0);
                const __m512i wsum_hi = _mm512_loadu_si512(p + 64);
                p += 128;
                const __m512 vas = _mm512_set1_ps(act_scale[b]);
                const __m512i corr_lo =
                    _mm512_sub_epi32(_mm512_add_epi32(d0_lo, d1_lo), _mm512_mullo_epi32(wsum_lo, v128));
                const __m512i corr_hi =
                    _mm512_sub_epi32(_mm512_add_epi32(d0_hi, d1_hi), _mm512_mullo_epi32(wsum_hi, v128));
                acc_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(corr_lo), _mm512_mul_ps(ws_lo, vas), acc_lo);
                acc_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(corr_hi), _mm512_mul_ps(ws_hi, vas), acc_hi);
                if constexpr (HAS_ZERO) {
                    const __m512 vaz = _mm512_set1_ps(act_bsum[b]);
                    acc_lo = _mm512_fmadd_ps(wz_lo, vaz, acc_lo);
                    acc_hi = _mm512_fmadd_ps(wz_hi, vaz, acc_hi);
                }
            }
            store_row32_x86(y + n0, acc_lo, acc_hi, n_valid, output_scale);
        }
        return;
    }

    for (size_t tile = t_begin; tile < t_end; ++tile) {
        const size_t n0 = tile * 32;
        const size_t n_valid = std::min<size_t>(32, N - n0);
        const uint8_t* tile_ptr = packed_ptr + tile * tile_bytes;
        constexpr size_t M_TILE = 32;
        alignas(64) float acc_buf[M_TILE][32];
        for (size_t m0 = 0; m0 < M; m0 += M_TILE) {
            const size_t m_count = std::min<size_t>(M_TILE, M - m0);
            std::memset(acc_buf, 0, m_count * 32 * sizeof(float));
            const uint8_t* p_block = tile_ptr;
            for (size_t b = 0; b < B; ++b, p_block += block_bytes) {
                const uint8_t* meta = p_block + weight_bytes;
                const __m512 ws_lo = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(meta + 0)));
                const __m512 ws_hi = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(meta + 32)));
                meta += 64;
                __m512 wz_lo = _mm512_setzero_ps(), wz_hi = _mm512_setzero_ps();
                if constexpr (HAS_ZERO) {
                    wz_lo = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(meta + 0)));
                    wz_hi = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(meta + 32)));
                    meta += 64;
                }
                const __m512i wsum_lo = _mm512_loadu_si512(meta + 0);
                const __m512i wsum_hi = _mm512_loadu_si512(meta + 64);

                for (size_t m = 0; m < m_count; ++m) {
                    __m512i d0_lo = _mm512_setzero_si512(), d0_hi = _mm512_setzero_si512();
                    __m512i d1_lo = _mm512_setzero_si512(), d1_hi = _mm512_setzero_si512();
                    const uint8_t* p = p_block;
                    const uint8_t* qp = act_u8 + ((m0 + m) * B + b) * block_size;
                    for (size_t c = 0; c < chunks; ++c, qp += 32) {
                        for (size_t step = 0; step < 4; ++step, p += 128) {
                            int32_t qe_dw = 0, qo_dw = 0;
                            std::memcpy(&qe_dw, qp + step * 4, 4);
                            std::memcpy(&qo_dw, qp + 16 + step * 4, 4);
                            const __m512i qe = _mm512_set1_epi32(qe_dw);
                            const __m512i qo = _mm512_set1_epi32(qo_dw);
                            const __m512i r_lo = _mm512_loadu_si512(p + 0);
                            const __m512i r_hi = _mm512_loadu_si512(p + 64);
                            const __m512i we_lo = _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(r_lo, low_mask));
                            const __m512i wo_lo =
                                _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(_mm512_srli_epi16(r_lo, 4), low_mask));
                            const __m512i we_hi = _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(r_hi, low_mask));
                            const __m512i wo_hi =
                                _mm512_shuffle_epi8(sign_lut, _mm512_and_si512(_mm512_srli_epi16(r_hi, 4), low_mask));
                            d0_lo = dot_i4(d0_lo, qe, we_lo);
                            d0_hi = dot_i4(d0_hi, qe, we_hi);
                            d1_lo = dot_i4(d1_lo, qo, wo_lo);
                            d1_hi = dot_i4(d1_hi, qo, wo_hi);
                        }
                    }
                    const size_t idx = (m0 + m) * B + b;
                    const __m512 vas = _mm512_set1_ps(act_scale[idx]);
                    const __m512i corr_lo =
                        _mm512_sub_epi32(_mm512_add_epi32(d0_lo, d1_lo), _mm512_mullo_epi32(wsum_lo, v128));
                    const __m512i corr_hi =
                        _mm512_sub_epi32(_mm512_add_epi32(d0_hi, d1_hi), _mm512_mullo_epi32(wsum_hi, v128));
                    __m512 a_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(corr_lo), _mm512_mul_ps(ws_lo, vas),
                                                  _mm512_load_ps(acc_buf[m] + 0));
                    __m512 a_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(corr_hi), _mm512_mul_ps(ws_hi, vas),
                                                  _mm512_load_ps(acc_buf[m] + 16));
                    if constexpr (HAS_ZERO) {
                        const __m512 vaz = _mm512_set1_ps(act_bsum[idx]);
                        a_lo = _mm512_fmadd_ps(wz_lo, vaz, a_lo);
                        a_hi = _mm512_fmadd_ps(wz_hi, vaz, a_hi);
                    }
                    _mm512_store_ps(acc_buf[m] + 0, a_lo);
                    _mm512_store_ps(acc_buf[m] + 16, a_hi);
                }
            }
            for (size_t m = 0; m < m_count; ++m) {
                store_row32_x86(y + (m0 + m) * N + n0, _mm512_load_ps(acc_buf[m] + 0), _mm512_load_ps(acc_buf[m] + 16),
                                n_valid, output_scale);
            }
        }
    }
}

YNN_KERNEL_TARGET void dispatch_symmetric_lowbit(int32_t bits, size_t M, size_t N, size_t B, size_t padded_block,
                                                 float output_scale, const uint8_t* packed_ptr, const uint8_t* act_u8,
                                                 const float* act_scale, float* y, size_t y_stride, size_t t_begin,
                                                 size_t t_end) noexcept {
    const size_t chunks = padded_block / 32;
    const size_t weight_bytes = chunks * static_cast<size_t>(bits) * 128;
    const size_t block_bytes = weight_bytes + 256;
    const size_t tile_bytes = B * block_bytes;
    const __m512i v128 = _mm512_set1_epi32(128);
    const __m512i mask4 = _mm512_set1_epi8(0x0F);
    const __m512i lut4 = _mm512_set_epi8(-1, -2, -3, -4, -5, -6, -7, -8, 7, 6, 5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5, -6,
                                         -7, -8, 7, 6, 5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5, -6, -7, -8, 7, 6, 5, 4, 3,
                                         2, 1, 0, -1, -2, -3, -4, -5, -6, -7, -8, 7, 6, 5, 4, 3, 2, 1, 0);
    const __m512i mask2 = _mm512_set1_epi8(0x03);
    const __m512i lut2 = _mm512_set_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                         0, 0, -1, -2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, 1, 0, 0, 0, 0,
                                         0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, 1, 0);

    constexpr size_t M_TILE = 32;
    alignas(64) float acc_buf[M_TILE][32];
    for (size_t tile = t_begin; tile < t_end; ++tile) {
        const size_t n0 = tile * 32;
        const size_t n_valid = std::min<size_t>(32, N - n0);
        const size_t col_off = (y_stride == 32 && t_end == t_begin + 1) ? 0 : n0;
        const uint8_t* tile_ptr = packed_ptr + tile * tile_bytes;

        for (size_t m0 = 0; m0 < M; m0 += M_TILE) {
            const size_t m_count = std::min<size_t>(M_TILE, M - m0);
            std::memset(acc_buf, 0, m_count * 32 * sizeof(float));
            const uint8_t* p_block = tile_ptr;
            for (size_t b = 0; b < B; ++b, p_block += block_bytes) {
                const auto* sp = reinterpret_cast<const float*>(p_block + weight_bytes);
                const __m512 ws_lo = _mm512_loadu_ps(sp + 0);
                const __m512 ws_hi = _mm512_loadu_ps(sp + 16);
                const __m512i wsum_lo = _mm512_loadu_si512(p_block + weight_bytes + 128);
                const __m512i wsum_hi = _mm512_loadu_si512(p_block + weight_bytes + 192);

                for (size_t m = 0; m < m_count; ++m) {
                    __m512i d0_lo = _mm512_setzero_si512(), d0_hi = _mm512_setzero_si512();
                    __m512i d1_lo = _mm512_setzero_si512(), d1_hi = _mm512_setzero_si512();
                    const uint8_t* p = p_block;
                    const uint8_t* qp = act_u8 + ((m0 + m) * B + b) * padded_block;
                    if (bits == 4) {
                        for (size_t c = 0; c < chunks; ++c, qp += 32) {
                            for (size_t step = 0; step < 4; ++step, p += 128) {
                                int32_t qe_dw = 0, qo_dw = 0;
                                std::memcpy(&qe_dw, qp + step * 4, 4);
                                std::memcpy(&qo_dw, qp + 16 + step * 4, 4);
                                const __m512i qe = _mm512_set1_epi32(qe_dw);
                                const __m512i qo = _mm512_set1_epi32(qo_dw);
                                const __m512i r_lo = _mm512_loadu_si512(p + 0);
                                const __m512i r_hi = _mm512_loadu_si512(p + 64);
                                d0_lo = dot_i4(d0_lo, qe, _mm512_shuffle_epi8(lut4, _mm512_and_si512(r_lo, mask4)));
                                d0_hi = dot_i4(d0_hi, qe, _mm512_shuffle_epi8(lut4, _mm512_and_si512(r_hi, mask4)));
                                d1_lo = dot_i4(
                                    d1_lo, qo,
                                    _mm512_shuffle_epi8(lut4, _mm512_and_si512(_mm512_srli_epi16(r_lo, 4), mask4)));
                                d1_hi = dot_i4(
                                    d1_hi, qo,
                                    _mm512_shuffle_epi8(lut4, _mm512_and_si512(_mm512_srli_epi16(r_hi, 4), mask4)));
                            }
                        }
                    } else {
                        for (size_t c = 0; c < chunks; ++c, qp += 32) {
                            for (size_t s = 0; s < 2; ++s, p += 128) {
                                int32_t q0_dw = 0, q1_dw = 0, q2_dw = 0, q3_dw = 0;
                                std::memcpy(&q0_dw, qp + s * 16 + 0, 4);
                                std::memcpy(&q1_dw, qp + s * 16 + 4, 4);
                                std::memcpy(&q2_dw, qp + s * 16 + 8, 4);
                                std::memcpy(&q3_dw, qp + s * 16 + 12, 4);
                                const __m512i qa0 = _mm512_set1_epi32(q0_dw), qa1 = _mm512_set1_epi32(q1_dw);
                                const __m512i qa2 = _mm512_set1_epi32(q2_dw), qa3 = _mm512_set1_epi32(q3_dw);
                                const __m512i r_lo = _mm512_loadu_si512(p + 0);
                                const __m512i r_hi = _mm512_loadu_si512(p + 64);
                                d0_lo = dot_i4(d0_lo, qa0, _mm512_shuffle_epi8(lut2, _mm512_and_si512(r_lo, mask2)));
                                d0_hi = dot_i4(d0_hi, qa0, _mm512_shuffle_epi8(lut2, _mm512_and_si512(r_hi, mask2)));
                                d1_lo = dot_i4(
                                    d1_lo, qa1,
                                    _mm512_shuffle_epi8(lut2, _mm512_and_si512(_mm512_srli_epi16(r_lo, 2), mask2)));
                                d1_hi = dot_i4(
                                    d1_hi, qa1,
                                    _mm512_shuffle_epi8(lut2, _mm512_and_si512(_mm512_srli_epi16(r_hi, 2), mask2)));
                                d0_lo = dot_i4(
                                    d0_lo, qa2,
                                    _mm512_shuffle_epi8(lut2, _mm512_and_si512(_mm512_srli_epi16(r_lo, 4), mask2)));
                                d0_hi = dot_i4(
                                    d0_hi, qa2,
                                    _mm512_shuffle_epi8(lut2, _mm512_and_si512(_mm512_srli_epi16(r_hi, 4), mask2)));
                                d1_lo = dot_i4(
                                    d1_lo, qa3,
                                    _mm512_shuffle_epi8(lut2, _mm512_and_si512(_mm512_srli_epi16(r_lo, 6), mask2)));
                                d1_hi = dot_i4(
                                    d1_hi, qa3,
                                    _mm512_shuffle_epi8(lut2, _mm512_and_si512(_mm512_srli_epi16(r_hi, 6), mask2)));
                            }
                        }
                    }
                    const __m512 vas = _mm512_set1_ps(act_scale[(m0 + m) * B + b]);
                    const __m512i corr_lo =
                        _mm512_sub_epi32(_mm512_add_epi32(d0_lo, d1_lo), _mm512_mullo_epi32(wsum_lo, v128));
                    const __m512i corr_hi =
                        _mm512_sub_epi32(_mm512_add_epi32(d0_hi, d1_hi), _mm512_mullo_epi32(wsum_hi, v128));
                    _mm512_store_ps(acc_buf[m] + 0,
                                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(corr_lo), _mm512_mul_ps(ws_lo, vas),
                                                    _mm512_load_ps(acc_buf[m] + 0)));
                    _mm512_store_ps(acc_buf[m] + 16,
                                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(corr_hi), _mm512_mul_ps(ws_hi, vas),
                                                    _mm512_load_ps(acc_buf[m] + 16)));
                }
            }
            for (size_t m = 0; m < m_count; ++m) {
                store_row32_x86(y + (m0 + m) * y_stride + col_off, _mm512_load_ps(acc_buf[m] + 0),
                                _mm512_load_ps(acc_buf[m] + 16), n_valid, output_scale);
            }
        }
    }
}
