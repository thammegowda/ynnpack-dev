// u8 x s8 dot-product steps for x86 kernels, with VNNI and with plain AVX-512. Kernels that use them live in .inc files
// that a .cc file includes inside each namespace, with YNN_KERNEL_TARGET set to match.

#ifndef XNNPACK_YNNPACK_COMPOSITES_X86_DOT_H_
#define XNNPACK_YNNPACK_COMPOSITES_X86_DOT_H_

#include <immintrin.h>

#include "ynnpack/base/arch.h"
#include "ynnpack/composites/composites_internal.h"

namespace ynn::detail {
namespace {

inline bool has_x86_avx512() noexcept {
    return is_arch_supported(arch_flag::avx512 | arch_flag::fma3 | arch_flag::f16c);
}

inline bool has_x86_vnni() noexcept { return has_x86_avx512() && is_arch_supported(arch_flag::avx512vnni); }

namespace vnni {

YNN_X86_TARGET_VNNI inline __m512i dot_i8(__m512i sum, __m512i u8, __m512i s8) noexcept {
    return _mm512_dpbusd_epi32(sum, u8, s8);
}

YNN_X86_TARGET_VNNI inline __m512i dot_i4(__m512i sum, __m512i u8, __m512i s8) noexcept {
    return _mm512_dpbusd_epi32(sum, u8, s8);
}

} // namespace vnni

namespace avx512 {

/// One operand must fit in 4 bits, which keeps the s16 pair sums of vpmaddubsw from saturating.
YNN_X86_TARGET_AVX512_F16C inline __m512i dot_i4(__m512i sum, __m512i u8, __m512i s8) noexcept {
    return _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u8, s8), _mm512_set1_epi16(1)));
}

/// Full 8-bit operands would saturate, so the top bit of `u8` is multiplied separately.
YNN_X86_TARGET_AVX512_F16C inline __m512i dot_i8(__m512i sum, __m512i u8, __m512i s8) noexcept {
    const __m512i top = _mm512_set1_epi8(-128);
    return dot_i4(dot_i4(sum, _mm512_andnot_si512(top, u8), s8), _mm512_and_si512(top, u8), s8);
}

} // namespace avx512
} // namespace
} // namespace ynn::detail

#endif // XNNPACK_YNNPACK_COMPOSITES_X86_DOT_H_
