// Copyright © 2025 Apple Inc.

#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "jaccl/types.h"

namespace jaccl {

// Each reduction op has an in place form out[i] OP= in[i] and an out of place
// form out[i] = a[i] OP b[i]. The out of place pointers are __restrict, so
// callers must only use it when a, b and output are distinct buffers.

// NaN-propagating max/min so distributed reductions match mx.max / mx.min.
// Only real floating-point types can be NaN; complex and integer types use a
// plain comparison.
template <typename T>
constexpr bool is_real_float_v = std::is_same_v<T, float> ||
    std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>
#if defined(__aarch64__)
    || std::is_same_v<T, __bf16>
#endif
    ;

template <typename T>
inline T nan_max(T a, T b) {
  if constexpr (is_real_float_v<T>) {
    if (std::isnan(static_cast<float>(a)) ||
        std::isnan(static_cast<float>(b))) {
      return static_cast<T>(std::numeric_limits<float>::quiet_NaN());
    }
  }
  return (a > b) ? a : b;
}

template <typename T>
inline T nan_min(T a, T b) {
  if constexpr (is_real_float_v<T>) {
    if (std::isnan(static_cast<float>(a)) ||
        std::isnan(static_cast<float>(b))) {
      return static_cast<T>(std::numeric_limits<float>::quiet_NaN());
    }
  }
  return (a < b) ? a : b;
}

template <typename T>
struct SumOp {
  void operator()(const T* input, T* output, size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = output[i] + input[i];
    }
  }
  void operator()(
      const T* __restrict a,
      const T* __restrict b,
      T* __restrict output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = a[i] + b[i];
    }
  }
};

template <typename T>
struct MaxOp {
  void operator()(const T* input, T* output, size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = nan_max(output[i], input[i]);
    }
  }
  void operator()(
      const T* __restrict a,
      const T* __restrict b,
      T* __restrict output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = nan_max(a[i], b[i]);
    }
  }
};

template <typename T>
struct MinOp {
  void operator()(const T* input, T* output, size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = nan_min(output[i], input[i]);
    }
  }
  void operator()(
      const T* __restrict a,
      const T* __restrict b,
      T* __restrict output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = nan_min(a[i], b[i]);
    }
  }
};

//
// The last piece of the puzzle to use the native bf16 while compiling a single
// binary for all Macs is to compile these functions with
// target("arch=armv8.6-a").
//
// Now we can simply check in runtime and call them only when they are
// supported.
//

// Branchless 0-ULP IEEE-754 round-to-nearest-even + 0x7FC0 NaN-canonicalizing
// FP32 -> BF16 bit conversion matching jaccl::bfloat16_t(float) across all 2^32
// IEEE-754 binary32 bit patterns without std::isnan branches.
inline uint16_t bf16_from_f32_bits_rne_nan(uint32_t u) {
  const bool is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
  const uint32_t lsb = (u >> 16) & 1u;
  const uint16_t rne = static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
  return is_nan ? static_cast<uint16_t>(__JACCL_BFLOAT_NAN__) : rne;
}

inline uint16_t bf16_add_bits_rne_nan(uint16_t a_bits, uint16_t b_bits) {
  const float fa = std::bit_cast<float>(static_cast<uint32_t>(a_bits) << 16);
  const float fb = std::bit_cast<float>(static_cast<uint32_t>(b_bits) << 16);
  return bf16_from_f32_bits_rne_nan(std::bit_cast<uint32_t>(fa + fb));
}

#if defined(__aarch64__)

inline uint16x8_t neon_pack_bf16x8_rne_nan(
    float32x4_t s_lo,
    float32x4_t s_hi) {
  const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
  const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);
  const uint32x4_t one = vdupq_n_u32(1u);
  const uint32x4_t bias = vdupq_n_u32(0x7FFFu);
  const uint16x8_t qnan = vdupq_n_u16(__JACCL_BFLOAT_NAN__);

  const uint32x4_t u0 = vreinterpretq_u32_f32(s_lo);
  const uint32x4_t u1 = vreinterpretq_u32_f32(s_hi);

  const uint32x4_t nan0 = vcgtq_u32(vandq_u32(u0, abs_mask), inf_bits);
  const uint32x4_t nan1 = vcgtq_u32(vandq_u32(u1, abs_mask), inf_bits);

  const uint32x4_t r0 =
      vaddq_u32(u0, vaddq_u32(bias, vandq_u32(vshrq_n_u32(u0, 16), one)));
  const uint32x4_t r1 =
      vaddq_u32(u1, vaddq_u32(bias, vandq_u32(vshrq_n_u32(u1, 16), one)));

  const uint16x8_t packed =
      vcombine_u16(vshrn_n_u32(r0, 16), vshrn_n_u32(r1, 16));
  const uint16x8_t nan_mask =
      vcombine_u16(vmovn_u32(nan0), vmovn_u32(nan1));
  return vbslq_u16(nan_mask, qnan, packed);
}

inline void neon_bf16_sum(const void* input, void* output, size_t N) {
  const auto* in = static_cast<const uint16_t*>(input);
  auto* out = static_cast<uint16_t*>(output);
  size_t i = 0;
  for (; i + 16 <= N; i += 16) {
    const uint16x8_t a0 = vld1q_u16(out + i);
    const uint16x8_t a1 = vld1q_u16(out + i + 8);
    const uint16x8_t b0 = vld1q_u16(in + i);
    const uint16x8_t b1 = vld1q_u16(in + i + 8);

    const float32x4_t s0 = vaddq_f32(
        vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a0), 16)),
        vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b0), 16)));
    const float32x4_t s1 = vaddq_f32(
        vreinterpretq_f32_u32(vshll_high_n_u16(a0, 16)),
        vreinterpretq_f32_u32(vshll_high_n_u16(b0, 16)));
    const float32x4_t s2 = vaddq_f32(
        vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a1), 16)),
        vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b1), 16)));
    const float32x4_t s3 = vaddq_f32(
        vreinterpretq_f32_u32(vshll_high_n_u16(a1, 16)),
        vreinterpretq_f32_u32(vshll_high_n_u16(b1, 16)));

    vst1q_u16(out + i, neon_pack_bf16x8_rne_nan(s0, s1));
    vst1q_u16(out + i + 8, neon_pack_bf16x8_rne_nan(s2, s3));
  }
  for (; i < N; ++i) {
    out[i] = bf16_add_bits_rne_nan(out[i], in[i]);
  }
}

inline void neon_bf16_sum(
    const void* a,
    const void* b,
    void* output,
    size_t N) {
  const auto* __restrict pa = static_cast<const uint16_t*>(a);
  const auto* __restrict pb = static_cast<const uint16_t*>(b);
  auto* __restrict out = static_cast<uint16_t*>(output);
  size_t i = 0;
  for (; i + 16 <= N; i += 16) {
    const uint16x8_t a0 = vld1q_u16(pa + i);
    const uint16x8_t a1 = vld1q_u16(pa + i + 8);
    const uint16x8_t b0 = vld1q_u16(pb + i);
    const uint16x8_t b1 = vld1q_u16(pb + i + 8);

    const float32x4_t s0 = vaddq_f32(
        vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a0), 16)),
        vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b0), 16)));
    const float32x4_t s1 = vaddq_f32(
        vreinterpretq_f32_u32(vshll_high_n_u16(a0, 16)),
        vreinterpretq_f32_u32(vshll_high_n_u16(b0, 16)));
    const float32x4_t s2 = vaddq_f32(
        vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a1), 16)),
        vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b1), 16)));
    const float32x4_t s3 = vaddq_f32(
        vreinterpretq_f32_u32(vshll_high_n_u16(a1, 16)),
        vreinterpretq_f32_u32(vshll_high_n_u16(b1, 16)));

    vst1q_u16(out + i, neon_pack_bf16x8_rne_nan(s0, s1));
    vst1q_u16(out + i + 8, neon_pack_bf16x8_rne_nan(s2, s3));
  }
  for (; i < N; ++i) {
    out[i] = bf16_add_bits_rne_nan(pa[i], pb[i]);
  }
}

__attribute__((target("arch=armv8.6-a+bf16"))) inline void
native_bf16_sum_vec16_step(
    const uint16_t* pa,
    const uint16_t* pb,
    uint16_t* pout) {
  const uint16x8_t a0 = vld1q_u16(pa);
  const uint16x8_t a1 = vld1q_u16(pa + 8);
  const uint16x8_t b0 = vld1q_u16(pb);
  const uint16x8_t b1 = vld1q_u16(pb + 8);

  const float32x4_t s0 = vaddq_f32(
      vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a0), 16)),
      vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b0), 16)));
  const float32x4_t s1 = vaddq_f32(
      vreinterpretq_f32_u32(vshll_high_n_u16(a0, 16)),
      vreinterpretq_f32_u32(vshll_high_n_u16(b0, 16)));
  const float32x4_t s2 = vaddq_f32(
      vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a1), 16)),
      vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b1), 16)));
  const float32x4_t s3 = vaddq_f32(
      vreinterpretq_f32_u32(vshll_high_n_u16(a1, 16)),
      vreinterpretq_f32_u32(vshll_high_n_u16(b1, 16)));

  const bfloat16x8_t r0 = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(s0), s1);
  const bfloat16x8_t r1 = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(s2), s3);
  vst1q_u16(pout, vreinterpretq_u16_bf16(r0));
  vst1q_u16(pout + 8, vreinterpretq_u16_bf16(r1));
}

__attribute__((target("arch=armv8.6-a+bf16"))) inline void
native_bf16_sum(const void* input, void* output, size_t N) {
  const auto* in = static_cast<const uint16_t*>(input);
  auto* out = static_cast<uint16_t*>(output);
  size_t i = 0;
  // Unroll across a full 128B Apple Silicon L2/SLC cache line (64 BF16 elements)
  // per iteration so all four 16-element NEON/bfcvtn blocks pipeline back-to-back.
  for (; i + 64 <= N; i += 64) {
    native_bf16_sum_vec16_step(out + i, in + i, out + i);
    native_bf16_sum_vec16_step(out + i + 16, in + i + 16, out + i + 16);
    native_bf16_sum_vec16_step(out + i + 32, in + i + 32, out + i + 32);
    native_bf16_sum_vec16_step(out + i + 48, in + i + 48, out + i + 48);
  }
  if (i + 32 <= N) {
    native_bf16_sum_vec16_step(out + i, in + i, out + i);
    native_bf16_sum_vec16_step(out + i + 16, in + i + 16, out + i + 16);
    i += 32;
  }
  if (i + 16 <= N) {
    native_bf16_sum_vec16_step(out + i, in + i, out + i);
    i += 16;
  }
  const auto* bin = reinterpret_cast<const __bf16*>(input);
  auto* bout = reinterpret_cast<__bf16*>(output);
  for (; i < N; ++i) {
    bout[i] = bout[i] + bin[i];
  }
}

__attribute__((target("arch=armv8.6-a"))) inline void
native_bf16_max(const void* input, void* output, size_t N) {
  auto in = reinterpret_cast<const __bf16*>(input);
  auto out = reinterpret_cast<__bf16*>(output);
  for (size_t i = 0; i < N; i++) {
    out[i] = nan_max(out[i], in[i]);
  }
}

__attribute__((target("arch=armv8.6-a"))) inline void
native_bf16_min(const void* input, void* output, size_t N) {
  auto in = reinterpret_cast<const __bf16*>(input);
  auto out = reinterpret_cast<__bf16*>(output);
  for (size_t i = 0; i < N; i++) {
    out[i] = nan_min(out[i], in[i]);
  }
}

__attribute__((target("arch=armv8.6-a+bf16"))) inline void
native_bf16_sum(const void* a, const void* b, void* output, size_t N) {
  const auto* __restrict pa = static_cast<const uint16_t*>(a);
  const auto* __restrict pb = static_cast<const uint16_t*>(b);
  auto* __restrict out = static_cast<uint16_t*>(output);
  size_t i = 0;
  for (; i + 64 <= N; i += 64) {
    native_bf16_sum_vec16_step(pa + i, pb + i, out + i);
    native_bf16_sum_vec16_step(pa + i + 16, pb + i + 16, out + i + 16);
    native_bf16_sum_vec16_step(pa + i + 32, pb + i + 32, out + i + 32);
    native_bf16_sum_vec16_step(pa + i + 48, pb + i + 48, out + i + 48);
  }
  if (i + 32 <= N) {
    native_bf16_sum_vec16_step(pa + i, pb + i, out + i);
    native_bf16_sum_vec16_step(pa + i + 16, pb + i + 16, out + i + 16);
    i += 32;
  }
  if (i + 16 <= N) {
    native_bf16_sum_vec16_step(pa + i, pb + i, out + i);
    i += 16;
  }
  auto* __restrict ba = reinterpret_cast<const __bf16*>(a);
  auto* __restrict bb = reinterpret_cast<const __bf16*>(b);
  auto* __restrict bout = reinterpret_cast<__bf16*>(output);
  for (; i < N; ++i) {
    bout[i] = ba[i] + bb[i];
  }
}

__attribute__((target("arch=armv8.6-a"))) inline void
native_bf16_max(const void* a, const void* b, void* output, size_t N) {
  auto pa = reinterpret_cast<const __bf16* __restrict>(a);
  auto pb = reinterpret_cast<const __bf16* __restrict>(b);
  auto out = reinterpret_cast<__bf16* __restrict>(output);
  for (size_t i = 0; i < N; i++) {
    out[i] = nan_max(pa[i], pb[i]);
  }
}

__attribute__((target("arch=armv8.6-a"))) inline void
native_bf16_min(const void* a, const void* b, void* output, size_t N) {
  auto pa = reinterpret_cast<const __bf16* __restrict>(a);
  auto pb = reinterpret_cast<const __bf16* __restrict>(b);
  auto out = reinterpret_cast<__bf16* __restrict>(output);
  for (size_t i = 0; i < N; i++) {
    out[i] = nan_min(pa[i], pb[i]);
  }
}

template <>
struct SumOp<bfloat16_t> {
  void operator()(const bfloat16_t* input, bfloat16_t* output, size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_sum(input, output, N);
    } else {
      neon_bf16_sum(input, output, N);
    }
  }
  void operator()(
      const bfloat16_t* __restrict a,
      const bfloat16_t* __restrict b,
      bfloat16_t* __restrict output,
      size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_sum(a, b, output, N);
    } else {
      neon_bf16_sum(a, b, output, N);
    }
  }
};

template <>
struct MaxOp<bfloat16_t> {
  void operator()(const bfloat16_t* input, bfloat16_t* output, size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_max(input, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        output[i] = nan_max(output[i], input[i]);
      }
    }
  }
  void operator()(
      const bfloat16_t* __restrict a,
      const bfloat16_t* __restrict b,
      bfloat16_t* __restrict output,
      size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_max(a, b, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        output[i] = nan_max(a[i], b[i]);
      }
    }
  }
};

template <>
struct MinOp<bfloat16_t> {
  void operator()(const bfloat16_t* input, bfloat16_t* output, size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_min(input, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        output[i] = nan_min(output[i], input[i]);
      }
    }
  }
  void operator()(
      const bfloat16_t* __restrict a,
      const bfloat16_t* __restrict b,
      bfloat16_t* __restrict output,
      size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_min(a, b, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        output[i] = nan_min(a[i], b[i]);
      }
    }
  }
};

#else // !defined(__aarch64__)

template <>
struct SumOp<bfloat16_t> {
  void operator()(const bfloat16_t* input, bfloat16_t* output, size_t N) const {
    const auto* in = reinterpret_cast<const uint16_t*>(input);
    auto* out = reinterpret_cast<uint16_t*>(output);
    for (size_t i = 0; i < N; ++i) {
      out[i] = bf16_add_bits_rne_nan(out[i], in[i]);
    }
  }
  void operator()(
      const bfloat16_t* __restrict a,
      const bfloat16_t* __restrict b,
      bfloat16_t* __restrict output,
      size_t N) const {
    const auto* __restrict pa = reinterpret_cast<const uint16_t*>(a);
    const auto* __restrict pb = reinterpret_cast<const uint16_t*>(b);
    auto* __restrict out = reinterpret_cast<uint16_t*>(output);
    for (size_t i = 0; i < N; ++i) {
      out[i] = bf16_add_bits_rne_nan(pa[i], pb[i]);
    }
  }
};

#endif // defined(__aarch64__)

} // namespace jaccl
