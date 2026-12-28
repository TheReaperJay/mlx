// Copyright © 2024 Apple Inc.

#pragma METAL internals : enable

#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
namespace metal {
constexpr constant metal::thread_scope thread_scope_system =
    static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
}

#include <metal_atomic>
#include <metal_stdlib>

struct CoherentParams {
  ulong nbytes;
  ulong n_vec;
  uint head;
  uint pad;
};

// Byte-exact 128-bit vectorized system-coherence visibility flush:
// - Partitions [0, nbytes) into disjoint [0, head) + [head, head + 16*n_vec) + [tail_start, nbytes)
//   so sub-4B tails and odd slice offsets never read or clobber adjacent bytes.
// - Flushes the 16-byte-aligned interior via uint4 stores and issues an unconditional
//   system-scope fence across all threads matching upstream Apple fence.metal.
[[kernel]] void input_coherent(
    volatile coherent(system) device uchar* raw_in [[buffer(0)]],
    volatile coherent(system) device uint4* vec_in [[buffer(1)]],
    const constant CoherentParams& params [[buffer(2)]],
    uint index [[thread_position_in_grid]],
    uint grid_stride [[threads_per_grid]]) {
  for (ulong idx = ulong(index); idx < params.n_vec; idx += ulong(grid_stride)) {
    vec_in[idx] = vec_in[idx];
  }
  if (index == 0u) {
    for (uint i = 0u; i < params.head; ++i) {
      raw_in[i] = raw_in[i];
    }
    const ulong tail_start = ulong(params.head) + (params.n_vec << 4);
    for (ulong i = tail_start; i < params.nbytes; ++i) {
      raw_in[i] = raw_in[i];
    }
  }
  metal::atomic_thread_fence(
      metal::mem_flags::mem_device,
      metal::memory_order_seq_cst,
      metal::thread_scope_system);
}

// Single-thread kernel to publish timestamp after prior device writes are visible.
[[kernel]] void fence_update(
    volatile coherent(system) device uint* timestamp [[buffer(0)]],
    constant uint& value [[buffer(1)]]) {
  metal::atomic_thread_fence(
      metal::mem_flags::mem_device,
      metal::memory_order_seq_cst,
      metal::thread_scope_system);
  timestamp[0] = value;
  metal::atomic_thread_fence(
      metal::mem_flags::mem_device,
      metal::memory_order_seq_cst,
      metal::thread_scope_system);
}

// Single-thread kernel to spin-wait for timestamp value.
// MUST execute system-scope atomic_thread_fence BEFORE reading timestamp[0] on every
// poll iteration so AGX invalidates any cached stale timestamp line written later by CPU.
[[kernel]] void fence_wait(
    volatile coherent(system) device uint* timestamp [[buffer(0)]],
    constant uint& value [[buffer(1)]]) {
  while (1) {
    metal::atomic_thread_fence(
        metal::mem_flags::mem_device,
        metal::memory_order_seq_cst,
        metal::thread_scope_system);
    if (timestamp[0] >= value) {
      metal::atomic_thread_fence(
          metal::mem_flags::mem_device,
          metal::memory_order_seq_cst,
          metal::thread_scope_system);
      break;
    }
  }
}
