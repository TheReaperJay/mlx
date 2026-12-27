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

struct FusedCoherentFenceParams {
  ulong nbytes;
  ulong n_vec;
  uint head;
  uint value;
  uint num_groups;
  uint ring_slot;
};

// Single-launch 128-bit vectorized system-coherence flush + last-threadgroup timestamp publish:
// eliminates the separate `MTL::BarrierScopeBuffers` drain and 1x1x1 `fence_update` dispatch on
// every cross-device RDMA hop while distributing coherent RMW across 256-thread M5 GPU threadgroups.
[[kernel]] void input_coherent_fence_update(
    volatile coherent(system) device uchar* raw_in [[buffer(0)]],
    volatile coherent(system) device uint4* vec_in [[buffer(1)]],
    volatile coherent(system) device uint* timestamp [[buffer(2)]],
    device metal::atomic_uint* done_ring [[buffer(3)]],
    const constant FusedCoherentFenceParams& params [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint index [[thread_position_in_grid]],
    uint grid_stride [[threads_per_grid]]) {
  bool touched = false;
  for (ulong idx = ulong(index); idx < params.n_vec; idx += ulong(grid_stride)) {
    vec_in[idx] = vec_in[idx];
    touched = true;
  }
  if (index == 0u) {
    for (uint i = 0u; i < params.head; ++i) {
      raw_in[i] = raw_in[i];
    }
    const ulong tail_start = ulong(params.head) + (params.n_vec << 4);
    for (ulong i = tail_start; i < params.nbytes; ++i) {
      raw_in[i] = raw_in[i];
    }
    touched = touched || (params.nbytes > (params.n_vec << 4));
  }
  if (touched) {
    metal::atomic_thread_fence(
        metal::mem_flags::mem_device,
        metal::memory_order_seq_cst,
        metal::thread_scope_system);
  }
  metal::threadgroup_barrier(metal::mem_flags::mem_device);
  if (tid == 0u) {
    if (params.num_groups <= 1u) {
      metal::atomic_thread_fence(
          metal::mem_flags::mem_device,
          metal::memory_order_seq_cst,
          metal::thread_scope_system);
      timestamp[0] = params.value;
      metal::atomic_thread_fence(
          metal::mem_flags::mem_device,
          metal::memory_order_seq_cst,
          metal::thread_scope_system);
    } else {
      const uint done = metal::atomic_fetch_add_explicit(
          &done_ring[params.ring_slot],
          1u,
          metal::memory_order_acq_rel,
          metal::thread_scope_device);
      if (done + 1u == params.num_groups) {
        metal::atomic_store_explicit(
            &done_ring[params.ring_slot],
            0u,
            metal::memory_order_relaxed,
            metal::thread_scope_device);
        metal::atomic_thread_fence(
            metal::mem_flags::mem_device,
            metal::memory_order_seq_cst,
            metal::thread_scope_system);
        timestamp[0] = params.value;
        metal::atomic_thread_fence(
            metal::mem_flags::mem_device,
            metal::memory_order_seq_cst,
            metal::thread_scope_system);
      }
    }
  }
}

// Byte-exact 128-bit vectorized system-coherence visibility flush:
// - Partitions [0, nbytes) into disjoint [0, head) + [head, head + 16*n_vec) + [tail_start, nbytes)
//   so sub-4B tails and odd slice offsets never read or clobber adjacent bytes.
// - Flushes the 16-byte-aligned interior via uint4 stores and issues the system-scope fence only
//   on threads that touched memory.
[[kernel]] void input_coherent(
    volatile coherent(system) device uchar* raw_in [[buffer(0)]],
    volatile coherent(system) device uint4* vec_in [[buffer(1)]],
    const constant CoherentParams& params [[buffer(2)]],
    uint index [[thread_position_in_grid]],
    uint grid_stride [[threads_per_grid]]) {
  bool touched = false;
  for (ulong idx = ulong(index); idx < params.n_vec; idx += ulong(grid_stride)) {
    vec_in[idx] = vec_in[idx];
    touched = true;
  }
  if (index == 0u) {
    for (uint i = 0u; i < params.head; ++i) {
      raw_in[i] = raw_in[i];
    }
    const ulong tail_start = ulong(params.head) + (params.n_vec << 4);
    for (ulong i = tail_start; i < params.nbytes; ++i) {
      raw_in[i] = raw_in[i];
    }
    touched = touched || (params.nbytes > (params.n_vec << 4));
  }
  if (touched) {
    metal::atomic_thread_fence(
        metal::mem_flags::mem_device,
        metal::memory_order_seq_cst,
        metal::thread_scope_system);
  }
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

// Single-thread kernel to spin-wait for timestamp value with bounded register backoff so waiting
// GPU encoders do not saturate the system coherence fabric while CPU/RDMA writes complete.
[[kernel]] void fence_wait(
    volatile coherent(system) device uint* timestamp [[buffer(0)]],
    constant uint& value [[buffer(1)]]) {
  uint spin = 0u;
  while (1) {
    if (timestamp[0] >= value) {
      metal::atomic_thread_fence(
          metal::mem_flags::mem_device,
          metal::memory_order_seq_cst,
          metal::thread_scope_system);
      break;
    }
    const uint delay = metal::min(32u, 4u + (spin >> 2));
    volatile uint pause_acc = 0u;
    for (uint d = 0u; d < delay; ++d) {
      pause_acc = pause_acc + 1u;
    }
    ++spin;
  }
}
