// Copyright © 2024 Apple Inc.
#include "mlx/fence.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>

#include "mlx/backend/metal/device.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

namespace mlx::core {

namespace {

constexpr uint32_t kDoneRingSlots = 64u;
constexpr int64_t kDoneRingByteOffset = 16; // 16-byte aligned Metal buffer offset
constexpr size_t kFenceAllocBytes =
    static_cast<size_t>(kDoneRingByteOffset) +
    static_cast<size_t>(kDoneRingSlots) * sizeof(uint32_t);

struct FusedCoherentFenceParams {
  uint64_t nbytes;
  uint64_t n_vec;
  uint32_t head;
  uint32_t value;
  uint32_t num_groups;
  uint32_t ring_slot;
};

} // namespace

struct FenceImpl {
  FenceImpl(Stream stream) {
    auto d = metal::device(stream.device).mtl_device();
    if (!d->supportsFamily(MTL::GPUFamilyMetal3)) {
      use_fast = false;
    } else if (__builtin_available(macOS 15, iOS 18, *)) {
      use_fast = config::get("MLX_METAL_FAST_SYNCH", 0);
    }

    if (!use_fast) {
      event = std::make_unique<Event>(stream);
    } else {
      fence.emplace(allocator::malloc(kFenceAllocBytes));
      auto* words = static_cast<uint32_t*>(buffer()->contents());
      std::fill_n(words, kFenceAllocBytes / sizeof(uint32_t), 0u);
      cpu_value()->store(0u, std::memory_order_relaxed);
    }
  }

  bool use_fast{false};
  uint32_t count{0};
  std::optional<allocator::Data> fence;
  std::unique_ptr<Event> event;

  MTL::Buffer* buffer() {
    return static_cast<MTL::Buffer*>(fence->buffer().ptr());
  }

  std::atomic_uint* cpu_value() {
    return static_cast<std::atomic_uint*>(buffer()->contents());
  }
};

Fence::Fence(Stream stream) {
  fence_ = std::make_shared<FenceImpl>(stream);
}

void Fence::wait(Stream stream, const array& x, uint32_t value) {
  auto& f = *static_cast<FenceImpl*>(fence_.get());

  if (!f.use_fast) {
    auto& event = *f.event;
    event.set_value(value);
    event.wait(stream);
    return;
  }

  if (stream.device == Device::cpu) {
    scheduler::enqueue(stream, [fence_ = fence_, value]() mutable {
      auto& f = *static_cast<FenceImpl*>(fence_.get());
      auto* slot = f.cpu_value();
      while (slot->load(std::memory_order_acquire) < value) {
#if defined(__aarch64__) || defined(_M_ARM64)
        asm volatile("yield" ::: "memory");
#endif
      }
    });
    return;
  }

  auto& d = metal::device(stream.device);
  auto& compute_encoder = metal::get_command_encoder(stream);
  auto kernel = d.get_kernel("fence_wait");

  // Isolate the GPU spin-wait in its own ComputeCommandEncoder closed with
  // end_encoding(/*wait_in_flight=*/true) (Apple PR #4689): all ComputeCommandEncoders
  // use MTL::DispatchTypeConcurrent, so fence_wait must never share an encoder
  // with earlier or later dispatches, and wait_in_flight=true orders this
  // spin-wait after every previously closed encoder in the CommandBuffer.
  compute_encoder.end_encoding();

  // Register outputs to ensure that no kernels which depend on the
  // output start before this one is done.
  compute_encoder.register_output_array(x);

  MTL::Size kernel_dims = MTL::Size(1, 1, 1);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_buffer(f.buffer(), 0);
  compute_encoder.set_bytes(value, 1);
  compute_encoder.dispatch_threads(kernel_dims, kernel_dims);
  compute_encoder.end_encoding(true);

  compute_encoder.get_command_buffer()->addCompletedHandler(
      [fence_ = fence_](MTL::CommandBuffer*) {});
}

uint32_t Fence::update(Stream stream, const array& x, bool cross_device) {
  auto& f = *static_cast<FenceImpl*>(fence_.get());
  f.count++;

  if (!f.use_fast) {
    f.event->set_value(f.count);
    f.event->signal(stream);
    return f.count;
  }

  if (stream.device == Device::cpu) {
    scheduler::enqueue(stream, [fence_ = fence_, count = f.count]() mutable {
      auto& f = *static_cast<FenceImpl*>(fence_.get());
      f.cpu_value()->store(count, std::memory_order_release);
    });
    return f.count;
  }

  auto& d = metal::device(stream.device);
  auto& compute_encoder = metal::get_command_encoder(stream);

  // Drain any earlier dispatches in the currently open concurrent encoder
  // (no-op when no encoder is open; clears needs_barrier_ and prev_outputs_ so
  // set_input_array below does not emit a duplicate buffer barrier).
  compute_encoder.barrier();

  const uint64_t nbytes =
      static_cast<uint64_t>(x.data_size()) * static_cast<uint64_t>(x.itemsize());
  if (cross_device && nbytes > 0) {
    // Single-launch fused 128-bit input coherence flush + atomic last-TG
    // timestamp publish across 256-thread M5 GPU threadgroups.
    auto kernel = d.get_kernel("input_coherent_fence_update");
    const uint64_t byte_off = static_cast<uint64_t>(x.offset());
    const uint32_t align_pad =
        static_cast<uint32_t>((16ull - (byte_off & 15ull)) & 15ull);
    const uint32_t head =
        static_cast<uint32_t>(std::min<uint64_t>(nbytes, align_pad));
    const uint64_t n_vec = (nbytes - head) >> 4;
    const int64_t vec_offset = (n_vec > 0)
        ? static_cast<int64_t>(head)
        : -static_cast<int64_t>(byte_off & 15ull);

    constexpr uint64_t kGroupSize = 256ull;
    constexpr uint64_t kVecsPerThreadTarget = 4ull;
    constexpr uint64_t kVecsPerGroup = kGroupSize * kVecsPerThreadTarget;
    constexpr uint64_t kMaxGroups = 65535ull;
    const uint64_t groups = std::min<uint64_t>(
        kMaxGroups,
        std::max<uint64_t>(1ull, (n_vec + kVecsPerGroup - 1ull) / kVecsPerGroup));
    const uint32_t ring_slot = f.count & (kDoneRingSlots - 1u);
    const FusedCoherentFenceParams params{
        nbytes,
        n_vec,
        head,
        f.count,
        static_cast<uint32_t>(groups),
        ring_slot};

    MTL::Size group_dims = MTL::Size(kGroupSize, 1, 1);
    MTL::Size grid_dims = MTL::Size(groups, 1, 1);
    compute_encoder.set_compute_pipeline_state(kernel);
    compute_encoder.set_input_array(x, 0);
    compute_encoder.set_input_array(x, 1, vec_offset);
    compute_encoder.set_buffer(f.buffer(), 2, 0);
    compute_encoder.set_buffer(f.buffer(), 3, kDoneRingByteOffset);
    compute_encoder.set_bytes(params, 4);
    compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
  } else {
    auto kernel = d.get_kernel("fence_update");
    MTL::Size kernel_dims = MTL::Size(1, 1, 1);
    compute_encoder.set_compute_pipeline_state(kernel);
    compute_encoder.set_buffer(f.buffer(), 0);
    compute_encoder.set_bytes(f.count, 1);
    compute_encoder.dispatch_threads(kernel_dims, kernel_dims);
  }

  compute_encoder.get_command_buffer()->addCompletedHandler(
      [fence_ = fence_](MTL::CommandBuffer*) {});

  // Unconditionally commit cross-device producer work immediately so a waiting
  // CPU / RDMA stream can never spin on an uncommitted MTL::CommandBuffer and
  // cyclic GPU -> CPU -> GPU hops can never share one CommandBuffer.
  if (cross_device) {
    compute_encoder.end_encoding();
    auto active = std::make_shared<scheduler::ActiveTask>(stream);
    compute_encoder.commit([active]() { active->done(); });
  }
  return f.count;
}

} // namespace mlx::core
