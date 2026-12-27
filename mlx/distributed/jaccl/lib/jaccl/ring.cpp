// Copyright © 2026 Apple Inc.

#include "jaccl/ring.h"
#include "jaccl/reduction_ops.h"
#include "jaccl/types.h"

#include <algorithm>
#include <iostream>

namespace jaccl {

RingGroup::RingGroup(
    int rank,
    int size,
    const std::vector<std::string>& left_devices,
    const std::vector<std::string>& right_devices,
    SideChannel sc)
    : rank_(rank),
      size_(size),
      n_conns_(left_devices.size()),
      side_channel_(std::move(sc)),
      left_(create_connections(left_devices)),
      right_(create_connections(right_devices)),
      pool_(n_conns_ > 0 ? n_conns_ - 1 : 0) {
  if (left_.size() != right_.size()) {
    std::ostringstream msg;
    msg << "[jaccl] Ring mode requires equal left/right connection counts but got "
        << left_.size() << " left and " << right_.size() << " right.";
    throw std::runtime_error(msg.str());
  }
  if (left_.size() > RING_MAX_CONNS || right_.size() > RING_MAX_CONNS) {
    std::ostringstream msg;
    msg << "[jaccl] Up to " << RING_MAX_CONNS << " per direction supported but "
        << left_.size() << " were provided.";
    throw std::runtime_error(msg.str());
  }

  auto share = [failure = std::make_shared<FailureState>()](Connection& c) {
    c.share_failure(failure);
  };
  std::ranges::for_each(left_, share);
  std::ranges::for_each(right_, share);

  // Initialize all the connections and allocate buffers
  initialize();

  // Make sure every node has reached here before continuing.
  side_channel_.barrier();

  // Create the ring implementation object
  ring_ = RingImpl(
      rank_, size_, left_, right_, send_buffers_, recv_buffers_, &pool_);
}

void RingGroup::initialize() {
  // Create the queue pairs
  for (auto& conn : left_) {
    conn.allocate_protection_domain();
    conn.create_completion_queue(MAX_SEND_WR + MAX_RECV_WR);
    conn.create_queue_pair();
  }
  for (auto& conn : right_) {
    conn.allocate_protection_domain();
    conn.create_completion_queue(MAX_SEND_WR + MAX_RECV_WR);
    conn.create_queue_pair();
  }

  // Allocate the buffers
  allocate_buffers();

  // Initialize the conections
  for (auto& conn : left_) {
    conn.queue_pair_init();
  }
  for (auto& conn : right_) {
    conn.queue_pair_init();
  }

  // Gather the information to be exchanged, this also serves as a barrier
  // so that all peers have initialized their connections before attempting
  // to transition to RTS.
  std::vector<Destination> left_info;
  for (auto& conn : left_) {
    left_info.emplace_back(conn.info());
  }
  std::vector<Destination> right_info;
  for (auto& conn : right_) {
    right_info.emplace_back(conn.info());
  }
  auto all_left_infos = side_channel_.all_gather(left_info);
  auto all_right_infos = side_channel_.all_gather(right_info);

  // Transition queue pairs to RTR symmetrically so UC peers never run
  // mismatched path_mtu if one side rejects >1024B.
  int left_peer = (rank_ + size_ - 1) % size_;
  int right_peer = (rank_ + 1) % size_;
  int local_rtr_fallback = 0;
  int local_rtr_fatal = 0;
  for (int i = 0; i < left_.size(); i++) {
    auto peer_info = all_right_infos[left_peer][i];
    ibv_mtu target_mtu = left_[i].negotiated_target_mtu(peer_info);
    int status = left_[i].queue_pair_rtr_try(peer_info, target_mtu);
    if (status != 0) {
      if (target_mtu > IBV_MTU_1024) {
        local_rtr_fallback = 1;
      } else if (local_rtr_fatal == 0) {
        local_rtr_fatal = status;
      }
    }
  }
  for (int i = 0; i < right_.size(); i++) {
    auto peer_info = all_left_infos[right_peer][i];
    ibv_mtu target_mtu = right_[i].negotiated_target_mtu(peer_info);
    int status = right_[i].queue_pair_rtr_try(peer_info, target_mtu);
    if (status != 0) {
      if (target_mtu > IBV_MTU_1024) {
        local_rtr_fallback = 1;
      } else if (local_rtr_fatal == 0) {
        local_rtr_fatal = status;
      }
    }
  }
  auto all_fallback = side_channel_.all_gather(local_rtr_fallback);
  bool any_fallback = std::any_of(
      all_fallback.begin(), all_fallback.end(), [](int v) { return v != 0; });
  if (any_fallback) {
    std::cerr << IBV_TAG
              << " Symmetric path_mtu fallback to 1024B across ring peers"
              << std::endl;
    for (int i = 0; i < left_.size(); i++) {
      auto peer_info = all_right_infos[left_peer][i];
      left_[i].queue_pair_reset();
      left_[i].queue_pair_init();
      left_[i].queue_pair_rtr_exact(peer_info, IBV_MTU_1024);
    }
    for (int i = 0; i < right_.size(); i++) {
      auto peer_info = all_left_infos[right_peer][i];
      right_[i].queue_pair_reset();
      right_[i].queue_pair_init();
      right_[i].queue_pair_rtr_exact(peer_info, IBV_MTU_1024);
    }
  } else if (local_rtr_fatal != 0) {
    std::ostringstream msg;
    msg << "[jaccl] Changing queue pair to RTR failed with errno "
        << local_rtr_fatal;
    throw std::invalid_argument(msg.str());
  }

  // Transition queue pairs to RTS
  for (int i = 0; i < left_.size(); i++) {
    left_[i].queue_pair_rts();
  }
  for (int i = 0; i < right_.size(); i++) {
    right_[i].queue_pair_rts();
  }
}

void RingGroup::allocate_buffers() {
  // Deregister any buffers and free the memory
  send_buffers_.clear();
  recv_buffers_.clear();

  // Allocate the memory
  for (int k = 0; k < BUFFER_SIZES; k++) {
    for (int i = 0; i < NUM_BUFFERS; i++) {
      for (int j = 0; j < n_conns_ * 2; j++) {
        send_buffers_.emplace_back(FRAME_SIZE * (1 << k));
        recv_buffers_.emplace_back(FRAME_SIZE * (1 << k));
      }
    }
  }

  // Register the buffers with the corresponding connections
  for (int k = 0; k < BUFFER_SIZES; k++) {
    for (int i = 0; i < NUM_BUFFERS; i++) {
      for (int j = 0; j < n_conns_ * 2; j++) {
        int wire = j % n_conns_;
        int lr = j / n_conns_;
        if (lr) {
          send_buffers_[k * NUM_BUFFERS * n_conns_ * 2 + i * n_conns_ * 2 + j]
              .register_to_protection_domain(left_[wire].protection_domain);
          recv_buffers_[k * NUM_BUFFERS * n_conns_ * 2 + i * n_conns_ * 2 + j]
              .register_to_protection_domain(right_[wire].protection_domain);
        } else {
          send_buffers_[k * NUM_BUFFERS * n_conns_ * 2 + i * n_conns_ * 2 + j]
              .register_to_protection_domain(right_[wire].protection_domain);
          recv_buffers_[k * NUM_BUFFERS * n_conns_ * 2 + i * n_conns_ * 2 + j]
              .register_to_protection_domain(left_[wire].protection_domain);
        }
      }
    }
  }
}

void RingGroup::all_sum(
    const void* input,
    void* output,
    size_t n_bytes,
    int dtype) {
  dispatch_all_types(dtype, [&](auto type_tag) {
    using T = JACCL_GET_TYPE(type_tag);
    all_reduce<T>(input, output, n_bytes, SumOp<T>{});
  });
}

void RingGroup::all_max(
    const void* input,
    void* output,
    size_t n_bytes,
    int dtype) {
  dispatch_all_types(dtype, [&](auto type_tag) {
    using T = JACCL_GET_TYPE(type_tag);
    all_reduce<T>(input, output, n_bytes, MaxOp<T>{});
  });
}

void RingGroup::all_min(
    const void* input,
    void* output,
    size_t n_bytes,
    int dtype) {
  dispatch_all_types(dtype, [&](auto type_tag) {
    using T = JACCL_GET_TYPE(type_tag);
    all_reduce<T>(input, output, n_bytes, MinOp<T>{});
  });
}

void RingGroup::all_gather(const void* input, void* output, size_t n_bytes) {
  const int active_wires = select_active_wires(
      n_bytes / 2, n_conns_, static_cast<int64_t>(n_bytes) / 2);
  ring_.all_gather(
      static_cast<const char*>(input),
      static_cast<char*>(output),
      n_bytes,
      active_wires);
}

void RingGroup::sum_scatter(
    const void* input,
    void* output,
    size_t n_bytes,
    int dtype) {
  dispatch_all_types(dtype, [&](auto type_tag) {
    using T = JACCL_GET_TYPE(type_tag);
    reduce_scatter<T>(input, output, n_bytes, SumOp<T>{});
  });
}

void RingGroup::send(const void* input, size_t n_bytes, int dst) {
  int right = (rank_ + 1) % size_;
  int left = (rank_ + size_ - 1) % size_;
  if (dst != right && dst != left) {
    std::ostringstream msg;
    msg << "[jaccl] In ring mode send is only supported to direct neighbors "
        << "but tried to send to " << dst << " from " << rank_ << std::endl;
    throw std::runtime_error(msg.str());
  }
  const int active_wires =
      select_active_wires(n_bytes, n_conns_, static_cast<int64_t>(n_bytes));
  ring_.send(static_cast<const char*>(input), n_bytes, dst, active_wires);
}

void RingGroup::recv(void* output, size_t n_bytes, int src) {
  int right = (rank_ + 1) % size_;
  int left = (rank_ + size_ - 1) % size_;
  if (src != right && src != left) {
    std::ostringstream msg;
    msg << "[jaccl] In ring mode recv is only supported to direct neighbors "
        << "but tried to recv from " << src << " to " << rank_ << std::endl;
    throw std::runtime_error(msg.str());
  }
  const int active_wires =
      select_active_wires(n_bytes, n_conns_, static_cast<int64_t>(n_bytes));
  ring_.recv(static_cast<char*>(output), n_bytes, src, active_wires);
}

void RingGroup::barrier() {
  uint8_t b = 0;
  all_sum(&b, &b, sizeof(b), Dtype::UInt8);
}

template <typename T, typename ReduceOp>
void RingGroup::all_reduce(
    const void* input,
    void* output,
    size_t n_bytes,
    ReduceOp reduce_op) {
  auto in_ptr = static_cast<const T*>(input);
  auto out_ptr = static_cast<T*>(output);
  int64_t count = n_bytes / sizeof(T);
  const size_t per_wire = std::max<size_t>(1, min_bytes_per_wire());
  const size_t min_total = multi_wire_min_total_bytes_override();
  const size_t chunk_bytes = n_bytes / std::max<size_t>(1, static_cast<size_t>(size_));

  if ((min_total > 0 && n_bytes < min_total) || chunk_bytes < 2 * per_wire ||
      count < static_cast<int64_t>(size_) * 2) {
    ring_.all_reduce<1, T, ReduceOp>(in_ptr, out_ptr, count, 1, reduce_op);
    return;
  }

  const int active_wires = select_active_wires(
      chunk_bytes / 2,
      n_conns_,
      count / (static_cast<int64_t>(size_) * 2));
  ring_.all_reduce<2, T, ReduceOp>(
      in_ptr, out_ptr, count, active_wires, reduce_op);
}

template <typename T, typename ReduceOp>
void RingGroup::reduce_scatter(
    const void* input,
    void* output,
    size_t n_bytes,
    ReduceOp reduce_op) {
  // n_bytes is the size of the output (one chunk). The input holds size_ such
  // chunks laid out contiguously so the full element count is size_ * count.
  auto in_ptr = static_cast<const T*>(input);
  auto out_ptr = static_cast<T*>(output);
  int64_t count = n_bytes / sizeof(T);
  if (size_ == 1) {
    std::copy_n(in_ptr, count, out_ptr);
    return;
  }

  int64_t total = static_cast<int64_t>(size_) * count;
  const size_t min_total = multi_wire_min_total_bytes_override();
  const int active_wires = (min_total > 0 && n_bytes < min_total)
      ? 1
      : select_active_wires(n_bytes / 2, n_conns_, count / 2);

  ring_.reduce_scatter<T, ReduceOp>(
      in_ptr, out_ptr, total, active_wires, reduce_op);
}

} // namespace jaccl
