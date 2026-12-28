// Copyright © 2023-2026 Apple Inc.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <thread>

#include "mlx/allocator.h"
#include "mlx/backend/cpu/eval.h"
#include "mlx/backend/gpu/eval.h"
#include "mlx/compile_impl.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

namespace mlx::core {

namespace {

int max_active_tasks() {
  static const int limit =
      std::max(10, config::get("MLX_MAX_ACTIVE_TASKS", 256));
  return limit;
}

} // namespace

void synchronize(Stream s) {
  if (s.device == mlx::core::Device::cpu) {
    auto p = std::make_shared<std::promise<void>>();
    std::future<void> f = p->get_future();
    scheduler::enqueue(s, [p = std::move(p)]() { p->set_value(); });
    f.wait();
    scheduler::check_error(s);
  } else {
    gpu::synchronize(s);
  }
}

void synchronize(ThreadLocalStream s) {
  synchronize(stream_from_thread_local_stream(s));
}

void synchronize() {
  synchronize(default_stream(default_device()));
}

void clear_streams() {
  detail::compile_clear_cache(detail::compile_cache());
  cpu::clear_streams();
  gpu::clear_streams();
}

namespace scheduler {

struct StreamThread {
  std::mutex mtx;
  std::queue<std::function<void()>> q;
  std::condition_variable cond;
  std::atomic<uint32_t> pending{0};
  std::atomic<bool> stopping{false};
  bool parked{false};
  bool stop;
  std::thread thread;
  Error error;

  StreamThread() : stop(false), thread(&StreamThread::thread_fn, this) {}

  ~StreamThread() {
    stopping.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(mtx);
      stop = true;
    }
    cond.notify_one();
    thread.join();
  }

  void thread_fn() {
    static constexpr std::chrono::microseconds kSpinTimeout{5000};
    std::queue<std::function<void()>> local_q;
    while (true) {
      if (pending.load(std::memory_order_acquire) == 0 &&
          !stopping.load(std::memory_order_acquire)) {
        const auto spin_start = std::chrono::steady_clock::now();
        uint32_t iters = 0;
        while (pending.load(std::memory_order_acquire) == 0 &&
               !stopping.load(std::memory_order_acquire)) {
#if defined(__aarch64__) || defined(_M_ARM64)
          asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
          __builtin_ia32_pause();
#else
          std::this_thread::yield();
#endif
          if ((++iters & 0xFFu) == 0u &&
              std::chrono::steady_clock::now() - spin_start >= kSpinTimeout) {
            break;
          }
        }
      }
      {
        std::unique_lock<std::mutex> lk(mtx);
        if (q.empty() && !stop) {
          parked = true;
          cond.wait(lk, [this] { return !this->q.empty() || this->stop; });
          parked = false;
        }
        if (q.empty() && stop) {
          return;
        }
        local_q.swap(q);
        pending.fetch_sub(
            static_cast<uint32_t>(local_q.size()), std::memory_order_release);
      }

      while (!local_q.empty()) {
        auto task = std::move(local_q.front());
        local_q.pop();
        task();
      }
    }
  }

  void enqueue(std::function<void()> f) {
    if (is_main_thread()) {
      error.check();
    }
    bool notify = false;
    {
      std::lock_guard<std::mutex> lk(mtx);
      if (stop) {
        throw std::runtime_error(
            "Cannot enqueue work after stream is stopped.");
      }
      q.emplace(std::move(f));
      pending.fetch_add(1, std::memory_order_release);
      notify = parked;
    }
    if (notify) {
      cond.notify_one();
    }
  }
};

void Scheduler::wait_for_capacity(const std::set<Stream>& open_streams) {
  const int limit = max_active_tasks();
  int n = n_active_tasks_.load();
  if (n <= limit && !(n > 0 && allocator::over_memory_limit())) {
    return;
  }
  // Commit any open streams
  for (auto& s : open_streams) {
    if (s.device == Device::gpu) {
      gpu::finalize(s);
    }
  }
  // Wait for one task to finish, repeat while memory is above the limit
  do {
    int n_old = n = n_active_tasks_.load();
    while (n_old > 1 && n >= n_old) {
      n_active_tasks_.wait(n);
      n = n_active_tasks_.load();
    }
  } while (n > 0 && allocator::over_memory_limit());
}

Scheduler::Scheduler() {
  is_main_thread();
  gpu::init();
}

Scheduler::~Scheduler() = default;

void Scheduler::enqueue(Stream s, std::function<void()> task) {
  auto& st = get_thread(s);
  st.enqueue([&st, task = std::move(task)]() mutable {
    try {
      task();
    } catch (const std::exception& error) {
      // Set error to stream only when no error happended before, to preserve
      // the earliest error.
      if (!st.error.valid()) {
        st.error.set_message(std::make_shared<std::string>(error.what()));
      }
    }
  });
}

void Scheduler::wait_event(
    Stream s,
    Event event,
    std::function<void(Event&)> task) {
  assert(s.device == Device::cpu);
  auto& st = get_thread(s);
  st.enqueue([&st, event = std::move(event), task = std::move(task)]() mutable {
    task(event);
    // Poison current stream if the waited event has error.
    st.error.store_if_valid(event.load_error());
  });
}

void Scheduler::signal_event(
    Stream s,
    Event event,
    std::function<void(Event&)> task) {
  assert(s.device == Device::cpu);
  auto& st = get_thread(s);
  st.enqueue([&st, event = std::move(event), task = std::move(task)]() mutable {
    // Poison the signal event if current stream has error.
    if (st.error.valid()) {
      event.set_error(st.error);
    }
    task(event);
  });
}

void Scheduler::check_error(Stream s) {
  get_thread(s).error.check();
}

StreamThread& Scheduler::get_thread(Stream s) {
  {
    std::shared_lock lock(threads_mtx_);
    auto it = threads_.find(s.index);
    if (it != threads_.end()) {
      return *it->second.get();
    }
  }
  std::unique_lock lock(threads_mtx_);
  auto it = threads_.find(s.index);
  if (it == threads_.end()) {
    it = threads_.emplace(s.index, std::make_unique<StreamThread>()).first;
  }
  return *it->second.get();
}

// Leak the scheduler singleton on all platforms. During static destruction,
// worker threads may still be executing JIT-compiled code that has been
// unmapped, causing SIGSEGV (macOS/Linux) or join() deadlocks (Windows/MSVC
// CRT).
// The OS reclaims all resources at process exit anyway.
Scheduler& scheduler() {
  static Scheduler* scheduler = new Scheduler;
  return *scheduler;
}

} // namespace scheduler
} // namespace mlx::core
