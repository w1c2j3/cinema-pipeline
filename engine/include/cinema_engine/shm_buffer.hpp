#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cinema::engine {

/// RAII manager for POSIX shared memory tensor/frame handoff (/dev/shm).
class ShmPool {
 public:
  ShmPool() = default;
  ~ShmPool();

  ShmPool(const ShmPool&) = delete;
  ShmPool& operator=(const ShmPool&) = delete;

  /// Allocate a named shared memory segment, write `data`, and track it for cleanup on shutdown.
  std::string PublishRgbBuffer(const std::vector<uint8_t>& data);

  /// Clean up all published POSIX shared memory segments.
  void CleanupAll();

 private:
  std::vector<std::string> owned_segments_;
};

}  // namespace cinema::engine
