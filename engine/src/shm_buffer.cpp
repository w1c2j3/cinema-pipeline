#include "cinema_engine/shm_buffer.hpp"

#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace cinema::engine {

namespace {
std::atomic<uint64_t> g_shm_seq{1};
}

ShmPool::~ShmPool() { CleanupAll(); }

std::string ShmPool::PublishRgbBuffer(const std::vector<uint8_t>& data) {
  const uint64_t seq = g_shm_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string name = "/cinema_shm_" + std::to_string(getpid()) + "_" + std::to_string(seq);

  int fd = shm_open(name.c_str(), O_CREAT | O_RDWR | O_EXCL, 0600);
  if (fd < 0) {
    throw std::runtime_error("shm_open failed for " + name);
  }
  const size_t len = data.empty() ? 1 : data.size();
  if (ftruncate(fd, static_cast<off_t>(len)) != 0) {
    close(fd);
    shm_unlink(name.c_str());
    throw std::runtime_error("ftruncate failed for " + name);
  }
  void* ptr = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (ptr == MAP_FAILED) {
    shm_unlink(name.c_str());
    throw std::runtime_error("mmap failed for " + name);
  }
  if (!data.empty()) {
    std::memcpy(ptr, data.data(), data.size());
  }
  munmap(ptr, len);
  owned_segments_.push_back(name);
  return name;
}

void ShmPool::CleanupAll() {
  for (const auto& seg : owned_segments_) {
    shm_unlink(seg.c_str());
  }
  owned_segments_.clear();
}

}  // namespace cinema::engine
