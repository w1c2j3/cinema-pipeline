#include "cinema_engine/backend.hpp"
#include "cinema_engine/shm_buffer.hpp"

#ifdef CINEMA_BACKEND_ROCM
#include <hip/hip_runtime.h>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace cinema::engine {

namespace {

/// Compile-time ROCm/HIP backend targeting 4x AMD MI250 exposed as 8x 64GB GCD logical nodes
/// running strictly at full-precision BF16.
class RocmMi250Backend final : public InferenceBackend {
 public:
  RocmMi250Backend() {
    int count = 0;
    if (hipGetDeviceCount(&count) == hipSuccess) {
      for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        hipGetDeviceProperties(&prop, i);
        DeviceNode node;
        node.set_logical_id(i);
        node.set_physical_gpu_id(i / 2);
        node.set_gcd_index(i % 2);
        node.set_name(prop.name);
        node.set_total_vram_mb(prop.totalGlobalMem / (1024ULL * 1024ULL));
        node.set_free_vram_mb(prop.totalGlobalMem / (1024ULL * 1024ULL));
        node.set_default_precision(PRECISION_BF16);
        nodes_.push_back(node);
      }
    }
  }

  void GetClusterInfo(ClusterInfoResponse* out) override {
    out->set_backend(BACKEND_ROCM);
    out->set_engine_version("0.1.0-rocm-bf16");
    out->set_full_precision_bf16_locked(true);
    for (const auto& n : nodes_) {
      *out->add_devices() = n;
    }
  }

  bool LoadModel(const LoadModelRequest& req, LoadModelResponse* out, std::string* err) override {
    if (req.precision() != PRECISION_BF16 && req.precision() != PRECISION_UNSPECIFIED) {
      *err = "ROCm MI250 8xGCD backend requires full-precision BF16";
      return false;
    }
    if (req.logical_device_id() < 0 || static_cast<size_t>(req.logical_device_id()) >= nodes_.size()) {
      *err = "Invalid HIP GCD device id";
      return false;
    }
    hipSetDevice(req.logical_device_id());
    std::lock_guard<std::mutex> lk(mu_);
    const bool hit = (loaded_models_[req.logical_device_id()] == req.model_id());
    loaded_models_[req.logical_device_id()] = req.model_id();
    // TODO(mi250-server): Bind BF16 DiT weights + LoRA adapters into 64GB GCD HBM2e pool.
    size_t free_b = 0, total_b = 0;
    hipMemGetInfo(&free_b, &total_b);
    out->set_ok(true);
    out->set_cache_hit(hit);
    out->set_vram_used_mb((total_b - free_b) / (1024ULL * 1024ULL));
    out->set_message(hit ? "rocm_gcd_cache_hit" : "rocm_gcd_model_loaded");
    return true;
  }

  bool RenderShot(const RenderShotRequest& req, RenderShotResponse* out, std::string* err) override {
    if (req.precision() != PRECISION_BF16 && req.precision() != PRECISION_UNSPECIFIED) {
      *err = "ROCm MI250 8xGCD backend strictly enforces BF16 precision";
      return false;
    }
    if (req.logical_device_id() < 0 || static_cast<size_t>(req.logical_device_id()) >= nodes_.size()) {
      *err = "Invalid HIP GCD device id";
      return false;
    }
    hipSetDevice(req.logical_device_id());
    // TODO(mi250-server): Dispatch rocBLAS/MIOpen/ComposableKernel BF16 DiT + Tiled VAE into SHM.
    out->set_ok(true);
    out->set_shot_id(req.shot_id());
    out->set_logical_device_id(req.logical_device_id());
    out->set_effective_precision("bf16");
    out->set_message("rocm_bf16_dispatch_ready");
    return true;
  }

 private:
  std::vector<DeviceNode> nodes_;
  std::unordered_map<int, std::string> loaded_models_;
  std::mutex mu_;
};

}  // namespace

std::unique_ptr<InferenceBackend> CreateBackend(const std::string& /*topology*/) {
  return std::make_unique<RocmMi250Backend>();
}

}  // namespace cinema::engine
#endif
