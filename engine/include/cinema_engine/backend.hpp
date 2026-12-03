#pragma once

#include <memory>
#include <string>

#include "cinema_engine.pb.h"

namespace cinema::engine {

/// Abstract GPU inference backend compiled for MOCK, CUDA (4x RTX PRO 6000),
/// or ROCM (4x AMD MI250 as 8x 64GB GCD full-precision BF16).
class InferenceBackend {
 public:
  virtual ~InferenceBackend() = default;

  virtual void GetClusterInfo(ClusterInfoResponse* out) = 0;

  virtual bool LoadModel(const LoadModelRequest& req, LoadModelResponse* out, std::string* err) = 0;

  virtual bool RenderShot(const RenderShotRequest& req, RenderShotResponse* out, std::string* err) = 0;
};

/// Create the compile-time selected backend (`topology` guides MOCK simulation:
/// "rocm_mi250_8gcd_bf16" or "cuda_pro6000_4x").
std::unique_ptr<InferenceBackend> CreateBackend(const std::string& topology);

}  // namespace cinema::engine
