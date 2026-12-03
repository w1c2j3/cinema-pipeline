#include "cinema_engine/backend.hpp"
#include "cinema_engine/shm_buffer.hpp"

#ifdef CINEMA_BACKEND_CUDA
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace cinema::engine {

cudaError_t launch_lut_and_pack_kernel(const uint8_t* d_src,
                                       uint8_t* d_dst,
                                       uint32_t width,
                                       uint32_t height,
                                       float contrast_boost,
                                       cudaStream_t stream);

cudaError_t launch_synth_anime_frame_kernel(uint8_t* d_dst,
                                            uint32_t width,
                                            uint32_t height,
                                            uint64_t seed_hash,
                                            cudaStream_t stream);

namespace {

struct CudaDeviceSlot {
  DeviceNode info;
  std::string loaded_key;
  cudaStream_t stream = nullptr;
  std::mutex mu;
};

std::string MakeModelKey(const std::string& model_id,
                         const google::protobuf::RepeatedPtrField<std::string>& loras) {
  std::string key = model_id;
  for (const auto& l : loras) {
    key += "+" + l;
  }
  return key;
}

uint64_t HashPromptSeed(const std::string& s, uint64_t seed) {
  uint64_t h = 14695981039346656037ULL ^ seed;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

bool LoadPpmRgb(const fs::path& path, uint32_t* out_w, uint32_t* out_h, std::vector<uint8_t>* out_rgb) {
  if (!fs::exists(path)) return false;
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  std::string magic;
  uint32_t w = 0, h = 0, maxval = 0;
  ifs >> magic >> w >> h >> maxval;
  if (magic != "P6" || w == 0 || h == 0 || maxval != 255) return false;
  ifs.get();  // consume single whitespace byte after maxval
  const size_t expected = static_cast<size_t>(w) * h * 3;
  out_rgb->resize(expected);
  ifs.read(reinterpret_cast<char*>(out_rgb->data()), static_cast<std::streamsize>(expected));
  if (static_cast<size_t>(ifs.gcount()) != expected) return false;
  *out_w = w;
  *out_h = h;
  return true;
}

/// Compile-time CUDA backend targeting 4x NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7 ECC).
class CudaPro6000Backend final : public InferenceBackend {
 public:
  CudaPro6000Backend() {
    int count = 0;
    if (cudaGetDeviceCount(&count) == cudaSuccess) {
      for (int i = 0; i < count; ++i) {
        cudaSetDevice(i);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, i);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);

        auto slot = std::make_unique<CudaDeviceSlot>();
        slot->info.set_logical_id(i);
        slot->info.set_physical_gpu_id(i);
        slot->info.set_gcd_index(0);
        slot->info.set_name(prop.name);
        slot->info.set_total_vram_mb(total_b / (1024ULL * 1024ULL));
        slot->info.set_free_vram_mb(free_b / (1024ULL * 1024ULL));
        slot->info.set_default_precision(PRECISION_BF16);
        cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking);
        slots_.push_back(std::move(slot));
      }
    }
  }

  ~CudaPro6000Backend() override {
    for (auto& slot : slots_) {
      if (slot->stream != nullptr) {
        cudaSetDevice(slot->info.logical_id());
        cudaStreamDestroy(slot->stream);
        slot->stream = nullptr;
      }
    }
  }

  void GetClusterInfo(ClusterInfoResponse* out) override {
    out->set_backend(BACKEND_CUDA);
    out->set_engine_version("0.2.0-cuda13");
    out->set_full_precision_bf16_locked(false);
    for (auto& slot : slots_) {
      std::lock_guard<std::mutex> lk(slot->mu);
      cudaSetDevice(slot->info.logical_id());
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        slot->info.set_free_vram_mb(free_b / (1024ULL * 1024ULL));
      }
      *out->add_devices() = slot->info;
    }
  }

  bool LoadModel(const LoadModelRequest& req, LoadModelResponse* out, std::string* err) override {
    if (req.logical_device_id() < 0 || static_cast<size_t>(req.logical_device_id()) >= slots_.size()) {
      *err = "Invalid CUDA device id";
      return false;
    }
    auto& slot = *slots_[static_cast<size_t>(req.logical_device_id())];
    std::lock_guard<std::mutex> lk(slot.mu);
    cudaSetDevice(req.logical_device_id());

    const std::string key = MakeModelKey(req.model_id(), req.lora_ids());
    const bool hit = (slot.loaded_key == key && !key.empty());
    slot.loaded_key = key;
    slot.info.set_loaded_model_id(req.model_id());

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    slot.info.set_free_vram_mb(free_b / (1024ULL * 1024ULL));

    out->set_ok(true);
    out->set_cache_hit(hit);
    out->set_vram_used_mb((total_b - free_b) / (1024ULL * 1024ULL));
    out->set_message(hit ? "cuda_cache_hit" : "cuda_model_loaded");
    return true;
  }

  bool RenderShot(const RenderShotRequest& req, RenderShotResponse* out, std::string* err) override {
    if (req.logical_device_id() < 0 || static_cast<size_t>(req.logical_device_id()) >= slots_.size()) {
      *err = "Invalid CUDA device id";
      return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto& slot = *slots_[static_cast<size_t>(req.logical_device_id())];
    fs::path out_dir = req.output_dir().empty() ? fs::path("/tmp/cinema_out") : fs::path(req.output_dir());
    fs::create_directories(out_dir);

    fs::path pre_ppm = out_dir / (req.shot_id() + "_gpu_keyframe.ppm");
    uint32_t kf_w = std::min<uint32_t>(std::max<uint32_t>(req.width(), 64), 1280);
    uint32_t kf_h = std::min<uint32_t>(std::max<uint32_t>(req.height(), 64), 1280);
    std::vector<uint8_t> host_src;
    const bool has_external_ppm = LoadPpmRgb(pre_ppm, &kf_w, &kf_h, &host_src);

    const size_t nbytes = static_cast<size_t>(kf_w) * kf_h * 3;
    std::vector<uint8_t> host_dst(nbytes);

    {
      std::lock_guard<std::mutex> lk(slot.mu);
      cudaSetDevice(req.logical_device_id());
      const std::string key = MakeModelKey(req.model_id(), req.lora_ids());
      slot.loaded_key = key;
      slot.info.set_loaded_model_id(req.model_id());

      uint8_t* d_src = nullptr;
      uint8_t* d_dst = nullptr;
      if (cudaMalloc(&d_dst, nbytes) != cudaSuccess) {
        *err = "cudaMalloc d_dst failed";
        return false;
      }

      cudaError_t kerr = cudaSuccess;
      if (has_external_ppm) {
        if (cudaMalloc(&d_src, nbytes) != cudaSuccess) {
          cudaFree(d_dst);
          *err = "cudaMalloc d_src failed";
          return false;
        }
        cudaMemcpyAsync(d_src, host_src.data(), nbytes, cudaMemcpyHostToDevice, slot.stream);
        kerr = launch_lut_and_pack_kernel(d_src, d_dst, kf_w, kf_h, 0.0f, slot.stream);
      } else {
        const uint64_t hval = HashPromptSeed(req.shot_id() + "|" + req.prompt(), req.seed());
        kerr = launch_synth_anime_frame_kernel(d_dst, kf_w, kf_h, hval, slot.stream);
      }

      if (kerr != cudaSuccess) {
        if (d_src) cudaFree(d_src);
        cudaFree(d_dst);
        *err = std::string("CUDA kernel launch failed: ") + cudaGetErrorString(kerr);
        return false;
      }

      cudaMemcpyAsync(host_dst.data(), d_dst, nbytes, cudaMemcpyDeviceToHost, slot.stream);
      cudaStreamSynchronize(slot.stream);
      if (d_src) cudaFree(d_src);
      cudaFree(d_dst);
    }

    std::string shm_name;
    {
      std::lock_guard<std::mutex> shm_lk(shm_mu_);
      shm_name = shm_pool_.PublishRgbBuffer(host_dst);
    }

    fs::path ppm_path = out_dir / (req.shot_id() + "_keyframe.ppm");
    {
      std::ofstream pf(ppm_path, std::ios::binary);
      pf << "P6\n" << kf_w << " " << kf_h << "\n255\n";
      pf.write(reinterpret_cast<const char*>(host_dst.data()), static_cast<std::streamsize>(host_dst.size()));
    }

    fs::path meta_path = out_dir / (req.shot_id() + "_render.json");
    {
      std::ofstream mf(meta_path);
      mf << "{\n"
         << "  \"shot_id\": \"" << req.shot_id() << "\",\n"
         << "  \"backend\": \"cuda13_blackwell\",\n"
         << "  \"logical_device_id\": " << req.logical_device_id() << ",\n"
         << "  \"model_id\": \"" << req.model_id() << "\",\n"
         << "  \"external_diffusers_keyframe\": " << (has_external_ppm ? "true" : "false") << ",\n"
         << "  \"keyframe_ppm\": \"" << ppm_path.string() << "\"\n"
         << "}\n";
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t elapsed =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

    out->set_ok(true);
    out->set_shot_id(req.shot_id());
    out->set_logical_device_id(req.logical_device_id());
    out->set_effective_precision(req.precision() == PRECISION_FP8 ? "fp8" : "bf16");
    out->set_elapsed_ms(elapsed);
    out->set_output_artifact_path(ppm_path.string());
    out->set_message(has_external_ppm ? "cuda_lut_shm_ok" : "cuda_synth_shm_ok");

    auto* desc = out->mutable_keyframe_shm();
    desc->set_shm_name(shm_name);
    desc->set_byte_offset(0);
    desc->set_byte_length(host_dst.size());
    desc->set_width(kf_w);
    desc->set_height(kf_h);
    desc->set_frames(1);
    desc->set_channels(3);
    return true;
  }

 private:
  std::vector<std::unique_ptr<CudaDeviceSlot>> slots_;
  std::mutex shm_mu_;
  ShmPool shm_pool_;
};

}  // namespace

std::unique_ptr<InferenceBackend> CreateBackend(const std::string& /*topology*/) {
  return std::make_unique<CudaPro6000Backend>();
}

}  // namespace cinema::engine
#endif
