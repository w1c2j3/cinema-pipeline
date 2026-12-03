#include "cinema_engine/backend.hpp"
#include "cinema_engine/shm_buffer.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace cinema::engine {

namespace {

struct LogicalDeviceState {
  DeviceNode info;
  std::string loaded_key;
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

std::vector<uint8_t> SynthesizeAnimeRgbFrame(uint32_t w, uint32_t h, uint64_t hash,
                                             const std::string& shot_type) {
  std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
  const uint8_t base_r = static_cast<uint8_t>(48 + (hash & 0x5F));
  const uint8_t base_g = static_cast<uint8_t>(42 + ((hash >> 8) & 0x5F));
  const uint8_t base_b = static_cast<uint8_t>(76 + ((hash >> 16) & 0x6F));

  for (uint32_t y = 0; y < h; ++y) {
    const uint8_t grad = static_cast<uint8_t>((y * 70U) / (h ? h : 1U));
    for (uint32_t x = 0; x < w; ++x) {
      const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
      uint8_t r = static_cast<uint8_t>((base_r + grad) & 0xFF);
      uint8_t g = static_cast<uint8_t>((base_g + ((x * 40U) / (w ? w : 1U))) & 0xFF);
      uint8_t b = static_cast<uint8_t>((base_b + (grad / 2U)) & 0xFF);
      // Add cel-style diagonal accent band based on shot_type
      if (shot_type == "action" && ((x + y) % 37 < 4)) {
        r = 230;
        g = 85;
        b = 95;
      } else if (shot_type == "dialogue" && x > w / 3 && x < (2 * w) / 3 && y > h / 4 && y < (3 * h) / 4) {
        r = static_cast<uint8_t>(std::min<int>(255, r + 36));
        g = static_cast<uint8_t>(std::min<int>(255, g + 28));
        b = static_cast<uint8_t>(std::min<int>(255, b + 20));
      }
      rgb[idx + 0] = r;
      rgb[idx + 1] = g;
      rgb[idx + 2] = b;
    }
  }
  return rgb;
}

class MockBackend final : public InferenceBackend {
 public:
  explicit MockBackend(const std::string& topology)
      : rocm_topology_(topology != "cuda_pro6000_4x") {
    if (rocm_topology_) {
      backend_kind_ = BACKEND_ROCM;
      bf16_locked_ = true;
      // 4x AMD MI250 => 8x 64GB GCD logical nodes
      for (int i = 0; i < 8; ++i) {
        auto st = std::make_unique<LogicalDeviceState>();
        st->info.set_logical_id(i);
        st->info.set_physical_gpu_id(i / 2);
        st->info.set_gcd_index(i % 2);
        st->info.set_name("AMD Instinct MI250 GCD-" + std::to_string(i) + " (Mock)");
        st->info.set_total_vram_mb(65536);
        st->info.set_free_vram_mb(64512);
        st->info.set_default_precision(PRECISION_BF16);
        devices_.push_back(std::move(st));
      }
    } else {
      backend_kind_ = BACKEND_CUDA;
      bf16_locked_ = false;
      // 4x NVIDIA RTX PRO 6000 Blackwell (96GB)
      for (int i = 0; i < 4; ++i) {
        auto st = std::make_unique<LogicalDeviceState>();
        st->info.set_logical_id(i);
        st->info.set_physical_gpu_id(i);
        st->info.set_gcd_index(0);
        st->info.set_name("NVIDIA RTX PRO 6000-" + std::to_string(i) + " (Mock)");
        st->info.set_total_vram_mb(98304);
        st->info.set_free_vram_mb(97280);
        st->info.set_default_precision(PRECISION_BF16);
        devices_.push_back(std::move(st));
      }
    }
  }

  void GetClusterInfo(ClusterInfoResponse* out) override {
    out->set_backend(backend_kind_);
    out->set_engine_version("0.1.0-mock");
    out->set_full_precision_bf16_locked(bf16_locked_);
    for (const auto& dev : devices_) {
      std::lock_guard<std::mutex> lk(dev->mu);
      *out->add_devices() = dev->info;
    }
  }

  bool LoadModel(const LoadModelRequest& req, LoadModelResponse* out, std::string* err) override {
    if (req.logical_device_id() < 0 ||
        static_cast<size_t>(req.logical_device_id()) >= devices_.size()) {
      *err = "Invalid logical_device_id";
      return false;
    }
    if (bf16_locked_ && req.precision() != PRECISION_BF16 && req.precision() != PRECISION_UNSPECIFIED) {
      *err = "ROCm MI250 8xGCD backend requires full-precision BF16";
      return false;
    }
    auto& dev = *devices_[static_cast<size_t>(req.logical_device_id())];
    std::lock_guard<std::mutex> lk(dev.mu);
    const std::string key = MakeModelKey(req.model_id(), req.lora_ids());
    const bool hit = (dev.loaded_key == key && !key.empty());
    if (!hit) {
      std::this_thread::sleep_for(std::chrono::milliseconds(8));
      dev.loaded_key = key;
      dev.info.set_loaded_model_id(req.model_id());
      const uint64_t used = 28672;
      dev.info.set_free_vram_mb(dev.info.total_vram_mb() - used);
    }
    out->set_ok(true);
    out->set_cache_hit(hit);
    out->set_vram_used_mb(28672);
    out->set_message(hit ? "model_cache_hit" : "model_loaded");
    return true;
  }

  bool RenderShot(const RenderShotRequest& req, RenderShotResponse* out, std::string* err) override {
    if (req.logical_device_id() < 0 ||
        static_cast<size_t>(req.logical_device_id()) >= devices_.size()) {
      *err = "Invalid logical_device_id";
      return false;
    }
    if (bf16_locked_ && req.precision() != PRECISION_BF16 && req.precision() != PRECISION_UNSPECIFIED) {
      *err = "ROCm MI250 8xGCD backend strictly enforces BF16 precision";
      return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto& dev = *devices_[static_cast<size_t>(req.logical_device_id())];
    {
      std::lock_guard<std::mutex> lk(dev.mu);
      const std::string key = MakeModelKey(req.model_id(), req.lora_ids());
      if (dev.loaded_key != key) {
        std::this_thread::sleep_for(std::chrono::milliseconds(6));
        dev.loaded_key = key;
        dev.info.set_loaded_model_id(req.model_id());
      }
      // Simulate lightweight diffusion compute scaled by stage
      const int sim_ms = (req.stage() == "final") ? 18 : 6;
      std::this_thread::sleep_for(std::chrono::milliseconds(sim_ms));
    }

    // Generate preview keyframe tensor (bounded resolution for fast local SHM & PPM I/O)
    const uint32_t kf_w = std::min<uint32_t>(std::max<uint32_t>(req.width(), 64), 320);
    const uint32_t kf_h = std::min<uint32_t>(std::max<uint32_t>(req.height(), 64), 320);
    const uint64_t hval = HashPromptSeed(req.shot_id() + "|" + req.prompt(), req.seed());
    std::vector<uint8_t> rgb = SynthesizeAnimeRgbFrame(kf_w, kf_h, hval, req.shot_type());

    std::string shm_name;
    {
      std::lock_guard<std::mutex> shm_lk(shm_mu_);
      shm_name = shm_pool_.PublishRgbBuffer(rgb);
    }

    fs::path out_dir = req.output_dir().empty() ? fs::path("/tmp/cinema_out") : fs::path(req.output_dir());
    fs::create_directories(out_dir);
    fs::path ppm_path = out_dir / (req.shot_id() + "_keyframe.ppm");
    {
      std::ofstream pf(ppm_path, std::ios::binary);
      pf << "P6\n" << kf_w << " " << kf_h << "\n255\n";
      pf.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    }

    fs::path meta_path = out_dir / (req.shot_id() + "_render.json");
    {
      std::ofstream mf(meta_path);
      mf << "{\n"
         << "  \"shot_id\": \"" << req.shot_id() << "\",\n"
         << "  \"shot_type\": \"" << req.shot_type() << "\",\n"
         << "  \"stage\": \"" << req.stage() << "\",\n"
         << "  \"logical_device_id\": " << req.logical_device_id() << ",\n"
         << "  \"model_id\": \"" << req.model_id() << "\",\n"
         << "  \"width\": " << req.width() << ",\n"
         << "  \"height\": " << req.height() << ",\n"
         << "  \"frame_count\": " << req.frame_count() << ",\n"
         << "  \"fps\": " << req.fps() << ",\n"
         << "  \"seed\": " << req.seed() << ",\n"
         << "  \"precision\": \"bf16\",\n"
         << "  \"keyframe_ppm\": \"" << ppm_path.string() << "\"\n"
         << "}\n";
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t elapsed =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

    out->set_ok(true);
    out->set_message("rendered_ok");
    out->set_shot_id(req.shot_id());
    out->set_logical_device_id(req.logical_device_id());
    out->set_effective_precision(req.precision() == PRECISION_FP8 && !bf16_locked_ ? "fp8" : "bf16");
    out->set_elapsed_ms(elapsed);
    out->set_output_artifact_path(ppm_path.string());

    auto* desc = out->mutable_keyframe_shm();
    desc->set_shm_name(shm_name);
    desc->set_byte_offset(0);
    desc->set_byte_length(rgb.size());
    desc->set_width(kf_w);
    desc->set_height(kf_h);
    desc->set_frames(1);
    desc->set_channels(3);
    return true;
  }

 private:
  bool rocm_topology_ = true;
  BackendKind backend_kind_ = BACKEND_ROCM;
  bool bf16_locked_ = true;
  std::vector<std::unique_ptr<LogicalDeviceState>> devices_;
  std::mutex shm_mu_;
  ShmPool shm_pool_;
};

}  // namespace

#ifdef CINEMA_BACKEND_MOCK
std::unique_ptr<InferenceBackend> CreateBackend(const std::string& topology) {
  return std::make_unique<MockBackend>(topology);
}
#endif

}  // namespace cinema::engine
