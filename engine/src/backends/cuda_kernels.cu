#include <cuda_runtime.h>
#include <cstdint>

namespace cinema::engine {

__global__ void cel_lut_grade_kernel(const uint8_t* __restrict__ src,
                                     uint8_t* __restrict__ dst,
                                     uint32_t width,
                                     uint32_t height,
                                     float contrast_boost) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = width * height;
  if (idx >= total) return;

  const uint32_t base = idx * 3;
  // Normalize to [0, 1] and apply crisp anime S-curve tone mapping
  for (int c = 0; c < 3; ++c) {
    float v = static_cast<float>(src[base + c]) / 255.0f;
    float s = v + contrast_boost * __sinf(6.2831853f * v);
    s = fminf(1.0f, fmaxf(0.0f, s));
    dst[base + c] = static_cast<uint8_t>(s * 255.0f + 0.5f);
  }
}

__global__ void synth_anime_frame_kernel(uint8_t* __restrict__ dst,
                                         uint32_t width,
                                         uint32_t height,
                                         uint64_t seed_hash) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = width * height;
  if (idx >= total) return;

  const uint32_t y = idx / width;
  const uint32_t x = idx % width;
  const uint8_t br = static_cast<uint8_t>(52 + (seed_hash & 0x5F));
  const uint8_t bg = static_cast<uint8_t>(44 + ((seed_hash >> 8) & 0x5F));
  const uint8_t bb = static_cast<uint8_t>(84 + ((seed_hash >> 16) & 0x6F));

  const uint32_t grad = (y * 64U) / (height ? height : 1U);
  const uint32_t base = idx * 3;
  dst[base + 0] = static_cast<uint8_t>((br + grad) & 0xFF);
  dst[base + 1] = static_cast<uint8_t>((bg + ((x * 36U) / (width ? width : 1U))) & 0xFF);
  dst[base + 2] = static_cast<uint8_t>((bb + grad / 2U) & 0xFF);
}

cudaError_t launch_lut_and_pack_kernel(const uint8_t* d_src,
                                       uint8_t* d_dst,
                                       uint32_t width,
                                       uint32_t height,
                                       float contrast_boost,
                                       cudaStream_t stream) {
  const uint32_t total = width * height;
  const uint32_t block = 256;
  const uint32_t grid = (total + block - 1) / block;
  cel_lut_grade_kernel<<<grid, block, 0, stream>>>(d_src, d_dst, width, height, contrast_boost);
  return cudaGetLastError();
}

cudaError_t launch_synth_anime_frame_kernel(uint8_t* d_dst,
                                            uint32_t width,
                                            uint32_t height,
                                            uint64_t seed_hash,
                                            cudaStream_t stream) {
  const uint32_t total = width * height;
  const uint32_t block = 256;
  const uint32_t grid = (total + block - 1) / block;
  synth_anime_frame_kernel<<<grid, block, 0, stream>>>(d_dst, width, height, seed_hash);
  return cudaGetLastError();
}

}  // namespace cinema::engine
