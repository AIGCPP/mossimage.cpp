#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "device_math.h"
#include "te_dequant.h"

namespace mi::hip::te_dequant {
namespace {

using namespace hip_block::detail;

constexpr int kWave = 32;
constexpr int kGroup = 256;  // ConvRot's Hadamard group

struct DequantArgs {
  const std::int8_t* q;
  const float* scale;
  std::uint16_t* out;
  int k, groups;
};

// Four waves per workgroup, one 256-element group per wave. Each wave is exactly one 32-lane warp (the build forces
// wave32 on gfx103x and the other targets are wave32) and touches only its own row of v. The load and the store both
// use j = t * 8 + i, which the same thread reads back, so they need no barrier and the workgroup may go straight to
// the next base. Between two radix-4 stages a lane's four operands (strides 4/16/64) span several lanes of that warp,
// so __syncwarp() is required there (also on Volta-style independent-thread-scheduling targets); a block-wide
// __syncthreads() is not, because no wave ever reads another wave's row. Four groups per workgroup cut launch overhead 4x.
constexpr int kGroupsPerBlock = 4;

__global__ __launch_bounds__(kWave * kGroupsPerBlock) void dequant_i8_kernel(const DequantArgs a) {
  __shared__ float v[kGroupsPerBlock][kGroup];
  const int wave = static_cast<int>(threadIdx.x) / kWave;
  const int t = static_cast<int>(threadIdx.x) % kWave;
  const int groups_per_row = a.k / kGroup;
  for (int base = static_cast<int>(blockIdx.x) * kGroupsPerBlock; base < a.groups;
       base += static_cast<int>(gridDim.x) * kGroupsPerBlock) {
    const int g = base + wave;
    const bool valid = g < a.groups;
    const int gg = valid ? g : 0;  // idle waves still reach every __syncwarp(), with a harmless duplicate of group 0
    const float sc = valid ? a.scale[gg / groups_per_row] : 0.0f;
    const std::int64_t at = static_cast<std::int64_t>(gg) * kGroup;
    HIP_BLOCK_UNROLL
    for (int i = 0; i < kGroup / kWave; ++i) {
      const int j = t * (kGroup / kWave) + i;
      v[wave][j] = static_cast<float>(a.q[at + j]) * sc;
    }
    for (int step = 1; step < kGroup; step <<= 2) {
      // 64 butterflies per stage, two per lane.
      HIP_BLOCK_UNROLL
      for (int b = t * (kGroup / (4 * kWave)); b < t * (kGroup / (4 * kWave)) + kGroup / (4 * kWave); ++b) {
        const int ibase = (b / step) * 4 * step, off = b % step;
        const float w0 = v[wave][ibase + off], w1 = v[wave][ibase + step + off];
        const float w2 = v[wave][ibase + 2 * step + off], w3 = v[wave][ibase + 3 * step + off];
        const float p = w0 - w3, q = w0 + w3, r = w1 + w2, s = w1 - w2;
        v[wave][ibase + off] = 0.5f * (p + r);
        v[wave][ibase + step + off] = 0.5f * (q + s);
        v[wave][ibase + 2 * step + off] = 0.5f * (q - s);
        v[wave][ibase + 3 * step + off] = 0.5f * (r - p);
      }
      __syncwarp();  // the next stage reads values written by other lanes of this warp
    }
    if (valid) {
      HIP_BLOCK_UNROLL
      for (int i = 0; i < kGroup / kWave; ++i) {
        const int j = t * (kGroup / kWave) + i;
        a.out[at + j] = bf(v[wave][j]);
      }
    }
  }
}

}  // namespace

void dequant_i8(const std::int8_t* q, const float* scale, std::uint16_t* out, int n, int k, hipStream_t stream) {
  if (n <= 0 || k <= 0) throw std::invalid_argument("te_dequant: n and k must be positive");
  if (k % kGroup != 0) throw std::invalid_argument("te_dequant: k must be a multiple of 256");
  // n * (k / 256) is computed in int in the kernel's index type; do it in 64 bits here so hostile dimensions cannot
  // wrap into a small/negative group count, and reject counts the kernel cannot represent.
  const std::int64_t groups64 = static_cast<std::int64_t>(n) * (static_cast<std::int64_t>(k) / kGroup);
  if (groups64 <= 0 || groups64 > std::numeric_limits<int>::max())
    throw std::invalid_argument("te_dequant: n*(k/256) exceeds the device index range");
  if (q == nullptr || scale == nullptr || out == nullptr)
    throw std::invalid_argument("te_dequant: null device pointer");
  // The kernel loads float scales and stores uint16_t outputs directly. q is byte-addressed and needs no alignment.
  if (reinterpret_cast<std::uintptr_t>(scale) % alignof(float) != 0 ||
      reinterpret_cast<std::uintptr_t>(out) % alignof(std::uint16_t) != 0)
    throw std::invalid_argument("te_dequant: scale/out pointers are not naturally aligned");
  const int groups = static_cast<int>(groups64);
  const DequantArgs a{q, scale, out, k, groups};
  const std::int64_t blocks64 = (groups64 + kGroupsPerBlock - 1) / kGroupsPerBlock;
  dequant_i8_kernel<<<dim3(static_cast<unsigned>(blocks64 < 4096 ? blocks64 : 4096)),
                      dim3(kWave * kGroupsPerBlock), 0, stream>>>(a);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("te_dequant: ") + hipGetErrorString(e));
}

}  // namespace mi::hip::te_dequant
