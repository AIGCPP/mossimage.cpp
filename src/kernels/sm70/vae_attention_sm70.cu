// Volta VAE mid-block attention forwards to the shared sm_7x descriptor-cached cuBLASLt fp32 slab implementation
// (compiled for both sm_70 and sm_75 in mossinfer_sm7x).
#include "kernels/sm70/vae_sm70.h"
#include "kernels/sm75/sm75.h"

namespace mi::kernels::sm70 {

std::size_t vae_attention_workspace_bytes(std::int64_t length) {
  return sm75::vae_attention_workspace_bytes(length);
}

void vae_attention_fp32(cublasLtHandle_t lt, const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                        float scale, void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
  sm75::vae_attention_fp32(lt, q, k, v, out, scale, workspace, workspace_bytes, stream);
}

}  // namespace mi::kernels::sm70
