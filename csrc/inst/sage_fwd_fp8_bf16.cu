// SageAttention-Mars kernel instantiations: FP8(e4m3)-QK + BF16-PV (binding 3,
// htcore1600 series at runtime; FP8 sources dequantize exactly to FP16/BF16).
#include <hctlass/hctlass.h>
#include <hctlass/numeric_types.h>

#include "../sage_attn_cuda.h"
#include "../sage_fwd_kernel.h"

namespace sage_attn {

void run_sage_fwd_fp8_bf16(const SageFwdParams& params, cudaStream_t stream, bool is_causal) {
    if (is_causal) {
        run_sage_qk_fwd_kernel<uint8_t, hctlass::bfloat16_t, hctlass::bfloat16_t, hctlass::bfloat16_t, true, false>(params, stream);
    } else {
        run_sage_qk_fwd_kernel<uint8_t, hctlass::bfloat16_t, hctlass::bfloat16_t, hctlass::bfloat16_t, false, false>(params, stream);
    }
}

} // namespace sage_attn