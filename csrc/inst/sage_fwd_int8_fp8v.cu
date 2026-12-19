// SageAttention-Mars kernel instantiations: INT8-QK + FP8(e4m3)-PV with per-head
// V scale (binding 2, htcore1600 series at runtime).
#include <hctlass/hctlass.h>
#include <hctlass/numeric_types.h>

#include "../sage_attn_cuda.h"
#include "../sage_fwd_kernel.h"

namespace sage_attn {

void run_sage_fwd_int8_fp8v(const SageFwdParams& params, cudaStream_t stream, bool is_causal) {
    if (is_causal) {
        run_sage_qk_fwd_kernel<int8_t, uint8_t, hctlass::half_t, hctlass::half_t, true, true>(params, stream);
    } else {
        run_sage_qk_fwd_kernel<int8_t, uint8_t, hctlass::half_t, hctlass::half_t, false, true>(params, stream);
    }
}

} // namespace sage_attn