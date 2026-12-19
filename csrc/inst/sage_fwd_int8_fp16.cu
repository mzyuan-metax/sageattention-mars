// SageAttention-Mars kernel instantiations: INT8-QK + FP16-PV (binding 1).
#include <hctlass/hctlass.h>
#include <hctlass/numeric_types.h>

#include "../sage_attn_cuda.h"
#include "../sage_fwd_kernel.h"

namespace sage_attn {

void run_sage_fwd_int8_fp16(const SageFwdParams& params, cudaStream_t stream, bool is_causal) {
    if (is_causal) {
        run_sage_qk_fwd_kernel<int8_t, hctlass::half_t, hctlass::half_t, hctlass::half_t, true, false>(params, stream);
    } else {
        run_sage_qk_fwd_kernel<int8_t, hctlass::half_t, hctlass::half_t, hctlass::half_t, false, false>(params, stream);
    }
}

} // namespace sage_attn