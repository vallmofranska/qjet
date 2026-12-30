// The shared Gated DeltaNet layers kernels (common/gdn.cuh) instantiated for Qwen3.8-27B.
#include "gdn.cuh"
#include "qwen38_27b.h"

namespace q27 {
Q27_INSTANTIATE_GDN(Qwen38_27B)
Q27_INSTANTIATE_GDN_ST(Qwen38_27B, __half)
Q27_INSTANTIATE_GDN_ST(Qwen38_27B, bf16)
}  // namespace q27
