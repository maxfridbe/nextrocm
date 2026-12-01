#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// GPU context, not an independently owned diffusion context. F32 (dtype=0) only.
// x[N,H,W,C*r*r] + nearest base[N,H,W,C] -> out[N,H*r,W*r,C].
// Each span <=1GiB; positive dimensions; aligned pointers; output disjoint
// from both inputs. Caller owns device buffers through queue synchronization.
int ns_depth_pixel_shuffle_add(void* gpu, const void* x, int dtype,
    int64_t n, int64_t h, int64_t w, int64_t c, int64_t r,
    const void* base, void* out);
#ifdef __cplusplus
}
#endif
