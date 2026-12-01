// Private experiment. Compile instead of qwen35.hip; retain original ABI
// under an explicit diagnostic name, with no dynamic symbol recursion.
#define nq35_mv nq35_mv_original
#include "qwen35.hip"
#undef nq35_mv

namespace q35_two_rows {
__global__ void kernel(const void* w, int rows, int cols,
                       const float* x, float* y) {
    const int t = threadIdx.x;
    const int row = blockIdx.x * 2;
    const bool second = row + 1 < rows;
    float a = 0, b = 0;
    for (int i = t; i < cols; i += 256) {
        const float xi = x[i];
        a += nq35::quant(w, 8, row * cols + i, HalfReader{}) * xi;
        if (second)
            b += nq35::quant(w, 8, (row + 1) * cols + i, HalfReader{}) * xi;
    }
    __shared__ float tmp[2][256];
    tmp[0][t] = a;
    tmp[1][t] = b;
    __syncthreads();
    for (int k = 128; k; k /= 2) {
        if (t < k) {
            tmp[0][t] += tmp[0][t + k];
            tmp[1][t] += tmp[1][t + k];
        }
        __syncthreads();
    }
    if (t == 0) {
        y[row] = tmp[0][0];
        if (second) y[row + 1] = tmp[1][0];
    }
}
}

extern "C" int nq35_mv(ns_gpu* g, const void* w, int type, int rows,
                        int cols, const float* x, float* y) {
    if (type != 8) return nq35_mv_original(g, w, type, rows, cols, x, y);
    if (!g || !w || !x || !y || rows <= 0 || cols <= 0 ||
        cols > INT32_MAX - 255 || cols % 32 ||
        int64_t(rows) * cols > INT32_MAX ||
        (int64_t(rows) * cols / 32) * 34 > INT32_MAX ||
        reinterpret_cast<uintptr_t>(w) % 2 ||
        reinterpret_cast<uintptr_t>(x) % 4 ||
        reinterpret_cast<uintptr_t>(y) % 4)
        return ns_fail("qwen35 two rows: invalid Q8 matrix");
    // Same caller-owned extent/nonaliasing contract as scalar_fast.h.
    NS_CU(hipSetDevice(g->dev));
    q35_two_rows::kernel<<<(rows + 1) / 2, 256, 0, g->q>>>(w, rows, cols, x, y);
    NS_LAUNCH_CHECK();
    return 0;
}
