// Shared by the CUDA benchmarks: error checking and the bandwidth ceiling.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "gemv_kernels.cuh"  // gemv::bw_read

#define CUDA_CHECK(call)                                                                    \
    do {                                                                                    \
        cudaError_t e_ = (call);                                                            \
        if (e_ != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_),      \
                         __FILE__, __LINE__, cudaGetErrorString(e_));                       \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

// Best of 4 timed streaming reads of a `bytes`-sized buffer: the most bandwidth
// any kernel can get on this GPU (T4: ~277 GB/s of the 320 GB/s spec).
static double measure_ceiling(size_t bytes) {
    size_t n = bytes / sizeof(uint4);
    uint4* buf;
    uint32_t* out;
    CUDA_CHECK(cudaMalloc(&buf, n * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&out, 4));
    CUDA_CHECK(cudaMemset(buf, 1, n * sizeof(uint4)));
    int sms;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    double best = 0;
    for (int rep = 0; rep < 5; ++rep) {
        CUDA_CHECK(cudaEventRecord(a));
        gemv::bw_read<<<sms * 8, 256>>>(buf, n, out);
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        if (rep) best = std::max(best, bytes / (ms * 1e-3) / 1e9);  // rep 0 = warm-up
    }
    CUDA_CHECK(cudaGetLastError());
    cudaFree(buf);
    cudaFree(out);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best;
}
