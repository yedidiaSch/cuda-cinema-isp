// Error checking + GPU timing helpers. Include from .cu files.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// CUDA errors are SILENT unless you check them. Wrap every CUDA API call:
//     CUDA_CHECK(cudaMalloc(&ptr, bytes));
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error '%s' at %s:%d\n  in: %s\n",        \
                         cudaGetErrorString(err_), __FILE__, __LINE__, #call);  \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// After every kernel launch:  myKernel<<<grid, block>>>(...); CUDA_CHECK_KERNEL();
// cudaGetLastError catches bad launch configs; the sync catches crashes inside the kernel.
// (The sync makes it slow - fine for debugging; leave it out when measuring streams.)
#define CUDA_CHECK_KERNEL()                         \
    do {                                            \
        CUDA_CHECK(cudaGetLastError());             \
        CUDA_CHECK(cudaDeviceSynchronize());        \
    } while (0)

// Kernel launches are ASYNC - a CPU clock measures nothing useful. Use GPU events:
//     GpuTimer t; t.start(); kernel<<<...>>>(...); float ms = t.stop();
struct GpuTimer {
    cudaEvent_t a{}, b{};
    GpuTimer()  { CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b)); }
    ~GpuTimer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(a, s)); }
    float stop(cudaStream_t s = 0) {
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return ms;
    }
};

// Integer "divide and round UP" - for grid sizes:  dim3 grid(ceilDiv(w, 16), ceilDiv(h, 16));
inline unsigned ceilDiv(unsigned n, unsigned d) { return (n + d - 1) / d; }
