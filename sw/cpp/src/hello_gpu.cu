// GPU smoke test: device query plus a vector add.
//
//   ./hello_gpu            -> prints GPU info, runs your vector add, checks the result
//
// Run it first on a new node: it proves the driver and the toolkit work.

#include <cmath>
#include <cstdio>
#include <vector>

#include "cuda_check.hpp"

// ---------------------------------------------------------------- kernel
// c[i] = a[i] + b[i] for i in [0, n). One thread per element.
__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's element
    if (i < n) c[i] = a[i] + b[i];                     // the last block may stick out past n
}

// ---------------------------------------------------------------- device query
static bool printDevices() {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count == 0) {
        std::printf("No usable NVIDIA GPU (%s).\n"
                    "Compiling works without a GPU; to RUN use the cloud: scripts/cloud.sh\n",
                    cudaGetErrorString(e));
        return false;
    }
    int driver = 0, runtime = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    std::printf("CUDA driver %d.%d, runtime %d.%d, %d GPU(s)\n", driver / 1000, driver % 1000 / 10,
                runtime / 1000, runtime % 1000 / 10, count);
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, d));
        std::printf("  [%d] %s  sm_%d%d  %d SMs  %.1f GB  max threads/block %d  shared/block %zu KB\n",
                    d, p.name, p.major, p.minor, p.multiProcessorCount,
                    p.totalGlobalMem / 1073741824.0, p.maxThreadsPerBlock, p.sharedMemPerBlock / 1024);
    }
    return true;
}

int main() {
    if (!printDevices()) return 1;

    const int n = 1 << 20;                       // ~1 million elements
    const size_t bytes = n * sizeof(float);
    std::vector<float> a(n), b(n), c(n, -1.f);
    for (int i = 0; i < n; ++i) { a[i] = float(i); b[i] = 2.f * float(i); }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    const unsigned block = 256;
    const unsigned grid = ceilDiv(n, block);
    GpuTimer timer;
    timer.start();
    vectorAdd<<<grid, block>>>(d_a, d_b, d_c, n);
    float ms = timer.stop();
    CUDA_CHECK_KERNEL();
    std::printf("vectorAdd: %u blocks x %u threads, %.3f ms\n", grid, block, ms);

    CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    int bad = 0;
    for (int i = 0; i < n; ++i)
        if (std::fabs(c[i] - 3.f * float(i)) > 1e-3f) ++bad;
    std::printf("vectorAdd: %s (%d / %d wrong)\n", bad ? "FAIL" : "PASS", bad, n);
    return bad ? 1 : 0;
}
