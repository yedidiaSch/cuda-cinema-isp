// The GPU ISP (baseline debayerGPU + optimized DebayerPipeline).
//
// One kernel, one thread per 2x2 Bayer cell, everything in one pass:
//   black level -> bilinear demosaic -> white balance -> gamma 1/2.2 -> 8-bit BGR.
// main_debayer.cpp compares the output with OpenCV and prints PSNR (target > 40 dB).
//
// The math mirrors the OpenCV reference (eval.cpp) on purpose, so the two match almost bit for bit:
//   - after the black level, values are quantized to 16 bits (0..65535), like the reference;
//   - the demosaic averages with OpenCV's integer rounding: (a+b+1)>>1 and (a+b+c+d+2)>>2.
//
// Any of the 4 Bayer patterns works. CRVD is GBRG:   x even   x odd
//                                        y even:      G        B
//                                        y odd :      R        G

#include <algorithm>
#include <stdexcept>

#include "cuda_check.hpp"
#include "debayer.hpp"
#include "isp_device.cuh"

// ------------------------------------------------------------------------- device code
// White balance gain, clamp, gamma, 0..255 (same order and rounding as the reference).
__device__ __forceinline__ uint8_t toByte(unsigned v16, float gain) {
    float v = fminf(fmaxf(float(v16) * (1.f / 65535.f) * gain, 0.f), 1.f);
    return uint8_t(powf(v, 1.f / 2.2f) * 255.f + 0.5f);
}

// Baseline kernel: one thread per 2x2 cell, every neighbour read straight from global memory.
__global__ void debayerKernel(const uint16_t* __restrict__ raw, uint8_t* __restrict__ bgr,
                              int width, int height, int rx, int ry,
                              float black, float white,
                              float gainB, float gainG, float gainR) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cy = blockIdx.y * blockDim.y + threadIdx.y;
    const int x0 = 2 * cx, y0 = 2 * cy;
    if (x0 >= width || y0 >= height) return;

    const float scale = 1.f / (white - black);
    auto P = [&](int x, int y) { return px(raw, x, y, width, height, black, scale); };

    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            const int x = x0 + dx, y = y0 + dy;
            if (x >= width || y >= height) continue;   // odd-sized images
            unsigned r, g, b;
            demosaicPixel(P, x, y, dx, dy, rx, ry, r, g, b);
            uint8_t* out = bgr + (size_t(y) * width + x) * 3;
            out[0] = toByte(b, gainB);
            out[1] = toByte(g, gainG);
            out[2] = toByte(r, gainR);
        }
    }
}

// Optimized kernel: a block of 32x8 threads handles 32x8 cells = a 64x16 pixel tile (isp_device.cuh).
// The block first loads the tile plus a 1-pixel halo into shared memory, applying the black level
// once per pixel. Then every neighbour read is a cheap shared-memory read.
// It only writes rows [yStart, yEnd) (one strip), but reads one halo row above and below.
__global__ void debayerTiledKernel(const uint16_t* __restrict__ raw, uint8_t* __restrict__ bgr,
                                   int width, int height, int yStart, int yEnd, int rx, int ry,
                                   float black, float white,
                                   float gainB, float gainG, float gainR) {
    __shared__ unsigned short tile[TILE_H][TILE_W];

    const int x0 = blockIdx.x * (2 * TILE_CX);           // top-left pixel of the tile (even)
    const int y0 = yStart + blockIdx.y * (2 * TILE_CY);  // yStart is even, so parity is kept
    const float scale = 1.f / (white - black);

    loadBayerTile(tile, raw, x0, y0, width, height, black, scale);   // 1. tile + halo -> shared

    // 2. each thread demosaics its 2x2 cell from shared memory.
    const int cellX = x0 + 2 * threadIdx.x, cellY = y0 + 2 * threadIdx.y;
    const int lx0 = 1 + 2 * threadIdx.x, ly0 = 1 + 2 * threadIdx.y;   // cell position in the tile
    auto P = [&](int x, int y) { return unsigned(tile[ly0 + (y - cellY)][lx0 + (x - cellX)]); };

    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            const int x = cellX + dx, y = cellY + dy;
            if (x >= width || y >= yEnd) continue;
            unsigned r, g, b;
            demosaicPixel(P, x, y, dx, dy, rx, ry, r, g, b);
            uint8_t* out = bgr + (size_t(y) * width + x) * 3;
            out[0] = toByte(b, gainB);
            out[1] = toByte(g, gainG);
            out[2] = toByte(r, gainR);
        }
    }
}

// ------------------------------------------------------------------------- host code
void debayerGPU(const RawFrame& in, const SensorInfo& sensor, const std::vector<float>& wbGains,
                std::vector<uint8_t>& bgrOut, DebayerTimings& t) {
    const int w = in.width, h = in.height;
    const size_t rawBytes = size_t(w) * h * sizeof(uint16_t);
    const size_t outBytes = size_t(w) * h * 3;
    bgrOut.resize(outBytes);
    if (wbGains.size() != 3) throw std::runtime_error("debayerGPU: wbGains must be B, G, R");

    int rx = 0, ry = 0;
    redPosition(sensor.pattern, rx, ry);

    uint16_t* dRaw = nullptr;
    uint8_t* dBgr = nullptr;
    CUDA_CHECK(cudaMalloc(&dRaw, rawBytes));
    CUDA_CHECK(cudaMalloc(&dBgr, outBytes));

    GpuTimer timer;
    timer.start();
    CUDA_CHECK(cudaMemcpy(dRaw, in.data.data(), rawBytes, cudaMemcpyHostToDevice));
    t.h2dMs = timer.stop();

    const dim3 block(16, 16);
    const dim3 grid(ceilDiv(ceilDiv(w, 2), block.x), ceilDiv(ceilDiv(h, 2), block.y));
    timer.start();
    debayerKernel<<<grid, block>>>(dRaw, dBgr, w, h, rx, ry, sensor.black, sensor.white,
                                   wbGains[0], wbGains[1], wbGains[2]);
    t.kernelMs = timer.stop();
    CUDA_CHECK_KERNEL();

    timer.start();
    CUDA_CHECK(cudaMemcpy(bgrOut.data(), dBgr, outBytes, cudaMemcpyDeviceToHost));
    t.d2hMs = timer.stop();

    CUDA_CHECK(cudaFree(dRaw));
    CUDA_CHECK(cudaFree(dBgr));
}

// ------------------------------------------------------------------------- optimized pipeline
struct DebayerPipeline::Impl {
    int strips = 1;
    std::vector<int> rowBegin;               // strip s = rows [rowBegin[s], rowBegin[s+1])
    uint16_t* dRaw = nullptr;
    uint8_t* dBgr = nullptr;
    std::vector<cudaStream_t> streams;
    std::vector<cudaEvent_t> uploaded, done;
    cudaEvent_t start{}, stop{};
};

DebayerPipeline::DebayerPipeline(int width, int height, int strips)
    : impl_(new Impl), width_(width), height_(height) {
    Impl& m = *impl_;
    m.strips = std::max(1, std::min(strips, height / 2));
    for (int s = 0; s <= m.strips; ++s)      // even boundaries keep the Bayer parity per strip
        m.rowBegin.push_back(s == m.strips ? height : (height * s / m.strips) & ~1);

    const size_t rawBytes = size_t(width) * height * sizeof(uint16_t);
    const size_t outBytes = size_t(width) * height * 3;
    CUDA_CHECK(cudaMalloc(&m.dRaw, rawBytes));
    CUDA_CHECK(cudaMalloc(&m.dBgr, outBytes));
    CUDA_CHECK(cudaMallocHost(&hostIn_, rawBytes));   // pinned
    CUDA_CHECK(cudaMallocHost(&hostOut_, outBytes));  // pinned

    m.streams.resize(m.strips);
    m.uploaded.resize(m.strips);
    m.done.resize(m.strips);
    for (int s = 0; s < m.strips; ++s) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&m.streams[s], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&m.uploaded[s], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&m.done[s], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreate(&m.start));
    CUDA_CHECK(cudaEventCreate(&m.stop));
}

DebayerPipeline::~DebayerPipeline() {
    Impl& m = *impl_;
    cudaDeviceSynchronize();
    for (int s = 0; s < m.strips; ++s) {
        cudaStreamDestroy(m.streams[s]);
        cudaEventDestroy(m.uploaded[s]);
        cudaEventDestroy(m.done[s]);
    }
    cudaEventDestroy(m.start);
    cudaEventDestroy(m.stop);
    cudaFree(m.dRaw);
    cudaFree(m.dBgr);
    cudaFreeHost(hostIn_);
    cudaFreeHost(hostOut_);
    delete impl_;
}

float DebayerPipeline::run(const SensorInfo& sensor, const std::vector<float>& wbGains) {
    if (wbGains.size() != 3) throw std::runtime_error("DebayerPipeline: wbGains must be B, G, R");
    Impl& m = *impl_;
    const int w = width_;
    int rx = 0, ry = 0;
    redPosition(sensor.pattern, rx, ry);

    // Every stream starts after `start`, so the timing covers all of them.
    CUDA_CHECK(cudaEventRecord(m.start, m.streams[0]));
    for (int s = 1; s < m.strips; ++s) CUDA_CHECK(cudaStreamWaitEvent(m.streams[s], m.start, 0));

    // 1. queue every upload first, so each `uploaded` event is recorded before anyone waits on it.
    for (int s = 0; s < m.strips; ++s) {
        const int b = m.rowBegin[s], e = m.rowBegin[s + 1];
        CUDA_CHECK(cudaMemcpyAsync(m.dRaw + size_t(b) * w, hostIn_ + size_t(b) * w,
                                   size_t(e - b) * w * sizeof(uint16_t), cudaMemcpyHostToDevice,
                                   m.streams[s]));
        CUDA_CHECK(cudaEventRecord(m.uploaded[s], m.streams[s]));
    }

    // 2. per strip: wait for the neighbours' rows (halo), run the kernel, download right away.
    const dim3 block(TILE_CX, TILE_CY);
    for (int s = 0; s < m.strips; ++s) {
        const int b = m.rowBegin[s], e = m.rowBegin[s + 1];
        cudaStream_t st = m.streams[s];
        if (s > 0) CUDA_CHECK(cudaStreamWaitEvent(st, m.uploaded[s - 1], 0));
        if (s + 1 < m.strips) CUDA_CHECK(cudaStreamWaitEvent(st, m.uploaded[s + 1], 0));
        const dim3 grid(ceilDiv(w, 2 * TILE_CX), ceilDiv(e - b, 2 * TILE_CY));
        debayerTiledKernel<<<grid, block, 0, st>>>(m.dRaw, m.dBgr, w, height_, b, e, rx, ry,
                                                   sensor.black, sensor.white,
                                                   wbGains[0], wbGains[1], wbGains[2]);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(hostOut_ + size_t(b) * w * 3, m.dBgr + size_t(b) * w * 3,
                                   size_t(e - b) * w * 3, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaEventRecord(m.done[s], st));
    }

    // 3. join all streams into stream 0 and stop the clock.
    for (int s = 1; s < m.strips; ++s) CUDA_CHECK(cudaStreamWaitEvent(m.streams[0], m.done[s], 0));
    CUDA_CHECK(cudaEventRecord(m.stop, m.streams[0]));
    CUDA_CHECK(cudaEventSynchronize(m.stop));   // also catches errors from inside the kernels
    CUDA_CHECK(cudaGetLastError());
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, m.start, m.stop));
    return ms;
}
