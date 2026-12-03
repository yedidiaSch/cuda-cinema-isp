// Your GPU ISP: raw Bayer (uint16) -> black level -> demosaic -> white balance -> gamma -> BGR 8-bit.
#pragma once
#include <cstdint>
#include <vector>

#include "raw_io.hpp"

struct DebayerTimings {
    float h2dMs = 0, kernelMs = 0, d2hMs = 0;   // fill these with GpuTimer
};

// Baseline (steps 2-7): simple and serial. Allocates per call, pageable copies, one stream.
// in       : one raw frame (host memory)
// wbGains  : white-balance gains in B, G, R order (computed by the caller from frame 0)
// bgrOut   : resized here to width*height*3, interleaved B,G,R bytes - same layout OpenCV uses
void debayerGPU(const RawFrame& in, const SensorInfo& sensor, const std::vector<float>& wbGains,
                std::vector<uint8_t>& bgrOut, DebayerTimings& timings);

// Optimized: the same result, built for a stream of frames of one size.
//   - device and host buffers are allocated ONCE, in the constructor;
//   - host buffers are PINNED (page-locked), so copies run at full PCIe speed via DMA;
//   - the frame is split into horizontal strips, each on its own CUDA stream, so the upload of
//     strip k+1, the kernel on strip k and the download of strip k-1 run at the same time;
//   - the kernel loads a tile (+1 pixel halo) into shared memory and does the black level once
//     per pixel, instead of reading 9 neighbours from global memory for every output pixel.
//
// Usage: write the raw frame into input() (a real camera would DMA straight into it), call run(),
// read the BGR result from output().
class DebayerPipeline {
public:
    DebayerPipeline(int width, int height, int strips = 4);
    ~DebayerPipeline();
    DebayerPipeline(const DebayerPipeline&) = delete;
    DebayerPipeline& operator=(const DebayerPipeline&) = delete;

    uint16_t* input() { return hostIn_; }                 // width*height raw values (pinned)
    const uint8_t* output() const { return hostOut_; }    // width*height*3 BGR bytes (pinned)

    // Process the frame in input(). Returns the GPU time from the first upload to the last
    // download (copies + kernels, overlapped), in ms.
    float run(const SensorInfo& sensor, const std::vector<float>& wbGains);

    int width() const { return width_; }
    int height() const { return height_; }

private:
    struct Impl;           // CUDA streams/events live in the .cu file
    Impl* impl_ = nullptr;
    int width_ = 0, height_ = 0;
    uint16_t* hostIn_ = nullptr;
    uint8_t* hostOut_ = nullptr;
};
