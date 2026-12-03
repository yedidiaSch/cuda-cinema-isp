// Stage 2: the cinema color path on the GPU.
//
//   raw Bayer -> temporal NR (ProRes only) -> demosaic (RCD or bilinear) -> white balance -> highlight handling -> exposure + color matrix
//             -> LogC3 / ARRI Wide Gamut 3 (16-bit)   = log recording, for ProRes "Film" mode
//             -> 3D LUT (look)  -> Rec.709 8-bit      = monitoring / baked-in output
//
// See color.hpp for the formulas.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "color.hpp"
#include "raw_io.hpp"
#include "temporal_nr.hpp"

enum class Demosaic { Bilinear, RCD };

// Per-shot camera settings. In a real camera these are set once per shot (exposure and white
// balance locked), not per frame.
struct CinemaSettings {
    Demosaic demosaic = Demosaic::RCD;       // RCD: clean, stable in video (see rcd.cuh)
    // Temporal noise reduction on the raw, before demosaic (temporal_nr.hpp). For the ProRes
    // recording only: CinemaDNG takes the raw from before this step, untouched.
    NrStrength nr = NrStrength::Low;
    NoiseModel noise;                        // PLACEHOLDER until calibration (stage 5)
    float wbR = 1.f, wbG = 1.f, wbB = 1.f;   // white-balance gains, sensor-linear (G = 1)
    // Exposure index: which sensor level (0..1 of clip, after white balance) is 18% gray.
    // 0.088 = middle gray 3.5 stops below clip. Lower = more highlight room, darker image.
    float graySensor = 0.088f;
    float exposureEV = 0.f;                  // extra exposure, in stops (+1 = twice as bright)
    float saturation = 1.f;                  // in linear Rec.709, before the log encoding
    float highlightKnee = 0.85f;             // above this (of clip), colors fade to neutral
    Mat3 cameraToRec709 = identity3();       // PLACEHOLDER until a ColorChecker calibration
};

// Gray-world white balance from the raw Bayer statistics: gains that make the average of each
// color equal to the average green. (An FPGA would compute these sums while the frame streams in.)
void grayWorldWB(const RawFrame& f, const SensorInfo& sensor, CinemaSettings& s);

// A 3D LUT, as in .cube files: size^3 RGB entries, R changes fastest, then G, then B.
// Input domain 0..1 (LogC3 values), output 0..1 (display code values).
struct Lut3D {
    int size = 0;
    std::string title;
    std::vector<float> rgb;   // size^3 * 3

    static Lut3D fromLook(const LookParams& look, int size = 33, const std::string& title = "film look");
    static Lut3D loadCube(const std::string& path);
    void saveCube(const std::string& path) const;
};

struct CinemaTimings {
    float h2dMs = 0, kernelMs = 0, d2hMs = 0;   // kernelMs includes nrMs
    float nrMs = 0;
};

// One GPU pipeline for frames of one size: buffers allocated once, pinned host memory.
class CinemaPipeline {
public:
    CinemaPipeline(int width, int height, const Lut3D& lut);
    ~CinemaPipeline();
    CinemaPipeline(const CinemaPipeline&) = delete;
    CinemaPipeline& operator=(const CinemaPipeline&) = delete;

    uint16_t* input() { return hostIn_; }                      // width*height raw values (pinned)
    const uint16_t* logOutput() const { return hostLog_; }     // width*height*3, B,G,R, LogC3 * 65535
    const uint8_t* displayOutput() const { return hostDisp_; } // width*height*3, B,G,R, Rec.709 8-bit

    // One frame. With NR on, frames are a sequence: each run uses the previous frame's result.
    CinemaTimings run(const SensorInfo& sensor, const CinemaSettings& settings);

    // Start a new shot: the next frame has no history (call it on a cut, or a change of exposure,
    // white balance or gain, where the previous frames no longer match).
    void resetTemporal();

    // Debug / tests: also copy the NR result (raw, DN * 16) back each frame. Off by default.
    void keepNrOutput(bool on) { keepNr_ = on; }
    const uint16_t* nrOutput() const { return hostNr_; }

    int width() const { return width_; }
    int height() const { return height_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int width_ = 0, height_ = 0;
    uint16_t* hostIn_ = nullptr;
    uint16_t* hostLog_ = nullptr;
    uint8_t* hostDisp_ = nullptr;
    uint16_t* hostNr_ = nullptr;
    bool keepNr_ = false;
};

// Everything the kernel needs per pixel after demosaic, precomputed on the host.
struct CinemaColor {
    float wb[3];          // R, G, B gains
    float knee;           // highlight knee
    Mat3 sensorToAwg3;    // exposure * (Rec.709 -> AWG3) * saturation * (camera -> Rec.709)
};
CinemaColor makeCinemaColor(const CinemaSettings& s);

// Sensor-linear RGB (0..1, after demosaic) -> LogC3 AWG3 (0..1). Host + device: the kernel and the
// CPU reference check run this same function.
HD inline void sensorToLogC(const float in[3], const CinemaColor& c, float logc[3]) {
    float v[3];
    float m = 0.f;
    for (int i = 0; i < 3; ++i) {
        v[i] = fminf(in[i] * c.wb[i], 1.f);     // white balance; clip at green's saturation level
        m = fmaxf(m, v[i]);
    }
    // Highlights: as the brightest channel nears clipping, fade toward neutral. Otherwise a
    // half-clipped highlight turns magenta/cyan (one channel stops, the others keep rising).
    if (m > c.knee) {
        float t = (m - c.knee) / (1.f - c.knee);
        t = t * t * (3.f - 2.f * t);           // smoothstep
        for (int i = 0; i < 3; ++i) v[i] += (m - v[i]) * t;
    }
    float awg[3];
    mul3(c.sensorToAwg3, v, awg);
    for (int i = 0; i < 3; ++i) logc[i] = fminf(fmaxf(logc3Encode(awg[i]), 0.f), 1.f);
}
