// Reference implementation + quality metrics, so you can CHECK your GPU result.
#pragma once
#include <cstdint>
#include <random>
#include <vector>

#include "raw_io.hpp"

// OpenCV's bilinear demosaic + the same simple ISP (black level, gray-world WB, gamma 2.2).
// Output: interleaved BGR 8-bit. This is the "known good" answer to compare against.
// wbGains (B, G, R): pass empty to compute gray-world from this frame; filled on return.
std::vector<uint8_t> referenceISP(const RawFrame& f, const SensorInfo& s, std::vector<float>& wbGains);

// PSNR in dB between two 8-bit images of the same size; ignores `crop` pixels at each border
// (edge handling legitimately differs between implementations).  >40 dB = practically identical.
double psnr8(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
             int width, int height, int channels, int crop = 2);

// Largest absolute per-value difference (finds single-pixel bugs PSNR hides).
int maxAbsDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b);

// Simulated sensor noise on a clean raw frame: Poisson shot noise + Gaussian read noise, the
// standard raw noise model (variance = gain * signal + read^2, in DN). CRVD's ground truth is
// clean, so this is how the denoiser is tested with a known right answer.
std::vector<uint16_t> addSensorNoise(const RawFrame& f, const SensorInfo& s, float gainDNperE,
                                     float readDN, std::mt19937& rng);
