// Stage 3: temporal noise reduction in the raw (Bayer) domain, before demosaic.
//
// Used only for the ProRes (log / Rec.709) recording. CinemaDNG gets the untouched sensor data,
// the way ARRIRAW does: all noise reduction is left to post.
//
// A motion-adaptive recursive filter, one pixel at a time:
//
//     out = prev + k * (cur - prev)        prev = the previous OUTPUT frame (the "accumulator")
//
// k = kMin where nothing moves (static: noise averages out over frames) and rises to 1 where
// the difference cur - prev is larger than the noise can explain (motion: take the new frame,
// so no ghost trails). Static texture is never blurred, because the filter never mixes
// neighbouring pixels: it only averages a pixel with itself over time. That keeps fine detail
// and a fine grain, which is the cinematic look (no plastic, smeared skin).
//
// Motion is decided by two tests, both measured against the sensor's noise model
// (variance = gain * signal + read^2, in DN):
//   - local:  the mean of (cur - prev) over the 3x3 same-color neighbours (a 5x5 window).
//             Nine samples average the noise down 3x, so it catches low-contrast motion.
//   - pixel:  |cur - prev| at the pixel itself, with a higher threshold. Catches thin
//             details (a wire, an edge) moving, which the 3x3 mean dilutes.
// k follows whichever test is more sure there is motion.
//
// Steady state: a recursive filter with constant k leaves k / (2 - k) of the noise variance.
//   low    kMin 0.5   -> noise std x0.58   (fine grain stays, the default)
//   medium kMin 0.33  -> noise std x0.45
//
// FPGA mapping: a 5-line window on the current frame, the previous output read from DDR at
// the same position (one 16-bit read + one write per pixel per frame). The math is adds, a
// multiply, and one 1/sigma lookup indexed by signal level (sigma depends only on signal), so
// no sqrt or division per pixel once it is fixed-point.
//
// Data format: the output is a raw Bayer frame again, same pattern and black level, with 4
// extra fraction bits (value = DN * 16), stored as uint16. Averaging creates sub-DN precision,
// and dropping it would put back quantization noise in the shadows.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define NR_HD __host__ __device__ __forceinline__
#else
#define NR_HD inline
#include <cmath>
#endif

enum class NrStrength { Off, Low, Medium };

constexpr int NR_FRAC = 16;   // fixed-point scale of the output: DN * 16

// Sensor noise model, in DN of the 12-bit raw: variance = gain * (value - black) + read^2.
// Comes from calibration (stage 5: dark frames + flat fields per gain setting).
struct NoiseModel {
    float gain = 0.8f;    // DN per electron (rises with the analog gain / ISO)
    float read = 3.0f;    // read noise, DN
};

struct NrParams {
    float kMin = 0.5f;                     // blend at rest (see the table above)
    float black = 240.f;                   // in DN
    NoiseModel noise;
    // Motion ramps, in noise sigmas: below lo = static, above hi = motion (smoothstep between).
    float localLo = 1.5f, localHi = 3.5f;  // 3x3 mean test
    float pixLo = 3.0f, pixHi = 5.0f;      // single-pixel test
};

NR_HD float nrKMin(NrStrength s) { return s == NrStrength::Medium ? 0.33f : s == NrStrength::Low ? 0.5f : 1.f; }

NR_HD float nrRamp(float z, float lo, float hi) {
    float t = (z - lo) / (hi - lo);
    t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
    return t * t * (3.f - 2.f * t);
}

NR_HD int nrReflect(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i); }

// One output pixel. cur: this frame's raw (DN). prev: previous output (DN * 16), or nullptr for
// the first frame of a shot (output = input, nothing to average with yet).
NR_HD uint16_t nrPixel(const uint16_t* cur, const uint16_t* prev, int x, int y, int width, int height,
                       const NrParams& p) {
    const size_t i = size_t(y) * width + x;
    const float c = float(cur[i]);
    if (!prev) return uint16_t(c * NR_FRAC);
    const float pv = float(prev[i]) * (1.f / NR_FRAC);

    // Same-color 3x3 neighbourhood: offsets -2, 0, +2 (reflected at the borders keeps the color).
    float sumDiff = 0.f, sumSig = 0.f;
    for (int dy = -2; dy <= 2; dy += 2) {
        const int yy = nrReflect(y + dy, height);
        for (int dx = -2; dx <= 2; dx += 2) {
            const size_t j = size_t(yy) * width + nrReflect(x + dx, width);
            const float cj = float(cur[j]), pj = float(prev[j]) * (1.f / NR_FRAC);
            sumDiff += cj - pj;
            sumSig += cj + pj;
        }
    }
    const float signal = fmaxf(sumSig * (1.f / 18.f) - p.black, 0.f);
    const float var = p.noise.gain * signal + p.noise.read * p.noise.read;
    // cur - prev: the new frame's noise plus the accumulator's (k / (2 - k) of it at rest).
    const float varDiff = var * (1.f + p.kMin / (2.f - p.kMin));
    const float invSigma = 1.f / sqrtf(varDiff);          // FPGA: a LUT indexed by signal

    const float zLocal = fabsf(sumDiff) * (1.f / 9.f) * invSigma * 3.f;   // mean of 9: sigma / 3
    const float zPix = fabsf(c - pv) * invSigma;
    const float motion = fmaxf(nrRamp(zLocal, p.localLo, p.localHi), nrRamp(zPix, p.pixLo, p.pixHi));
    const float k = p.kMin + (1.f - p.kMin) * motion;

    const float out = (pv + k * (c - pv)) * NR_FRAC + 0.5f;
    return uint16_t(fminf(fmaxf(out, 0.f), 65535.f));
}

// Whole frame on the CPU: the reference the GPU kernel is checked against.
inline void nrFrameCPU(const uint16_t* cur, const uint16_t* prev, uint16_t* out, int width, int height,
                       const NrParams& p) {
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) out[size_t(y) * width + x] = nrPixel(cur, prev, x, y, width, height, p);
}
