// Color math for the cinema path: LogC3, ARRI Wide Gamut 3, the built-in film look.
// Every function here compiles for both the GPU (inside kernels) and the CPU (reference checks,
// building the 3D LUT), so both sides use exactly the same formulas.
//
// Signal flow (cinema.cu):
//   raw -> black level -> demosaic -> white balance -> highlight handling        (sensor-linear)
//       -> exposure + color matrix -> scene-linear ARRI Wide Gamut 3
//       -> LogC3 encode                                    = the "Film" / log recording (16-bit)
//       -> 3D LUT (look: LogC3 AWG3 -> Rec.709 display)    = the viewing / baked-in output
#pragma once
#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

// Row-major 3x3 matrix: out = M * in.
struct Mat3 {
    float m[9];
};

HD inline void mul3(const Mat3& M, const float in[3], float out[3]) {
    out[0] = M.m[0] * in[0] + M.m[1] * in[1] + M.m[2] * in[2];
    out[1] = M.m[3] * in[0] + M.m[4] * in[1] + M.m[5] * in[2];
    out[2] = M.m[6] * in[0] + M.m[7] * in[1] + M.m[8] * in[2];
}

// ------------------------------------------------------------------------- LogC3 (ARRI, EI 800)
// From ARRI's ALEXA LogC white paper. Input: scene-linear, where an 18% gray card = 0.18.
// LogC3(0.18) = 0.391. The curve encodes about 14 stops above the noise floor in 0..1.
namespace logc3 {
constexpr float cut = 0.010591f, a = 5.555556f, b = 0.052272f, c = 0.247190f, d = 0.385537f,
                e = 5.367655f, f = 0.092809f;
}

HD inline float logc3Encode(float x) {
    using namespace logc3;
    return x > cut ? c * log10f(a * x + b) + d : e * x + f;
}

HD inline float logc3Decode(float t) {
    using namespace logc3;
    return t > e * cut + f ? (powf(10.f, (t - d) / c) - b) / a : (t - f) / e;
}

// ------------------------------------------------------------------------- the built-in look
// A film-style display transform: LogC3 / AWG3 in, Rec.709 (BT.1886, gamma 2.4) display out.
//
// Tone curve, per channel, on scene-linear values (a "Michaelis-Menten" / Naka-Rushton curve):
//     y = 1 / (1 + k * (x / grayIn) ^ -contrast),   k = (1 - grayOut) / grayOut
// - x = grayIn maps exactly to grayOut (18% gray stays put);
// - toe: near black y ~ x^contrast (deep, soft blacks);
// - shoulder: y approaches 1 slowly and never clips hard (soft highlight roll-off).
// Per channel on purpose: bright saturated colors drift toward white, like film.
struct LookParams {
    float grayIn = 0.18f;    // scene-linear middle gray
    float grayOut = 0.16f;   // where middle gray lands on the display (linear; ~0.47 encoded)
    float contrast = 1.4f;   // slope through middle gray, in log-log
    Mat3 awg3ToRec709;       // filled by makeLook()
};

HD inline float filmTone(float x, const LookParams& p) {
    if (x <= 0.f) return 0.f;
    const float k = (1.f - p.grayOut) / p.grayOut;
    return 1.f / (1.f + k * powf(x / p.grayIn, -p.contrast));
}

// LogC3 AWG3 (0..1) -> Rec.709 display code values (0..1).
HD inline void lookFilm(const float logc[3], const LookParams& p, float out[3]) {
    float lin[3], rec[3];
    for (int i = 0; i < 3; ++i) lin[i] = logc3Decode(logc[i]);
    mul3(p.awg3ToRec709, lin, rec);
    for (int i = 0; i < 3; ++i) {
        const float y = filmTone(rec[i] > 0.f ? rec[i] : 0.f, p);   // out-of-gamut negatives -> 0
        out[i] = powf(y, 1.f / 2.4f);                                // BT.1886 display encoding
    }
}

// ------------------------------------------------------------------------- matrices (host)
// RGB -> CIE XYZ, both with a D65 white point.
// Rec.709 / sRGB primaries: ITU-R BT.709. ARRI Wide Gamut 3: ARRI LogC white paper.
inline Mat3 rec709ToXYZ() {
    return {{0.4124564f, 0.3575761f, 0.1804375f,
             0.2126729f, 0.7151522f, 0.0721750f,
             0.0193339f, 0.1191920f, 0.9503041f}};
}
inline Mat3 awg3ToXYZ() {
    return {{0.638008f, 0.214704f, 0.097744f,
             0.291954f, 0.823841f, -0.115795f,
             0.002798f, -0.067034f, 1.153294f}};
}

inline Mat3 matMul(const Mat3& A, const Mat3& B) {
    Mat3 C{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 3; ++k) C.m[r * 3 + c] += A.m[r * 3 + k] * B.m[k * 3 + c];
    return C;
}

inline Mat3 matInverse(const Mat3& A) {
    const float* m = A.m;
    const float det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                      m[2] * (m[3] * m[7] - m[4] * m[6]);
    const float s = 1.f / det;
    return {{(m[4] * m[8] - m[5] * m[7]) * s, (m[2] * m[7] - m[1] * m[8]) * s, (m[1] * m[5] - m[2] * m[4]) * s,
             (m[5] * m[6] - m[3] * m[8]) * s, (m[0] * m[8] - m[2] * m[6]) * s, (m[2] * m[3] - m[0] * m[5]) * s,
             (m[3] * m[7] - m[4] * m[6]) * s, (m[1] * m[6] - m[0] * m[7]) * s, (m[0] * m[4] - m[1] * m[3]) * s}};
}

inline Mat3 rec709ToAwg3() { return matMul(matInverse(awg3ToXYZ()), rec709ToXYZ()); }
inline Mat3 awg3ToRec709() { return matMul(matInverse(rec709ToXYZ()), awg3ToXYZ()); }

// Saturation around Rec.709 luma, in linear light: s = 1 keeps colors, s > 1 boosts them.
inline Mat3 saturationMatrix(float s) {
    const float r = 0.2126f, g = 0.7152f, b = 0.0722f;
    return {{r + (1 - r) * s, g * (1 - s), b * (1 - s),
             r * (1 - s), g + (1 - g) * s, b * (1 - s),
             r * (1 - s), g * (1 - s), b + (1 - b) * s}};
}

inline Mat3 identity3() { return {{1, 0, 0, 0, 1, 0, 0, 0, 1}}; }

inline LookParams makeLook(float contrast = 1.4f, float grayOut = 0.16f) {
    LookParams p;
    p.contrast = contrast;
    p.grayOut = grayOut;
    p.awg3ToRec709 = awg3ToRec709();
    return p;
}
