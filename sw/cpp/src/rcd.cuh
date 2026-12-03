// SPDX-License-Identifier: GPL-3.0-or-later
//
// RCD demosaic (Ratio Corrected Demosaicing) for CUDA and CPU, following the structure of the v2.3
// implementation in RawTherapee / darktable. Modified 2026: rewritten as per-pixel GPU passes.
//   Original algorithm and code: Copyright (c) 2017-2020 Luis Sanz Rodríguez, Ingo Weyrich
//   https://github.com/LuisSR/RCD-Demosaicing (GPL-3.0)
//
// Why RCD for video: it never makes a hard "horizontal OR vertical" choice per pixel (AHD does).
// It blends both directions with a continuous weight, so frame-to-frame noise moves the result a
// little instead of flipping it: no flicker, no maze patterns.
//
// Passes (each one a kernel on the GPU, a loop on the CPU; every pixel reads only earlier passes):
//   1. cfa    : raw -> black level -> 0..1
//   2. stats  : vh  = vertical vs horizontal strength   (from squared high-pass filters)
//               lpf = low-pass of the cfa               (for the ratio-corrected green estimate)
//               pq  = diagonal P (NW-SE) vs Q (NE-SW) strength
//   3. green  : G at R/B pixels: N/S/E/W estimates, gradient-weighted, blended by vh
//   4. rb     : B at R pixels and R at B pixels: diagonal color differences, blended by pq
//   5. final  : R and B at G pixels: cardinal color differences, blended by vh
// Edges: every read goes through reflect(), which keeps the Bayer parity, so no special border code.
#pragma once
#include <cmath>
#include <cstdint>

#include "isp_device.cuh"

struct RcdBuffers {
    float *cfa, *vh, *lpf, *pq, *green, *red, *blue;   // width*height floats each
    int width, height, rx, ry;                          // (rx, ry): red position in the 2x2 cell
};

namespace rcd {
constexpr float eps = 1e-5f, epssq = 1e-10f;

HD_INLINE int colorAt(const RcdBuffers& b, int x, int y) {   // 0 = R, 1 = G, 2 = B
    const int dx = x & 1, dy = y & 1;
    return (dx == b.rx && dy == b.ry) ? 0 : (dx == 1 - b.rx && dy == 1 - b.ry) ? 2 : 1;
}
HD_INLINE float at(const float* buf, const RcdBuffers& b, int x, int y) {
    return buf[reflect(y, b.height) * b.width + reflect(x, b.width)];
}
HD_INLINE float sq(float v) { return v * v; }
HD_INLINE float intp(float a, float b, float c) { return a * (b - c) + c; }   // a*b + (1-a)*c

// Use the neighbourhood's direction when it is more decisive than the pixel's own.
HD_INLINE float refine(float central, float neighbourhood) {
    return fabsf(0.5f - central) < fabsf(0.5f - neighbourhood) ? neighbourhood : central;
}

// ---- pass 1
HD_INLINE void passCfa(const RcdBuffers& b, const uint16_t* raw, int x, int y, float black, float scale) {
    b.cfa[y * b.width + x] = px(raw, x, y, b.width, b.height, black, scale) * (1.f / 65535.f);
}

// ---- pass 2
HD_INLINE float hpfV(const RcdBuffers& b, int x, int y) {
    const float* C = b.cfa;
    return sq((at(C, b, x, y - 3) - at(C, b, x, y - 1) - at(C, b, x, y + 1) + at(C, b, x, y + 3)) -
              3.f * (at(C, b, x, y - 2) + at(C, b, x, y + 2)) + 6.f * at(C, b, x, y));
}
HD_INLINE float hpfH(const RcdBuffers& b, int x, int y) {
    const float* C = b.cfa;
    return sq((at(C, b, x - 3, y) - at(C, b, x - 1, y) - at(C, b, x + 1, y) + at(C, b, x + 3, y)) -
              3.f * (at(C, b, x - 2, y) + at(C, b, x + 2, y)) + 6.f * at(C, b, x, y));
}
HD_INLINE float hpfP(const RcdBuffers& b, int x, int y) {   // NW-SE diagonal
    const float* C = b.cfa;
    return sq((at(C, b, x - 3, y - 3) - at(C, b, x - 1, y - 1) - at(C, b, x + 1, y + 1) + at(C, b, x + 3, y + 3)) -
              3.f * (at(C, b, x - 2, y - 2) + at(C, b, x + 2, y + 2)) + 6.f * at(C, b, x, y));
}
HD_INLINE float hpfQ(const RcdBuffers& b, int x, int y) {   // NE-SW diagonal
    const float* C = b.cfa;
    return sq((at(C, b, x + 3, y - 3) - at(C, b, x + 1, y - 1) - at(C, b, x - 1, y + 1) + at(C, b, x - 3, y + 3)) -
              3.f * (at(C, b, x + 2, y - 2) + at(C, b, x - 2, y + 2)) + 6.f * at(C, b, x, y));
}

HD_INLINE void passStats(const RcdBuffers& b, int x, int y) {
    const float* C = b.cfa;
    const int i = y * b.width + x;
    const float V = fmaxf(epssq, hpfV(b, x, y - 1) + hpfV(b, x, y) + hpfV(b, x, y + 1));
    const float H = fmaxf(epssq, hpfH(b, x - 1, y) + hpfH(b, x, y) + hpfH(b, x + 1, y));
    b.vh[i] = V / (V + H);
    b.lpf[i] = at(C, b, x, y) +
               0.5f * (at(C, b, x, y - 1) + at(C, b, x, y + 1) + at(C, b, x - 1, y) + at(C, b, x + 1, y)) +
               0.25f * (at(C, b, x - 1, y - 1) + at(C, b, x + 1, y - 1) + at(C, b, x - 1, y + 1) + at(C, b, x + 1, y + 1));
    const float P = fmaxf(epssq, hpfP(b, x - 1, y - 1) + hpfP(b, x, y) + hpfP(b, x + 1, y + 1));
    const float Q = fmaxf(epssq, hpfQ(b, x + 1, y - 1) + hpfQ(b, x, y) + hpfQ(b, x - 1, y + 1));
    b.pq[i] = P / (P + Q);
}

HD_INLINE float vhDisc(const RcdBuffers& b, int x, int y) {
    const float* D = b.vh;
    return refine(at(D, b, x, y), 0.25f * (at(D, b, x - 1, y - 1) + at(D, b, x + 1, y - 1) +
                                           at(D, b, x - 1, y + 1) + at(D, b, x + 1, y + 1)));
}

// ---- pass 3: green everywhere
HD_INLINE void passGreen(const RcdBuffers& b, int x, int y) {
    const int i = y * b.width + x;
    const float* C = b.cfa;
    const float* L = b.lpf;
    if (colorAt(b, x, y) == 1) { b.green[i] = C[i]; return; }
    const float c0 = C[i], l0 = L[i];
    const float N_Grad = eps + fabsf(at(C, b, x, y - 1) - at(C, b, x, y + 1)) + fabsf(c0 - at(C, b, x, y - 2)) +
                         fabsf(at(C, b, x, y - 1) - at(C, b, x, y - 3)) + fabsf(at(C, b, x, y - 2) - at(C, b, x, y - 4));
    const float S_Grad = eps + fabsf(at(C, b, x, y - 1) - at(C, b, x, y + 1)) + fabsf(c0 - at(C, b, x, y + 2)) +
                         fabsf(at(C, b, x, y + 1) - at(C, b, x, y + 3)) + fabsf(at(C, b, x, y + 2) - at(C, b, x, y + 4));
    const float W_Grad = eps + fabsf(at(C, b, x - 1, y) - at(C, b, x + 1, y)) + fabsf(c0 - at(C, b, x - 2, y)) +
                         fabsf(at(C, b, x - 1, y) - at(C, b, x - 3, y)) + fabsf(at(C, b, x - 2, y) - at(C, b, x - 4, y));
    const float E_Grad = eps + fabsf(at(C, b, x - 1, y) - at(C, b, x + 1, y)) + fabsf(c0 - at(C, b, x + 2, y)) +
                         fabsf(at(C, b, x + 1, y) - at(C, b, x + 3, y)) + fabsf(at(C, b, x + 2, y) - at(C, b, x + 4, y));
    // Ratio-corrected estimates: the neighbour green, scaled by how the low-pass changes.
    const float N_Est = at(C, b, x, y - 1) * 2.f * l0 / (eps + l0 + at(L, b, x, y - 2));
    const float S_Est = at(C, b, x, y + 1) * 2.f * l0 / (eps + l0 + at(L, b, x, y + 2));
    const float W_Est = at(C, b, x - 1, y) * 2.f * l0 / (eps + l0 + at(L, b, x - 2, y));
    const float E_Est = at(C, b, x + 1, y) * 2.f * l0 / (eps + l0 + at(L, b, x + 2, y));
    const float V_Est = (S_Grad * N_Est + N_Grad * S_Est) / (N_Grad + S_Grad);
    const float H_Est = (W_Grad * E_Est + E_Grad * W_Est) / (E_Grad + W_Grad);
    b.green[i] = fminf(fmaxf(intp(vhDisc(b, x, y), H_Est, V_Est), 0.f), 1.f);
}

// ---- pass 4: the opposite color at R and B pixels
HD_INLINE void passRB(const RcdBuffers& b, int x, int y) {
    const int i = y * b.width + x;
    const int col = colorAt(b, x, y);
    if (col == 1) return;
    const float* C = b.cfa;     // at R/B pixels the diagonal neighbours carry the opposite color
    const float* G = b.green;
    const float g0 = G[i];
    const float NW_Grad = eps + fabsf(at(C, b, x - 1, y - 1) - at(C, b, x + 1, y + 1)) +
                          fabsf(at(C, b, x - 1, y - 1) - at(C, b, x - 3, y - 3)) + fabsf(g0 - at(G, b, x - 2, y - 2));
    const float NE_Grad = eps + fabsf(at(C, b, x + 1, y - 1) - at(C, b, x - 1, y + 1)) +
                          fabsf(at(C, b, x + 1, y - 1) - at(C, b, x + 3, y - 3)) + fabsf(g0 - at(G, b, x + 2, y - 2));
    const float SW_Grad = eps + fabsf(at(C, b, x - 1, y + 1) - at(C, b, x + 1, y - 1)) +
                          fabsf(at(C, b, x - 1, y + 1) - at(C, b, x - 3, y + 3)) + fabsf(g0 - at(G, b, x - 2, y + 2));
    const float SE_Grad = eps + fabsf(at(C, b, x + 1, y + 1) - at(C, b, x - 1, y - 1)) +
                          fabsf(at(C, b, x + 1, y + 1) - at(C, b, x + 3, y + 3)) + fabsf(g0 - at(G, b, x + 2, y + 2));
    const float NW_Est = at(C, b, x - 1, y - 1) - at(G, b, x - 1, y - 1);
    const float NE_Est = at(C, b, x + 1, y - 1) - at(G, b, x + 1, y - 1);
    const float SW_Est = at(C, b, x - 1, y + 1) - at(G, b, x - 1, y + 1);
    const float SE_Est = at(C, b, x + 1, y + 1) - at(G, b, x + 1, y + 1);
    const float P_Est = (NW_Grad * SE_Est + SE_Grad * NW_Est) / (NW_Grad + SE_Grad);
    const float Q_Est = (NE_Grad * SW_Est + SW_Grad * NE_Est) / (NE_Grad + SW_Grad);
    const float* D = b.pq;
    const float disc = refine(D[i], 0.25f * (at(D, b, x - 1, y - 1) + at(D, b, x + 1, y - 1) +
                                             at(D, b, x - 1, y + 1) + at(D, b, x + 1, y + 1)));
    const float v = fminf(fmaxf(g0 + intp(disc, Q_Est, P_Est), 0.f), 1.f);
    if (col == 0) { b.red[i] = C[i]; b.blue[i] = v; }
    else          { b.blue[i] = C[i]; b.red[i] = v; }
}

// ---- pass 5: R and B at G pixels, then the finished sensor-linear RGB (0..1) of any pixel
HD_INLINE float rbAtGreen(const RcdBuffers& b, const float* Cc, int x, int y, float g0, float disc) {
    const float* G = b.green;
    const float N1 = eps + fabsf(g0 - at(G, b, x, y - 2)), S1 = eps + fabsf(g0 - at(G, b, x, y + 2));
    const float W1 = eps + fabsf(g0 - at(G, b, x - 2, y)), E1 = eps + fabsf(g0 - at(G, b, x + 2, y));
    const float N_Grad = N1 + fabsf(at(Cc, b, x, y - 1) - at(Cc, b, x, y + 1)) + fabsf(at(Cc, b, x, y - 1) - at(Cc, b, x, y - 3));
    const float S_Grad = S1 + fabsf(at(Cc, b, x, y + 1) - at(Cc, b, x, y - 1)) + fabsf(at(Cc, b, x, y + 1) - at(Cc, b, x, y + 3));
    const float W_Grad = W1 + fabsf(at(Cc, b, x - 1, y) - at(Cc, b, x + 1, y)) + fabsf(at(Cc, b, x - 1, y) - at(Cc, b, x - 3, y));
    const float E_Grad = E1 + fabsf(at(Cc, b, x + 1, y) - at(Cc, b, x - 1, y)) + fabsf(at(Cc, b, x + 1, y) - at(Cc, b, x + 3, y));
    const float N_Est = at(Cc, b, x, y - 1) - at(G, b, x, y - 1);
    const float S_Est = at(Cc, b, x, y + 1) - at(G, b, x, y + 1);
    const float W_Est = at(Cc, b, x - 1, y) - at(G, b, x - 1, y);
    const float E_Est = at(Cc, b, x + 1, y) - at(G, b, x + 1, y);
    const float V_Est = (N_Grad * S_Est + S_Grad * N_Est) / (N_Grad + S_Grad);
    const float H_Est = (E_Grad * W_Est + W_Grad * E_Est) / (E_Grad + W_Grad);
    return fminf(fmaxf(g0 + intp(disc, H_Est, V_Est), 0.f), 1.f);
}

HD_INLINE void finalRGB(const RcdBuffers& b, int x, int y, float rgb[3]) {
    const int i = y * b.width + x;
    rgb[1] = b.green[i];
    if (colorAt(b, x, y) != 1) { rgb[0] = b.red[i]; rgb[2] = b.blue[i]; return; }
    const float disc = vhDisc(b, x, y);
    rgb[0] = rbAtGreen(b, b.red, x, y, rgb[1], disc);    // reads red/blue only at R/B pixels
    rgb[2] = rbAtGreen(b, b.blue, x, y, rgb[1], disc);
}
}  // namespace rcd

// CPU reference: the whole RCD on one frame, the same functions in the same order as the GPU.
// rgbOut: width*height*3 floats, R,G,B, sensor-linear 0..1. b must point to allocated host buffers.
inline void rcdDemosaicCPU(const RcdBuffers& b, const uint16_t* raw, float black, float white, float* rgbOut) {
    const float scale = 1.f / (white - black);
    for (int y = 0; y < b.height; ++y) for (int x = 0; x < b.width; ++x) rcd::passCfa(b, raw, x, y, black, scale);
    for (int y = 0; y < b.height; ++y) for (int x = 0; x < b.width; ++x) rcd::passStats(b, x, y);
    for (int y = 0; y < b.height; ++y) for (int x = 0; x < b.width; ++x) rcd::passGreen(b, x, y);
    for (int y = 0; y < b.height; ++y) for (int x = 0; x < b.width; ++x) rcd::passRB(b, x, y);
    for (int y = 0; y < b.height; ++y)
        for (int x = 0; x < b.width; ++x) rcd::finalRGB(b, x, y, rgbOut + (size_t(y) * b.width + x) * 3);
}
