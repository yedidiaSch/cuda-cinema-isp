// Device helpers shared by every GPU ISP stage (debayer.cu, cinema.cu): edge handling, black level,
// bilinear demosaic. One copy of this math, so every pipeline demosaics exactly the same way.
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>

// Inline helper usable on both GPU and CPU (CPU reference checks run the same code).
#define HD_INLINE __host__ __device__ __forceinline__

// Edge handling: reflect -1 -> 1 and n -> n-2, which keeps the Bayer parity.
__host__ __device__ __forceinline__ int reflect(int i, int n) {
    if (i < 0) return -i;
    if (i >= n) return 2 * n - 2 - i;
    return i;
}

// Black level + normalize + quantize to 16 bits, at a reflected position.
__host__ __device__ __forceinline__ unsigned px(const uint16_t* __restrict__ raw, int x, int y,
                                       int width, int height, float black, float scale) {
    float v = (float(raw[reflect(y, height) * width + reflect(x, width)]) - black) * scale;
    return unsigned(fminf(fmaxf(v, 0.f), 1.f) * 65535.f + 0.5f);
}

// Bilinear demosaic of one pixel. P(x, y) returns the black-level-corrected 16-bit value at a
// position (the caller decides where it comes from: global memory or a shared-memory tile).
// (dx, dy): parity of the pixel inside its 2x2 cell. (rx, ry): position of red in the cell;
// blue is at (1-rx, 1-ry), green elsewhere.
// Host + device, so CPU reference checks run the exact same code.
#pragma nv_exec_check_disable
template <class Fetch>
__host__ __device__ __forceinline__ void demosaicPixel(Fetch P, int x, int y, int dx, int dy, int rx, int ry,
                                              unsigned& r, unsigned& g, unsigned& b) {
    const unsigned c = P(x, y);
    const bool isR = (dx == rx && dy == ry);
    const bool isB = (dx == 1 - rx && dy == 1 - ry);
    if (isR || isB) {
        // Green: the 4 direct neighbours. Opposite color: the 4 diagonals.
        const unsigned cross = (P(x - 1, y) + P(x + 1, y) + P(x, y - 1) + P(x, y + 1) + 2) >> 2;
        const unsigned diag  = (P(x - 1, y - 1) + P(x + 1, y - 1) +
                                P(x - 1, y + 1) + P(x + 1, y + 1) + 2) >> 2;
        g = cross;
        r = isR ? c : diag;
        b = isR ? diag : c;
    } else {
        // Green pixel: the left/right pair has one color, the up/down pair the other.
        const unsigned horiz = (P(x - 1, y) + P(x + 1, y) + 1) >> 1;
        const unsigned vert  = (P(x, y - 1) + P(x, y + 1) + 1) >> 1;
        const bool redRow = (dy == ry);
        g = c;
        r = redRow ? horiz : vert;
        b = redRow ? vert : horiz;
    }
}

// Shared-memory tiles: a block of 32x8 threads handles 32x8 Bayer cells = a 64x16 pixel tile,
// loaded with a 1-pixel halo.
constexpr int TILE_CX = 32, TILE_CY = 8;                 // cells per block = threads per block
constexpr int TILE_W = 2 * TILE_CX + 2;                  // pixels incl. halo
constexpr int TILE_H = 2 * TILE_CY + 2;

// Cooperative load of one tile + 1-pixel halo into shared memory, black level applied once per
// pixel. (x0, y0) = top-left pixel of the tile (even). Consecutive threads read consecutive x
// (coalesced). Ends with __syncthreads(), so the tile is ready to read when it returns.
__device__ __forceinline__ void loadBayerTile(unsigned short (*tile)[TILE_W],
                                              const uint16_t* __restrict__ raw, int x0, int y0,
                                              int width, int height, float black, float scale) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    for (int k = tid; k < TILE_W * TILE_H; k += blockDim.x * blockDim.y) {
        const int ty = k / TILE_W, tx = k % TILE_W;
        const int gx = min(x0 - 1 + tx, width);          // past the edge: any valid pixel, unused
        const int gy = min(y0 - 1 + ty, height);
        tile[ty][tx] = (unsigned short)px(raw, gx, gy, width, height, black, scale);
    }
    __syncthreads();
}

// (rx, ry): position of the red pixel inside the 2x2 Bayer cell, from the sensor's pattern name.
inline void redPosition(const std::string& pattern, int& rx, int& ry) {
    if (pattern == "RGGB") { rx = 0; ry = 0; return; }
    if (pattern == "GRBG") { rx = 1; ry = 0; return; }
    if (pattern == "GBRG") { rx = 0; ry = 1; return; }
    if (pattern == "BGGR") { rx = 1; ry = 1; return; }
    throw std::runtime_error("unknown Bayer pattern " + pattern);
}

