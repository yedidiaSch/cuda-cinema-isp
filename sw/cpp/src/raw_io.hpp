// Loading raw Bayer frames and saving results. Plain C++ (OpenCV only for file formats).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

// One raw frame exactly as a real camera delivers it: 16-bit values, one channel,
// row-major, no padding. Pixel (x, y) is data[y * width + x].
struct RawFrame {
    int width = 0;
    int height = 0;
    std::vector<uint16_t> data;
    std::string name;   // file name, for logs
};

// Sensor / dataset constants. CRVD (Sony IMX385): GBRG, black 240, white 4095.
struct SensorInfo {
    float black = 240.f;
    float white = 4095.f;
    // Color of the top-left 2x2 cell, row by row: "GBRG", "RGGB", "GRBG", "BGGR".
    std::string pattern = "GBRG";
};

// Load one TIFF/PNG. Accepts float32 (CRVD) or uint16 (cameras), always returns uint16.
RawFrame loadRaw(const std::string& path);

// All *.tif / *.tiff / *.png in a folder, sorted by the number in the name (frame2 < frame10).
std::vector<std::string> listFrames(const std::string& folder);

// Save an interleaved 8-bit BGR image (width*height*3 bytes) as PNG.
void saveBGR8(const std::string& path, const std::vector<uint8_t>& bgr, int width, int height);

// Save the raw Bayer as a viewable gray PNG (black level removed, gamma applied).
void saveRawPreview(const std::string& path, const RawFrame& f, const SensorInfo& s);
