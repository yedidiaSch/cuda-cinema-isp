// Test harness: loads frames, runs the GPU ISP (baseline + step-8 pipeline), compares both with
// OpenCV, prints timings side by side, saves PNGs.
//
//   ./debayer <folder-or-file> [--out DIR] [--frames N] [--strips S] [--repeat R]
//
//   --strips S   streams/strips for the optimized pipeline (default 4)
//   --repeat R   time each frame R times and average (default 20), for steadier numbers
//
// Output in DIR:  raw_preview.png   the gray Bayer input (frame 0)
//                 ref_<i>.png       OpenCV reference (frame 0)
//                 gpu_<i>.png       optimized pipeline result
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>

#include "debayer.hpp"
#include "eval.hpp"
#include "raw_io.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <folder-or-file> [--out DIR] [--frames N] [--strips S] [--repeat R]\n",
                     argv[0]);
        return 2;
    }
    std::string input = argv[1], outDir = "out";
    int maxFrames = 1 << 30, strips = 4, repeat = 20;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k == "--out") outDir = argv[i + 1];
        else if (k == "--frames") maxFrames = std::atoi(argv[i + 1]);
        else if (k == "--strips") strips = std::max(1, std::atoi(argv[i + 1]));
        else if (k == "--repeat") repeat = std::max(1, std::atoi(argv[i + 1]));
    }
    fs::create_directories(outDir);

    std::vector<std::string> files = fs::is_directory(input) ? listFrames(input)
                                                             : std::vector<std::string>{input};
    if (files.empty()) { std::fprintf(stderr, "no frames in %s\n", input.c_str()); return 1; }
    if (int(files.size()) > maxFrames) files.resize(maxFrames);

    SensorInfo sensor;               // CRVD defaults: GBRG, black 240, white 4095
    std::vector<float> wb;           // filled from frame 0 by the reference, reused for every frame
    std::unique_ptr<DebayerPipeline> pipe;
    double sumBase = 0, sumOpt = 0, sumH2D = 0, sumK = 0, sumD2H = 0;
    double minPsnrBase = std::numeric_limits<double>::infinity(), minPsnrOpt = minPsnrBase;

    for (size_t i = 0; i < files.size(); ++i) {
        RawFrame f = loadRaw(files[i]);
        if (i == 0) {
            std::printf("%zu frame(s), %dx%d, pattern %s, pipeline: %d strips, %d repeats per frame\n\n",
                        files.size(), f.width, f.height, sensor.pattern.c_str(), strips, repeat);
            std::printf("%-12s  %-36s  %-30s\n", "", "baseline (H2D + kernel + D2H)",
                        "optimized (overlapped)");
            saveRawPreview(outDir + "/raw_preview.png", f, sensor);
        }
        if (!pipe || pipe->width() != f.width || pipe->height() != f.height)
            pipe = std::make_unique<DebayerPipeline>(f.width, f.height, strips);
        std::vector<uint8_t> ref = referenceISP(f, sensor, wb);

        // Baseline: allocation per call is not timed (only copies + kernel are).
        std::vector<uint8_t> base;
        DebayerTimings t, tSum;
        for (int r = 0; r < repeat; ++r) {
            debayerGPU(f, sensor, wb, base, t);
            tSum.h2dMs += t.h2dMs; tSum.kernelMs += t.kernelMs; tSum.d2hMs += t.d2hMs;
        }
        const double h2d = tSum.h2dMs / repeat, k = tSum.kernelMs / repeat, d2h = tSum.d2hMs / repeat;
        const double baseMs = h2d + k + d2h;

        // Optimized: the frame goes into the pinned input buffer first. A camera would DMA it
        // there directly, so this copy is not timed.
        std::copy(f.data.begin(), f.data.end(), pipe->input());
        double optMs = 0;
        for (int r = 0; r < repeat; ++r) optMs += pipe->run(sensor, wb);
        optMs /= repeat;
        std::vector<uint8_t> opt(pipe->output(), pipe->output() + size_t(f.width) * f.height * 3);

        const double pBase = psnr8(base, ref, f.width, f.height, 3);
        const double pOpt = psnr8(opt, ref, f.width, f.height, 3);
        std::printf("frame %-6zu  %5.3f + %5.3f + %5.3f = %6.3f ms     %6.3f ms  (x%.1f)   "
                    "PSNR %6.2f / %6.2f dB  maxdiff %3d\n",
                    i, h2d, k, d2h, baseMs, optMs, baseMs / optMs, pBase, pOpt, maxAbsDiff(opt, ref));
        if (i > 0) {   // frame 0 = warm-up
            sumBase += baseMs; sumOpt += optMs; sumH2D += h2d; sumK += k; sumD2H += d2h;
        }
        minPsnrBase = std::min(minPsnrBase, pBase);
        minPsnrOpt = std::min(minPsnrOpt, pOpt);

        std::string idx = std::to_string(i);
        saveBGR8(outDir + "/gpu_" + idx + ".png", opt, f.width, f.height);
        if (i == 0) saveBGR8(outDir + "/ref_" + idx + ".png", ref, f.width, f.height);
    }
    const size_t n = files.size() > 1 ? files.size() - 1 : 1;
    std::printf("\naverage (excluding warm-up frame):\n");
    std::printf("  baseline   %.3f ms  (H2D %.3f + kernel %.3f + D2H %.3f)\n",
                sumBase / n, sumH2D / n, sumK / n, sumD2H / n);
    std::printf("  optimized  %.3f ms  -> x%.2f faster, %.0f frames/s\n",
                sumOpt / n, sumBase / sumOpt, 1000.0 * n / sumOpt);
    const bool pass = minPsnrBase > 40 && minPsnrOpt > 40;
    std::printf("worst PSNR  baseline %.2f dB, optimized %.2f dB  ->  %s\n", minPsnrBase, minPsnrOpt,
                pass ? "PASS (both match OpenCV)" : "FAIL (target > 40 dB)");
    std::printf("images in %s/\n", outDir.c_str());
    return pass ? 0 : 1;
}
