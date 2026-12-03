// Stage 2 harness: raw frames -> GPU cinema pipeline -> LogC3 frames + Rec.709 frames + the look LUT.
//
//   ./cinema <folder-or-file> [--out DIR] [--frames N] [--demosaic rcd|bilinear] [--exposure EV]
//            [--gray G] [--sat S] [--contrast C] [--lut file.cube] [--lut-size N]
//            [--nr off|low|medium] [--noise-gain G] [--noise-read R] [--add-noise SEED]
//
// --nr: temporal noise reduction on the raw (default low). --noise-gain/--noise-read: the
// sensor's noise model it uses (DN per electron, read noise in DN). --add-noise SEED: CRVD's
// frames are clean, so this simulates a noisy shot (same noise model) to see the NR work.
//
// Output in DIR:
//   log_<i>.png      16-bit, LogC3 / ARRI Wide Gamut 3: the "Film" recording (-> ProRes 422 HQ)
//   rec709_<i>.png   8-bit, the look applied: what the monitor / a baked-in recording shows
//   look.cube        the built-in look as a .cube LUT (load it in Resolve on log_*.png / the ProRes)
//
// Checks: the GPU's log output against the same math on the CPU (sampled pixels; for RCD the CPU
// runs the whole RCD on frame 0, so only frame 0 is checked), and the GPU's
// LUT output against the look computed directly (no LUT), which measures the LUT's interpolation.
// With NR on, every frame's NR result is also checked against the CPU (temporal_nr.hpp).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <string>

#include <opencv2/imgcodecs.hpp>

#include "cinema.hpp"
#include "eval.hpp"
#include "isp_device.cuh"
#include "rcd.cuh"
#include "raw_io.hpp"

namespace fs = std::filesystem;

static void save16(const std::string& path, const uint16_t* bgr, int w, int h) {
    cv::Mat m(h, w, CV_16UC3, const_cast<uint16_t*>(bgr));
    cv::imwrite(path, m);
}
static void save8(const std::string& path, const uint8_t* bgr, int w, int h) {
    cv::Mat m(h, w, CV_8UC3, const_cast<uint8_t*>(bgr));
    cv::imwrite(path, m);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <folder-or-file> [--out DIR] [--frames N] [--exposure EV] "
                             "[--demosaic rcd|bilinear] [--gray G] [--sat S] [--contrast C] [--lut file.cube] [--lut-size N]\n", argv[0]);
        return 2;
    }
    std::string input = argv[1], outDir = "out", lutPath;
    int maxFrames = 1 << 30, lutSize = 65;   // 33^3 errs up to 7/255 in the shadows; 65^3 <= 4
    float contrast = 1.4f;
    int noiseSeed = -1;
    CinemaSettings settings;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        const char* v = argv[i + 1];
        if (k == "--out") outDir = v;
        else if (k == "--frames") maxFrames = std::atoi(v);
        else if (k == "--exposure") settings.exposureEV = std::atof(v);
        else if (k == "--gray") settings.graySensor = std::atof(v);
        else if (k == "--sat") settings.saturation = std::atof(v);
        else if (k == "--contrast") contrast = std::atof(v);
        else if (k == "--lut") lutPath = v;
        else if (k == "--lut-size") lutSize = std::atoi(v);
        else if (k == "--noise-gain") settings.noise.gain = std::atof(v);
        else if (k == "--noise-read") settings.noise.read = std::atof(v);
        else if (k == "--add-noise") noiseSeed = std::atoi(v);
        else if (k == "--nr") {
            const std::string d = v;
            if (d == "off") settings.nr = NrStrength::Off;
            else if (d == "low") settings.nr = NrStrength::Low;
            else if (d == "medium") settings.nr = NrStrength::Medium;
            else { std::fprintf(stderr, "--nr: off, low or medium\n"); return 2; }
        }
        else if (k == "--demosaic") {
            const std::string d = v;
            if (d == "rcd") settings.demosaic = Demosaic::RCD;
            else if (d == "bilinear") settings.demosaic = Demosaic::Bilinear;
            else { std::fprintf(stderr, "--demosaic: rcd or bilinear\n"); return 2; }
        }
    }
    fs::create_directories(outDir);
    std::vector<std::string> files = fs::is_directory(input) ? listFrames(input)
                                                             : std::vector<std::string>{input};
    if (files.empty()) { std::fprintf(stderr, "no frames in %s\n", input.c_str()); return 1; }
    if (int(files.size()) > maxFrames) files.resize(maxFrames);

    const LookParams look = makeLook(contrast);
    const Lut3D lut = lutPath.empty() ? Lut3D::fromLook(look, lutSize) : Lut3D::loadCube(lutPath);
    if (lutPath.empty()) lut.saveCube(outDir + "/look.cube");

    std::printf("LogC3 check: 18%% gray -> %.4f (ARRI: 0.3910), decode back -> %.4f\n",
                logc3Encode(0.18f), logc3Decode(logc3Encode(0.18f)));

    SensorInfo sensor;
    std::unique_ptr<CinemaPipeline> pipe;
    double sumK = 0, sumAll = 0;
    int maxLogDiff = 0, maxDispDiff = 0;
    double sumDispDiff = 0;
    size_t nDisp = 0;
    const bool nrOn = settings.nr != NrStrength::Off;
    std::vector<uint16_t> nrCpu, nrPrev;   // CPU reference of the temporal NR
    int maxNrDiff = 0;
    std::mt19937 noiseRng(unsigned(noiseSeed < 0 ? 0 : noiseSeed));

    for (size_t i = 0; i < files.size(); ++i) {
        RawFrame f = loadRaw(files[i]);
        if (noiseSeed >= 0) f.data = addSensorNoise(f, sensor, settings.noise.gain, settings.noise.read, noiseRng);
        if (i == 0) {
            grayWorldWB(f, sensor, settings);   // locked for the whole shot, like a real camera
            std::printf("demosaic: %s\n", settings.demosaic == Demosaic::RCD ? "RCD" : "bilinear");
            const char* nrName[3] = {"off", "low", "medium"};
            std::printf("temporal NR: %s | noise model gain %.2f DN/e, read %.1f DN%s\n", nrName[int(settings.nr)],
                        settings.noise.gain, settings.noise.read,
                        noiseSeed >= 0 ? " | simulated noise added to the input" : "");
            std::printf("%zu frame(s), %dx%d %s | WB R %.3f G %.3f B %.3f | gray at %.3f of clip, "
                        "exposure %+.1f EV, sat %.2f, contrast %.2f | LUT %s (%d^3)\n",
                        files.size(), f.width, f.height, sensor.pattern.c_str(), settings.wbR,
                        settings.wbG, settings.wbB, settings.graySensor, settings.exposureEV,
                        settings.saturation, contrast, lutPath.empty() ? "built-in" : lutPath.c_str(),
                        lut.size);
            std::printf("color matrix: PLACEHOLDER (identity) until a ColorChecker calibration\n\n");
        }
        if (!pipe || pipe->width() != f.width || pipe->height() != f.height) {
            pipe = std::make_unique<CinemaPipeline>(f.width, f.height, lut);
            pipe->keepNrOutput(true);   // for the check below
            nrPrev.clear();
        }
        std::copy(f.data.begin(), f.data.end(), pipe->input());
        const CinemaTimings t = pipe->run(sensor, settings);
        std::printf("frame %zu  H2D %.3f ms  kernel %.3f ms (NR %.3f)  D2H %.3f ms\n", i, t.h2dMs, t.kernelMs,
                    t.nrMs, t.d2hMs);

        // ---- NR check, every frame: the GPU's NR output against the same function on the CPU.
        // Then the rest of the checks start from the GPU's NR output (each stage checked alone).
        const uint16_t* refRaw = f.data.data();
        float refBlack = sensor.black, refWhite = sensor.white;
        if (nrOn) {
            NrParams p;
            p.kMin = nrKMin(settings.nr);
            p.black = sensor.black;
            p.noise = settings.noise;
            nrCpu.resize(f.data.size());
            nrFrameCPU(f.data.data(), nrPrev.empty() ? nullptr : nrPrev.data(), nrCpu.data(), f.width, f.height, p);
            for (size_t k = 0; k < nrCpu.size(); ++k)
                maxNrDiff = std::max(maxNrDiff, std::abs(int(nrCpu[k]) - int(pipe->nrOutput()[k])));
            nrPrev.assign(pipe->nrOutput(), pipe->nrOutput() + nrCpu.size());   // follow the GPU's history
            refRaw = pipe->nrOutput();
            refBlack *= NR_FRAC;
            refWhite *= NR_FRAC;
        }
        if (i > 0) { sumK += t.kernelMs; sumAll += t.h2dMs + t.kernelMs + t.d2hMs; }

        char name[64];
        std::snprintf(name, sizeof(name), "/log_%03zu.png", i);
        save16(outDir + name, pipe->logOutput(), f.width, f.height);
        std::snprintf(name, sizeof(name), "/rec709_%03zu.png", i);
        save8(outDir + name, pipe->displayOutput(), f.width, f.height);

        // ---- checks on 20000 random pixels per frame (away from the 2-pixel border)
        const bool isRcd = settings.demosaic == Demosaic::RCD;
        if (isRcd && i > 0) continue;   // the CPU RCD reference is slow: frame 0 only
        const CinemaColor color = makeCinemaColor(settings);
        std::vector<float> rcdRef;
        if (isRcd) {
            const size_t N = size_t(f.width) * f.height;
            std::vector<float> planes(N * 7);
            rcdRef.resize(N * 3);
            int rx0 = 0, ry0 = 0;
            redPosition(sensor.pattern, rx0, ry0);
            const RcdBuffers rb{&planes[0], &planes[N], &planes[2 * N], &planes[3 * N], &planes[4 * N],
                                &planes[5 * N], &planes[6 * N], f.width, f.height, rx0, ry0};
            rcdDemosaicCPU(rb, refRaw, refBlack, refWhite, rcdRef.data());
        }
        int rx = 0, ry = 0;
        redPosition(sensor.pattern, rx, ry);
        const float scale = 1.f / (refWhite - refBlack);
        auto P = [&](int x, int y) { return px(refRaw, x, y, f.width, f.height, refBlack, scale); };
        std::mt19937 rng(1234 + unsigned(i));
        for (int s = 0; s < 20000; ++s) {
            const int x = 2 + int(rng() % unsigned(f.width - 4)), y = 2 + int(rng() % unsigned(f.height - 4));
            float lin[3];
            if (isRcd) {
                for (int c = 0; c < 3; ++c) lin[c] = rcdRef[(size_t(y) * f.width + x) * 3 + c];
            } else {
                unsigned r, g, b;
                demosaicPixel(P, x, y, x & 1, y & 1, rx, ry, r, g, b);
                lin[0] = r / 65535.f; lin[1] = g / 65535.f; lin[2] = b / 65535.f;
            }
            float logc[3];
            sensorToLogC(lin, color, logc);
            const size_t o = (size_t(y) * f.width + x) * 3;
            const uint16_t* L = pipe->logOutput() + o;
            const int ref16[3] = {int(logc[2] * 65535.f + 0.5f), int(logc[1] * 65535.f + 0.5f),
                                  int(logc[0] * 65535.f + 0.5f)};
            for (int c = 0; c < 3; ++c) maxLogDiff = std::max(maxLogDiff, std::abs(int(L[c]) - ref16[c]));

            // LUT accuracy: look computed directly from the GPU's own log values.
            const float gpuLog[3] = {L[2] / 65535.f, L[1] / 65535.f, L[0] / 65535.f};
            float disp[3];
            lookFilm(gpuLog, look, disp);
            const uint8_t* D = pipe->displayOutput() + o;
            for (int c = 0; c < 3; ++c) {
                const int ref = int(std::min(std::max(disp[2 - c], 0.f), 1.f) * 255.f + 0.5f);
                const int d = std::abs(int(D[c]) - ref);
                maxDispDiff = std::max(maxDispDiff, d);
                sumDispDiff += d;
                ++nDisp;
            }
        }
    }
    const size_t n = files.size() > 1 ? files.size() - 1 : 1;
    std::printf("\naverage (excluding warm-up frame): kernel %.3f ms, with copies %.3f ms\n", sumK / n, sumAll / n);
    // NR: float math on both sides; a fused multiply-add can round one step (1/16 DN) apart.
    const bool nrOk = maxNrDiff <= 1;
    if (nrOn) std::printf("check NR vs CPU (all frames): max diff %d / 16 DN   %s\n", maxNrDiff, nrOk ? "PASS" : "FAIL");
    std::printf("check log vs CPU: max diff %d / 65535   %s\n", maxLogDiff, maxLogDiff <= 2 ? "PASS" : "FAIL");
    // The LUT is an approximation (trilinear between grid points, 8-bit texture weights):
    // allow a few levels at the steepest part of the curve, but the average must stay tiny.
    const bool lutOk = maxDispDiff <= 4 && sumDispDiff / nDisp < 0.2;
    if (lutPath.empty())
        std::printf("check LUT vs direct look: max diff %d / 255, mean %.3f   %s\n", maxDispDiff,
                    sumDispDiff / nDisp, lutOk ? "PASS" : "FAIL");
    std::printf("images in %s/\n", outDir.c_str());
    return maxLogDiff <= 2 && nrOk && (!lutPath.empty() || lutOk) ? 0 : 1;
}
