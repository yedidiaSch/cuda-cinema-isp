// Stage 3 check, CPU only: does the temporal NR remove noise without ghosting?
//
//   ./nr_eval <scene-folder> [<scene-folder> ...] [--gain G] [--read R] [--seed S]
//             [--synthetic static|pan] [--frames N] [--dump DIR]
//
// --dump DIR writes the last frame of the first scene as 16-bit PNGs (DN * 16): clean, noisy, low,
// medium. For looking at the result.
//
// CRVD's clips are stop-motion: between frames objects move AND the lighting changes (~8% per
// frame), far more than 1/24 s of real video. That is a worst case for temporal NR (it must
// back off almost everywhere). --synthetic builds realistic clips from each scene's frame 1:
//   static   the same frame N times (a locked-off tripod shot)
//   pan      a window sliding 2 px per frame (a slow pan, ~50 px/s at 24 fps)
//
// CRVD's ground-truth frames are clean, so this adds sensor noise to them (Poisson shot noise +
// Gaussian read noise, the standard raw noise model, with the same NoiseModel the filter is
// told about), runs NR off / low / medium, and compares each result with the clean frame:
//   PSNR      raw domain, whole frame (higher = less noise)
//   static    remaining noise where the scene does not move, as a fraction of the input noise
//             (theory at rest: low 0.58, medium 0.45)
//   moving    PSNR where the scene moves between frames. If the filter ghosted (kept the old
//             frame where something moved), this would drop BELOW the noisy input's.
// Frame 1 of each scene has no history, so the averages use frames 2..N.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "eval.hpp"
#include "raw_io.hpp"
#include "temporal_nr.hpp"

namespace {

struct Stats {
    double sse = 0, sseStatic = 0, sseMoving = 0;
    size_t n = 0, nStatic = 0, nMoving = 0;
};

// value(i): the frame being measured, in DN (float). gt: clean frame. moving: mask (1 = moves).
template <class F>
Stats measure(F value, const RawFrame& gt, const std::vector<uint8_t>& moving, const SensorInfo& s) {
    Stats st;
    const double scale = 1.0 / (s.white - s.black);
    for (int y = 2; y < gt.height - 2; ++y)
        for (int x = 2; x < gt.width - 2; ++x) {
            const size_t i = size_t(y) * gt.width + x;
            const double e = (value(i) - double(gt.data[i])) * scale;
            st.sse += e * e;
            ++st.n;
            if (moving[i]) { st.sseMoving += e * e; ++st.nMoving; }
            else { st.sseStatic += e * e; ++st.nStatic; }
        }
    return st;
}

double psnr(double sse, size_t n) { return n ? 10.0 * std::log10(1.0 / (sse / n)) : 0.0; }

// Where the clean scene changes between two frames: smoothed |difference| above a threshold,
// then grown a little so the edges of moving objects count as moving.
std::vector<uint8_t> movingMask(const RawFrame& a, const RawFrame& b, const SensorInfo& s) {
    cv::Mat d(a.height, a.width, CV_32F);
    for (int y = 0; y < a.height; ++y)
        for (int x = 0; x < a.width; ++x) {
            const size_t i = size_t(y) * a.width + x;
            d.at<float>(y, x) = std::fabs(float(a.data[i]) - float(b.data[i])) / (s.white - s.black);
        }
    cv::blur(d, d, cv::Size(9, 9));
    cv::Mat m = d > 0.004f;
    cv::dilate(m, m, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9)));
    return std::vector<uint8_t>(m.datastart, m.dataend);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> scenes;
    NoiseModel noise;
    unsigned seed = 1;
    std::string synthetic;
    int nFrames = 12;
    std::string dumpDir;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gain" && i + 1 < argc) noise.gain = std::atof(argv[++i]);
        else if (a == "--read" && i + 1 < argc) noise.read = std::atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = unsigned(std::atoi(argv[++i]));
        else if (a == "--synthetic" && i + 1 < argc) synthetic = argv[++i];
        else if (a == "--frames" && i + 1 < argc) nFrames = std::atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dumpDir = argv[++i];
        else scenes.push_back(a);
    }
    if (scenes.empty()) {
        std::fprintf(stderr, "usage: %s <scene-folder>... [--gain DN/e] [--read DN] [--seed S]\n", argv[0]);
        return 2;
    }
    const SensorInfo sensor;
    const NrStrength modes[3] = {NrStrength::Off, NrStrength::Low, NrStrength::Medium};
    const char* names[3] = {"off (noisy)", "low", "medium"};
    std::printf("noise model: gain %.2f DN/e, read %.1f DN\n", noise.gain, noise.read);

    Stats total[3];
    double inStatic = 0;   // noisy input's static SSE, to express the NR's as a fraction
    bool ok = true;
    for (const std::string& dir : scenes) {
        const std::vector<std::string> files = listFrames(dir);
        std::mt19937 rng(seed);
        std::vector<RawFrame> gt;
        if (synthetic.empty()) {
            for (const auto& f : files) gt.push_back(loadRaw(f));
        } else {
            const RawFrame src = loadRaw(files[0]);
            const int step = synthetic == "pan" ? 2 : 0;   // even: keeps the Bayer pattern
            const int cw = src.width - step * nFrames;
            for (int t = 0; t < nFrames; ++t) {
                RawFrame f;
                f.width = cw;
                f.height = src.height;
                f.data.resize(size_t(cw) * src.height);
                for (int y = 0; y < src.height; ++y)
                    for (int x = 0; x < cw; ++x)
                        f.data[size_t(y) * cw + x] = src.data[size_t(y) * src.width + x + step * t];
                gt.push_back(std::move(f));
            }
        }
        const int w = gt[0].width, h = gt[0].height;
        const size_t N = size_t(w) * h;

        std::vector<uint16_t> prev[3], out(N);
        Stats scene[3];
        double sceneInStatic = 0;
        double movingFrac = 0;
        for (size_t t = 0; t < gt.size(); ++t) {
            const std::vector<uint16_t> noisy = addSensorNoise(gt[t], sensor, noise.gain, noise.read, rng);
            const bool dump = !dumpDir.empty() && dir == scenes[0] && t + 1 == gt.size();
            auto save = [&](const char* name, auto value) {
                cv::Mat m(h, w, CV_16U);
                for (size_t i = 0; i < N; ++i) m.at<uint16_t>(int(i / w), int(i % w)) = uint16_t(value(i));
                cv::imwrite(dumpDir + "/" + name + ".png", m);
            };
            if (dump) {
                save("clean", [&](size_t i) { return gt[t].data[i] * NR_FRAC; });
                save("noisy", [&](size_t i) { return noisy[i] * NR_FRAC; });
            }
            const std::vector<uint8_t> mask = t ? movingMask(gt[t], gt[t - 1], sensor) : std::vector<uint8_t>(N, 0);
            for (int m = 0; m < 3; ++m) {
                Stats st;
                if (modes[m] == NrStrength::Off) {
                    st = measure([&](size_t i) { return double(noisy[i]); }, gt[t], mask, sensor);
                } else {
                    NrParams p;
                    p.kMin = nrKMin(modes[m]);
                    p.black = sensor.black;
                    p.noise = noise;
                    nrFrameCPU(noisy.data(), t ? prev[m].data() : nullptr, out.data(), w, h, p);
                    prev[m] = out;
                    if (dump) save(names[m], [&](size_t i) { return out[i]; });
                    st = measure([&](size_t i) { return out[i] / double(NR_FRAC); }, gt[t], mask, sensor);
                }
                if (t == 0) continue;   // no history yet: not part of the averages
                auto add = [&](Stats& a) {
                    a.sse += st.sse; a.n += st.n; a.sseStatic += st.sseStatic; a.nStatic += st.nStatic;
                    a.sseMoving += st.sseMoving; a.nMoving += st.nMoving;
                };
                add(scene[m]);
                add(total[m]);
                if (m == 0) { sceneInStatic += st.sseStatic; inStatic += st.sseStatic; movingFrac += double(st.nMoving) / st.n; }
            }
        }
        std::printf("\n%s  (%zu frames, moving area %.1f%%)\n", dir.c_str(), gt.size(),
                    100.0 * movingFrac / (gt.size() - 1));
        std::printf("  %-12s %9s %14s %11s\n", "NR", "PSNR dB", "static noise", "moving dB");
        for (int m = 0; m < 3; ++m) {
            const Stats& s = scene[m];
            std::printf("  %-12s %9.2f %13.2fx %11.2f\n", names[m], psnr(s.sse, s.n),
                        std::sqrt(s.sseStatic / sceneInStatic), psnr(s.sseMoving, s.nMoving));
            // Ghosting check: in moving areas the NR must not be worse than the noisy input.
            if (m > 0 && scene[0].nMoving && psnr(s.sseMoving, s.nMoving) < psnr(scene[0].sseMoving, scene[0].nMoving) - 0.1)
                ok = false;
        }
    }
    std::printf("\nall scenes, frames 2..N\n");
    for (int m = 0; m < 3; ++m)
        std::printf("  %-12s PSNR %6.2f dB   static noise %.2fx   moving %6.2f dB\n", names[m],
                    psnr(total[m].sse, total[m].n), std::sqrt(total[m].sseStatic / inStatic),
                    psnr(total[m].sseMoving, total[m].nMoving));
    std::printf("ghosting check (moving areas never worse than the noisy input): %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
