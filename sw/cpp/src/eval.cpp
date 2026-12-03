#include "eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

// OpenCV names Bayer codes after the 2nd row / 2nd column, one pixel off from the sensor naming.
static int cvBayerCode(const std::string& sensorPattern) {
    if (sensorPattern == "GBRG") return cv::COLOR_BayerGR2BGR;
    if (sensorPattern == "RGGB") return cv::COLOR_BayerBG2BGR;
    if (sensorPattern == "GRBG") return cv::COLOR_BayerGB2BGR;
    if (sensorPattern == "BGGR") return cv::COLOR_BayerRG2BGR;
    throw std::runtime_error("unknown Bayer pattern " + sensorPattern);
}

std::vector<uint8_t> referenceISP(const RawFrame& f, const SensorInfo& s, std::vector<float>& wbGains) {
    // 1. black level -> 0..65535
    cv::Mat raw(f.height, f.width, CV_16UC1);
    for (int y = 0; y < f.height; ++y)
        for (int x = 0; x < f.width; ++x) {
            float v = (f.data[size_t(y) * f.width + x] - s.black) / (s.white - s.black);
            raw.at<uint16_t>(y, x) = uint16_t(std::clamp(v, 0.f, 1.f) * 65535.f + 0.5f);
        }
    // 2. demosaic
    cv::Mat bgr16;
    cv::cvtColor(raw, bgr16, cvBayerCode(s.pattern));
    cv::Mat bgr;
    bgr16.convertTo(bgr, CV_32FC3, 1.0 / 65535.0);
    // 3. white balance (gray world)
    if (wbGains.size() != 3) {
        cv::Scalar m = cv::mean(bgr);
        wbGains = {float(m[1] / m[0]), 1.f, float(m[1] / m[2])};
    }
    // 4. gains + gamma -> 8 bit
    std::vector<uint8_t> out(size_t(f.width) * f.height * 3);
    for (int y = 0; y < f.height; ++y) {
        const cv::Vec3f* row = bgr.ptr<cv::Vec3f>(y);
        for (int x = 0; x < f.width; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = std::clamp(row[x][c] * wbGains[c], 0.f, 1.f);
                out[(size_t(y) * f.width + x) * 3 + c] = uint8_t(std::pow(v, 1.f / 2.2f) * 255.f + 0.5f);
            }
    }
    return out;
}

double psnr8(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
             int width, int height, int channels, int crop) {
    if (a.size() != b.size()) throw std::runtime_error("psnr8: size mismatch");
    double se = 0;
    size_t n = 0;
    for (int y = crop; y < height - crop; ++y)
        for (int x = crop; x < width - crop; ++x)
            for (int c = 0; c < channels; ++c) {
                size_t i = (size_t(y) * width + x) * channels + c;
                double d = double(a[i]) - double(b[i]);
                se += d * d;
                ++n;
            }
    double mse = se / double(n);
    return mse == 0 ? std::numeric_limits<double>::infinity() : 10.0 * std::log10(255.0 * 255.0 / mse);
}

int maxAbsDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    int m = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) m = std::max(m, std::abs(int(a[i]) - int(b[i])));
    return m;
}

std::vector<uint16_t> addSensorNoise(const RawFrame& f, const SensorInfo& s, float gain, float read,
                                     std::mt19937& rng) {
    std::vector<uint16_t> out(f.data.size());
    std::normal_distribution<float> gauss(0.f, 1.f);
    for (size_t i = 0; i < f.data.size(); ++i) {
        const float sig = std::max(float(f.data[i]) - s.black, 0.f);
        const float electrons = sig / gain;
        float shot;
        if (electrons < 50.f) {
            std::poisson_distribution<int> poisson(electrons);
            shot = float(poisson(rng)) * gain;
        } else {   // Poisson ~ Gaussian with variance = mean, much faster
            shot = sig + std::sqrt(sig * gain) * gauss(rng);
        }
        const float v = s.black + shot + read * gauss(rng);
        out[i] = uint16_t(std::lround(std::min(std::max(v, 0.f), s.white)));
    }
    return out;
}
