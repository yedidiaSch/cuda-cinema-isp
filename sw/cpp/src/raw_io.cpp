#include "raw_io.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

RawFrame loadRaw(const std::string& path) {
    cv::Mat m = cv::imread(path, cv::IMREAD_UNCHANGED);   // keep the original type!
    if (m.empty()) throw std::runtime_error("cannot read " + path);
    if (m.channels() != 1) throw std::runtime_error(path + ": expected 1 channel (raw Bayer)");

    RawFrame f;
    f.width = m.cols;
    f.height = m.rows;
    f.name = fs::path(path).filename().string();
    f.data.resize(size_t(f.width) * f.height);

    for (int y = 0; y < f.height; ++y) {
        uint16_t* dst = f.data.data() + size_t(y) * f.width;
        if (m.type() == CV_32FC1) {                    // CRVD stores 12-bit values as float32
            const float* src = m.ptr<float>(y);
            for (int x = 0; x < f.width; ++x)
                dst[x] = uint16_t(std::clamp(std::lround(src[x]), 0L, 65535L));
        } else if (m.type() == CV_16UC1) {             // real cameras
            std::copy_n(m.ptr<uint16_t>(y), f.width, dst);
        } else {
            throw std::runtime_error(path + ": unsupported pixel type " + std::to_string(m.type()));
        }
    }
    return f;
}

static std::vector<std::string> splitDigits(const std::string& s) {
    std::vector<std::string> parts;
    for (size_t i = 0; i < s.size();) {
        size_t j = i;
        bool digit = std::isdigit(static_cast<unsigned char>(s[i]));
        while (j < s.size() && bool(std::isdigit(static_cast<unsigned char>(s[j]))) == digit) ++j;
        parts.push_back(s.substr(i, j - i));
        i = j;
    }
    return parts;
}

static bool naturalLess(const std::string& a, const std::string& b) {
    auto pa = splitDigits(a), pb = splitDigits(b);
    for (size_t i = 0; i < std::min(pa.size(), pb.size()); ++i) {
        if (pa[i] == pb[i]) continue;
        bool da = std::isdigit(static_cast<unsigned char>(pa[i][0]));
        bool db = std::isdigit(static_cast<unsigned char>(pb[i][0]));
        if (da && db) return std::stoll(pa[i]) < std::stoll(pb[i]);
        return pa[i] < pb[i];
    }
    return pa.size() < pb.size();
}

std::vector<std::string> listFrames(const std::string& folder) {
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(folder)) {
        if (!e.is_regular_file()) continue;
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".tif" || ext == ".tiff" || ext == ".png") files.push_back(e.path().string());
    }
    std::sort(files.begin(), files.end(), [](const std::string& a, const std::string& b) {
        return naturalLess(fs::path(a).filename().string(), fs::path(b).filename().string());
    });
    return files;
}

void saveBGR8(const std::string& path, const std::vector<uint8_t>& bgr, int width, int height) {
    if (bgr.size() != size_t(width) * height * 3) throw std::runtime_error("saveBGR8: size mismatch");
    cv::Mat m(height, width, CV_8UC3, const_cast<uint8_t*>(bgr.data()));   // wraps, no copy
    cv::imwrite(path, m);
}

void saveRawPreview(const std::string& path, const RawFrame& f, const SensorInfo& s) {
    cv::Mat out(f.height, f.width, CV_8UC1);
    for (int y = 0; y < f.height; ++y)
        for (int x = 0; x < f.width; ++x) {
            float v = (f.data[size_t(y) * f.width + x] - s.black) / (s.white - s.black);
            v = std::clamp(v, 0.f, 1.f);
            out.at<uint8_t>(y, x) = uint8_t(std::pow(v, 1.f / 2.2f) * 255.f + 0.5f);
        }
    cv::imwrite(path, out);
}
