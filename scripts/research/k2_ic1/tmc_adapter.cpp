// CPU-only I/O for the upstream planar 8-bit PCCEncoder filling kernels.
// Only K2-IC1's dyadic study inputs are supported. See prepare_tmc.py for provenance.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <io.h>

using std::size_t;
using std::swap;
enum class PCCCOLORFORMAT { YUV444 };

template<class T, size_t N>
struct PCCImage {
    size_t w = 0, h = 0;
    std::vector<T> pixels;
    void resize(size_t width, size_t height, PCCCOLORFORMAT) {
        w = width;
        h = height;
        pixels.assign(w * h * N, T{});
    }
    size_t getWidth() const { return w; }
    size_t getHeight() const { return h; }
    T getValue(size_t c, size_t x, size_t y) const {
        assert(c < N && x < w && y < h);
        return pixels[(c * h + y) * w + x];
    }
    void setValue(size_t c, size_t x, size_t y, T v) {
        assert(c < N && x < w && y < h);
        pixels[(c * h + y) * w + x] = v;
    }
};

struct PCCFrameContext {
    std::vector<uint32_t> occupancy;
    const auto& getOccupancyMap() const { return occupancy; }
};

struct PCCEncoder {
#include "declarations.inc"
};

#include "upstream.inc"

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const int n = std::stoi(argv[2]);
    if (n < 8 || n > 1024 || (n & (n - 1))) return 2;
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    std::vector<uint8_t> mask(n * n);
    PCCImage<uint8_t, 3> image;
    image.resize(n, n, PCCCOLORFORMAT::YUV444);
    if (!std::cin.read(reinterpret_cast<char*>(mask.data()), mask.size()) ||
        !std::cin.read(reinterpret_cast<char*>(image.pixels.data()), image.pixels.size())) return 3;
    if (*std::max_element(mask.begin(), mask.end()) != 1) return 4;
    PCCFrameContext frame;
    frame.occupancy.assign(mask.begin(), mask.end());
    PCCEncoder encoder;
    const std::string method(argv[1]);
    if (method == "push") encoder.dilateSmoothedPushPull(frame, image, 0);
    else if (method == "harmonic") encoder.dilateHarmonicBackgroundFill(frame, image);
    else return 5;
    std::cout.write(reinterpret_cast<const char*>(image.pixels.data()), image.pixels.size());
    return std::cout.good() ? 0 : 6;
}
