// Dinucleotide-preserving shuffles for the two 128-nt flanks of a 512-nt tile.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace {

const std::size_t flank_length = 128;

// SplitMix64 reproduces the independent random streams used for the controls.
class Random {
public:
    explicit Random(std::uint64_t seed) : state(seed) {}

    std::uint64_t next() {
        state += 0x9e3779b97f4a7c15ULL;
        std::uint64_t value = state;
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
    }

private:
    std::uint64_t state;
};

void shuffle_known_bases(std::uint8_t* bases, std::size_t length, Random& random) {
    if (length < 3) {
        return;
    }

    // Treat each consecutive pair as an edge between two of the four bases.
    std::array<std::array<std::uint8_t, flank_length>, 4> next_bases;
    std::array<std::size_t, 4> remaining = {};
    for (std::size_t i = 1; i < length; ++i) {
        auto from = bases[i - 1];
        next_bases[from][remaining[from]] = bases[i];
        ++remaining[from];
    }
    for (std::size_t base = 0; base < 4; ++base) {
        for (std::size_t n = remaining[base]; n > 1; --n) {
            std::swap(next_bases[base][n - 1], next_bases[base][random.next() % n]);
        }
    }

    // An Euler walk uses every edge exactly once and retains both end bases.
    std::array<std::uint8_t, flank_length> stack;
    stack[0] = bases[0];
    std::size_t depth = 1;
    std::size_t output = length;
    while (depth > 0) {
        auto base = stack[depth - 1];
        if (remaining[base] > 0) {
            --remaining[base];
            stack[depth] = next_bases[base][remaining[base]];
            ++depth;
        } else {
            --output;
            bases[output] = base;
            --depth;
        }
    }
}

void shuffle_flank(std::uint8_t* flank, Random& random) {
    std::size_t start = 0;
    while (start < flank_length) {
        if (flank[start] == 4) {  // Keep ambiguous bases in place.
            ++start;
            continue;
        }
        std::size_t end = start + 1;
        while (end < flank_length && flank[end] != 4) {
            ++end;
        }
        shuffle_known_bases(flank + start, end - start, random);
        start = end;
    }
}

}  // namespace

extern "C" void shuffle_tiles(std::uint8_t* bases, std::size_t tiles,
                              std::uint64_t first_tile, std::uint64_t seed) {
    const std::uint64_t tile_stride = 0xd2b74407b1ce6e93ULL;
    const std::uint64_t band_stride = 0xca5a826395121157ULL;
    for (std::size_t tile = 0; tile < tiles; ++tile) {
        auto tile_seed = seed ^ ((first_tile + tile) * tile_stride);
        auto* sequence = bases + tile * 512;
        // In the original multi-length design, the nearest left and right
        // flanks used stream numbers 1 and 4, respectively.
        Random left(tile_seed ^ band_stride);
        Random right(tile_seed ^ (4 * band_stride));
        shuffle_flank(sequence, left);
        shuffle_flank(sequence + 384, right);
    }
}
