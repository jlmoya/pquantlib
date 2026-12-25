// migration-harness/cpp/probes/v143_math_halton/probe.cpp
//
// Halton sequences for every combination of random start and random shift,
// from ql/math/randomnumbers/haltonrsg.cpp. Each case prints its constructor
// arguments, the first five points and the 1000th.
//
// Emits JSON on stdout; redirect to references/v143/math/halton.json.

#include <ql/math/randomnumbers/haltonrsg.hpp>

#include <iomanip>
#include <iostream>
#include <vector>

using namespace QuantLib;

namespace {

    void print(const std::vector<Real>& v) {
        std::cout << "[";
        for (Size i = 0; i < v.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << v[i];
        std::cout << "]";
    }

    void emitCase(Size dimension, unsigned long seed, bool start, bool shift, bool first) {
        HaltonRsg rsg(dimension, seed, start, shift);
        std::cout << (first ? "" : ",\n") << "    {\"dimension\": " << rsg.dimension()
                  << ", \"seed\": " << seed << ", \"random_start\": " << (start ? "true" : "false")
                  << ", \"random_shift\": " << (shift ? "true" : "false") << ",\n     \"before\": ";
        print(rsg.lastSequence().value);
        std::cout << ",\n     \"points\": [";
        for (int n = 1; n <= 1000; ++n) {
            const auto& sample = rsg.nextSequence();
            if (n <= 5 || n == 1000) {
                std::cout << (n == 1 ? "" : ",\n       ");
                print(sample.value);
            }
        }
        std::cout << "]}";
    }

}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"cases\": [\n";
    bool first = true;
    // 70 dimensions need primes beyond the first 64
    for (Size dimension : {1, 5, 70}) {
        for (unsigned long seed : {42UL, 4294967295UL}) {
            for (bool start : {false, true}) {
                for (bool shift : {false, true}) {
                    emitCase(dimension, seed, start, shift, first);
                    first = false;
                }
            }
        }
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
