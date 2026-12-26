// probe: v143_math_complexfunctions
//
// Quotient, logarithm, square root and power of complex numbers in the C++
// standard library. The last bits depend on the library: the test of the port
// compares them on macOS only.
//
// Reference: migration-harness/references/v143/math/complexfunctions.json

#include <nlohmann/json.hpp>

#include <cmath>
#include <complex>
#include <iostream>

using json = nlohmann::json;
using Complex = std::complex<double>;

int main() {
    const auto pair = [](const Complex& z) { return json::array({z.real(), z.imag()}); };
    json cases = json::array();
    for (int i = 0; i < 60; ++i) {
        const Complex z(3 * std::sin(1.0 + 7 * i), 3 * std::sin(2.0 + 11 * i));
        const Complex w(15 * std::sin(3.0 + 13 * i), 3 * std::sin(4.0 + 17 * i));
        const double x = 1.51 + 1.5 * std::sin(5.0 + 19 * i);
        cases.push_back({{"z", pair(z)}, {"w", pair(w)}, {"x", x}, {"z / w", pair(z / w)}, {"x / w", pair(x / w)},
                         {"log z", pair(std::log(z))}, {"sqrt z", pair(std::sqrt(z))}, {"z^w", pair(std::pow(z, w))},
                         {"x^w", pair(std::pow(x, w))}, {"z^x", pair(std::pow(z, x))}});
    }
    std::cout << json{{"cases", cases}}.dump(1) << std::endl;
    return 0;
}
