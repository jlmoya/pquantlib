// migration-harness/cpp/probes/v143_math_errorfunction/probe.cpp
//
// ErrorFunction (ql/math/errorfunction.cpp) on every branch of the algorithm
// and at the points where it changes from one to the next.
//
// Emits JSON on stdout; redirect to references/v143/math/errorfunction.json.

#include <ql/math/errorfunction.hpp>

#include <iomanip>
#include <iostream>
#include <vector>

using namespace QuantLib;

int main() {
    std::vector<Real> points = {0.0,  1e-310, 3e-308, 1e-12,  3.7252902984e-09, 4e-9,
                                0.84375, 1.25, 2.85714285714285, 2.857142857142857, 5.999999999,
                                6.0,  7.5,    40.0};
    for (Size i = 1; i < 240; ++i)
        points.push_back(0.0251 * i);
    std::cout << std::setprecision(17) << "{\n  \"values\": [\n";
    bool first = true;
    for (Real x : points) {
        std::cout << (first ? "" : ",\n") << "    [" << x << ", " << ErrorFunction()(x) << ", "
                  << ErrorFunction()(-x) << "]";
        first = false;
    }
    const Real inf = std::numeric_limits<Real>::infinity();
    std::cout << "\n  ],\n  \"at_infinity\": [" << ErrorFunction()(inf) << ", "
              << ErrorFunction()(-inf) << "],\n  \"at_nan\": \""
              << ErrorFunction()(std::numeric_limits<Real>::quiet_NaN()) << "\"\n}\n";
    return 0;
}
