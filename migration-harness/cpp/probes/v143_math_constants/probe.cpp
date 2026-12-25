// migration-harness/cpp/probes/v143_math_constants/probe.cpp
//
// Pins the numeric constants of ql/mathconstants.hpp, and the places that
// multiply two of them.
//
// A port that computes a constant at run time (1/sqrt(2), sqrt(pi)) can end up
// one unit in the last place away from the C++ literal. The normal density and
// the normal cdf use M_SQRT_2, so such an error reaches every pricing engine.
//
// Doubles are printed with 17 significant digits, which reads back to the same
// double, so the test can compare bit for bit.
//
// Emits JSON on stdout; stored as references/v143/math/constants.json.

#include <cmath>
#include <iomanip>
#include <iostream>

#include <ql/math/distributions/normaldistribution.hpp>
#include <ql/mathconstants.hpp>
#include <ql/models/shortrate/onefactormodels/gaussian1dmodel.hpp>

using namespace QuantLib;

int main() {
    std::cout << std::setprecision(17);
    std::cout << "{\n  \"constants\": {\n";
#define EMIT(name) std::cout << "    \"" #name "\": " << Real(name) << ",\n"
    EMIT(M_E);
    EMIT(M_LOG2E);
    EMIT(M_LOG10E);
    EMIT(M_IVLN10);
    EMIT(M_LN2);
    EMIT(M_LOG2_E);
    EMIT(M_LN10);
    EMIT(M_PI);
    EMIT(M_TWOPI);
    EMIT(M_PI_2);
    EMIT(M_PI_4);
    EMIT(M_3PI_4);
    EMIT(M_SQRTPI);
    EMIT(M_1_PI);
    EMIT(M_2_PI);
    EMIT(M_1_SQRTPI);
    EMIT(M_2_SQRTPI);
    EMIT(M_SQRT2);
    EMIT(M_SQRT_2);
    EMIT(M_SQRT1_2);
    EMIT(M_LN2LO);
    EMIT(M_LN2HI);
    EMIT(M_SQRT3);
#undef EMIT
    std::cout << "    \"M_INVLN2\": " << Real(M_INVLN2) << "\n  },\n";

    // The products as they are written in C++: normaldistribution.hpp and
    // blackcalculator.cpp, kernelfunctions.hpp, qdfpamericanengine.cpp.
    std::cout << "  \"products\": {\n"
              << "    \"M_SQRT_2*M_1_SQRTPI\": " << Real(M_SQRT_2 * M_1_SQRTPI) << ",\n"
              << "    \"M_SQRT2*M_SQRTPI\": " << Real(M_SQRT2 * M_SQRTPI) << ",\n"
              << "    \"1/(M_SQRT2*M_SQRTPI)\": " << Real(1.0 / (M_SQRT2 * M_SQRTPI)) << "\n  },\n";

    // The density at its mean is normalizationFactor_ itself: exp(0) is exact.
    std::cout << "  \"normal_peak\": [\n";
    const Real sigmas[] = {0.01, 0.2, 0.5, 1.0, 2.0, 3.0, 7.5};
    bool first = true;
    for (Real sigma : sigmas) {
        std::cout << (first ? "" : ",\n") << "    {\"sigma\": " << sigma
                  << ", \"pdf\": " << NormalDistribution(0.3, sigma)(0.3) << "}";
        first = false;
    }
    std::cout << "\n  ],\n  \"normal\": [\n";
    first = true;
    for (Integer i = -32; i <= 32; ++i) {
        const Real x = 0.25 * i;
        std::cout << (first ? "" : ",\n") << "    {\"x\": " << x
                  << ", \"pdf\": " << NormalDistribution()(x)
                  << ", \"cdf\": " << CumulativeNormalDistribution()(x)
                  << ", \"cdf_derivative\": " << CumulativeNormalDistribution().derivative(x)
                  << ", \"maddock_cdf\": " << MaddockCumulativeNormal()(x) << "}";
        first = false;
    }

    // Gaussian1dModel::gaussianPolynomialIntegral uses M_SQRT2, M_SQRT1_2 and
    // M_SQRTPI. {a, b, c, d, e, h, x0, x1}
    const Real polys[][8] = {
        {0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0},
        {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0},
        {0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -3.0, 0.5},
        {0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.7},
        {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 2.0},
        {0.3, -0.2, 0.5, 1.1, -0.7, 0.0, -0.4, 1.3},
        {0.0, 0.01, -0.03, 0.2, 0.9, 1.5, 1.5, 1.75},
        {0.0, 0.05, 0.02, -0.4, 1.2, -2.0, -2.0, -1.5},
        {0.2, 0.05, 0.02, -0.4, 1.2, 0.5, -0.5, 1.5}};
    std::cout << "\n  ],\n  \"polynomial_integral\": [\n";
    first = true;
    for (const auto& p : polys) {
        std::cout << (first ? "" : ",\n") << "    {\"args\": [";
        for (Size i = 0; i < 8; ++i)
            std::cout << (i == 0 ? "" : ", ") << p[i];
        std::cout << "], \"value\": "
                  << Gaussian1dModel::gaussianShiftedPolynomialIntegral(p[0], p[1], p[2], p[3], p[4],
                                                                        p[5], p[6], p[7])
                  << "}";
        first = false;
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
