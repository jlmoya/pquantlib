// migration-harness/cpp/probes/java/math/integrals/moment_based_polynomials_probe.cpp
// Recurrence coefficients of the polynomials that are defined by moments, in double precision and with a number type of
// Boost's multiprecision library as template argument.

#include <boost/multiprecision/cpp_dec_float.hpp>

namespace {
    using Precise = boost::multiprecision::number<boost::multiprecision::cpp_dec_float<60>,
                                                  boost::multiprecision::et_off>;
}

// The headers call std::isnan, which this standard library has for the built-in types only.
namespace std {
    inline bool isnan(const Precise& x) { return boost::multiprecision::isnan(x); }
}

#include "../../common.hpp"
#include <ql/math/integrals/gausslaguerrecosinepolynomial.hpp>
#include <ql/math/integrals/momentbasedgaussianpolynomial.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using jqml_harness::json;

namespace {
    // as in test-suite/gaussianquadratures.cpp
    template <class mp_float>
    class MomentBasedGaussLaguerrePolynomial : public MomentBasedGaussianPolynomial<mp_float> {
      public:
        mp_float moment(Size i) const override { return i == 0 ? mp_float(1.0) : mp_float(mp_float(i) * moment(i - 1)); }
        Real w(Real x) const override { return std::exp(-x); }
    };

    json coefficients(const GaussianOrthogonalPolynomial& p, Size n) {
        std::vector<Real> alpha, beta;
        for (Size i = 0; i < n; ++i) {
            alpha.push_back(p.alpha(i));
            beta.push_back(p.beta(i));
        }
        return {{"mu_0", p.mu_0()}, {"w", p.w(1.3)}, {"alpha", alpha}, {"beta", beta}};
    }

    template <class T>
    void add(jqml_harness::ReferenceWriter& out, const std::string& type, Size n) {
        out.addCase("Laguerre " + type, {{"polynomial", "Laguerre"}, {"type", type}, {"n", n}},
                    coefficients(MomentBasedGaussLaguerrePolynomial<T>(), n));
        for (Real u : {0.3, 2.0}) {
            out.addCase("cosine " + type + (u < 1.0 ? " small" : " large"),
                        {{"polynomial", "cosine"}, {"u", u}, {"type", type}, {"n", n}},
                        coefficients(GaussLaguerreCosinePolynomial<T>(u), n));
            out.addCase("sine " + type + (u < 1.0 ? " small" : " large"),
                        {{"polynomial", "sine"}, {"u", u}, {"type", type}, {"n", n}},
                        coefficients(GaussLaguerreSinePolynomial<T>(u), n));
        }
    }
}

int main() {
    jqml_harness::ReferenceWriter out("math/integrals/moment/based/polynomials", QL_VERSION, "moment_based_polynomials_probe");
    add<Real>(out, "double", 4);
    add<Precise>(out, "decimal", 20);
    out.write();
    return 0;
}
