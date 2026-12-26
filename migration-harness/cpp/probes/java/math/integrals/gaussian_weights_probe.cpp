// migration-harness/cpp/probes/java/math/integrals/gaussian_weights_probe.cpp
// The nodes and weights of Gauss quadratures of high orders, where the weight function underflows, and the logarithm of the
// weight function. The nodes come in descending order, so the first ones are the farthest in the tail.

#include <ql/version.hpp>
#include <ql/math/integrals/gaussianquadratures.hpp>
#include <cmath>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json number(Real x) {
        if (std::isnan(x))
            return "nan";
        if (std::isinf(x))
            return x > 0.0 ? "inf" : "-inf";
        return x;
    }

    void quadrature(ReferenceWriter& out, const std::string& name, const GaussianOrthogonalPolynomial& polynomial,
                    const std::vector<Size>& orders = {192, 240, 400, 500}) {
        for (const Size n : orders) {
            GaussianQuadrature q(n, polynomial);
            const Array& x = q.x();
            const Array& w = q.weights();
            json nodes = json::array();
            Size zeros = 0;
            for (Size i = 0; i < n; ++i) {
                if (w[i] == 0.0)
                    ++zeros;
                if (i < 30 || i % 25 == 0 || i + 30 >= n)
                    nodes.push_back({i, x[i], number(w[i])});
            }
            const Real total = q([](Real u) { return std::exp(-u * u); });
            out.addCase(name + " " + std::to_string(n), {{"order", n}}, {{"nodes", nodes}, {"zeros", zeros}, {"integral", number(total)}});
        }
        json logarithms = json::array();
        for (const Real x : {0.0, 1.0e-300, 0.25, 0.75, 1.0, 5.0, 30.0, 400.0, 709.0, 746.0, 1000.0, 1.0e5}) {
            logarithms.push_back({x, number(polynomial.logW(x))});
            logarithms.push_back({-x, number(polynomial.logW(-x))});
        }
        out.addCase(name + " logarithm", json::object(), {{"log_w", logarithms}});
    }
}

int main() {
    ReferenceWriter out("java/math/integrals/gaussian_weights", QL_VERSION, "gaussian_weights_probe");
    quadrature(out, "laguerre", GaussLaguerrePolynomial());
    quadrature(out, "laguerre with power", GaussLaguerrePolynomial(0.7));
    quadrature(out, "hermite", GaussHermitePolynomial());
    quadrature(out, "hermite with power", GaussHermitePolynomial(0.3));
    quadrature(out, "hyperbolic", GaussHyperbolicPolynomial());
    quadrature(out, "legendre", GaussLegendrePolynomial(), {200});
    quadrature(out, "jacobi", GaussJacobiPolynomial(0.4, -0.3), {200});
    out.write();
    return 0;
}
