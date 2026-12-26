// migration-harness/cpp/probes/java/math/distributions/distribution_edges_probe.cpp
// The distributions of ql/math/distributions at the ends of their domains, far in the tails and beyond, with the errors
// that they raise there. Infinities and NaN are written as text.

#include <ql/version.hpp>
#include <ql/math/distributions/binomialdistribution.hpp>
#include <ql/math/distributions/bivariatestudenttdistribution.hpp>
#include <ql/math/distributions/normaldistribution.hpp>
#include <ql/math/distributions/poissondistribution.hpp>
#include <ql/math/distributions/studenttdistribution.hpp>
#include <boost/math/distributions/normal.hpp>
#include <cmath>
#include <functional>
#include <limits>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const Real infinity = std::numeric_limits<Real>::infinity();
    const Real undefined = std::numeric_limits<Real>::quiet_NaN();

    json number(Real x) {
        if (std::isnan(x))
            return "nan";
        if (std::isinf(x))
            return x > 0.0 ? "inf" : "-inf";
        return x;
    }

    json attempt(const std::function<Real()>& f) {
        try {
            return number(f());
        } catch (const Error& e) {
            return std::string("error: ") + e.what();
        } catch (const std::exception&) {
            return "error of Boost";
        }
    }

    // [[x, f(x)], ...]
    json table(const std::vector<Real>& x, const std::function<Real(Real)>& f) {
        json result = json::array();
        for (const Real v : x)
            result.push_back({number(v), attempt([&] { return f(v); })});
        return result;
    }
}

int main() {
    ReferenceWriter out("java/math/distributions/distribution_edges", QL_VERSION, "distribution_edges_probe");

    const boost::math::normal_distribution<Real> boostNormal, boostShifted(3.0, 2.0);
    const std::vector<Real> probabilities = {1.0e-10, 1.0e-8, 1.0e-6, 0.01, 0.08, 0.080001, 0.1, 0.5, 0.9, 0.919999, 0.92,
                                             0.99, 1.0 - 1.0e-6, 1.0 - 1.0e-10};
    const Real cdfSwitch = boost::math::quantile(boostNormal, 1.0e-8);
    out.addCase("boost normal", json::object(),
                {{"quantile", table(probabilities, [&](Real p) { return boost::math::quantile(boostNormal, p); })},
                 {"shifted_quantile", table(probabilities, [&](Real p) { return boost::math::quantile(boostShifted, p); })},
                 {"cdf", table({cdfSwitch - 1.0e-6, cdfSwitch, cdfSwitch + 1.0e-6, -20.0, -10.0, -6.0, 6.0, 10.0, 20.0},
                               [&](Real x) { return boost::math::cdf(boostNormal, x); })}});

    const InverseCumulativeNormal acklam;
    const MoroInverseCumulativeNormal moro;
    const MaddockInverseCumulativeNormal maddockInverse;
    const MaddockCumulativeNormal maddock;
    const std::vector<Real> ends = {0.0, 1.0, QL_EPSILON, 1.0 - QL_EPSILON, -0.5 * QL_EPSILON, -2.0 * QL_EPSILON, -1.0e-8, 1.0e-300,
                                    1.0 + QL_EPSILON, 1.0 + 100.0 * QL_EPSILON, 1.0 + 1.0e-4, 0.02425, 0.97575, undefined};
    out.addCase("inverse normal", json::object(),
                {{"acklam", table(ends, [&](Real p) { return acklam(p); })},
                 {"moro", table(ends, [&](Real p) { return moro(p); })},
                 {"maddock", table(ends, [&](Real p) { return maddockInverse(p); })}});

    const NormalDistribution density, shiftedDensity(3.0, 2.0);
    const CumulativeNormalDistribution cumulative, shiftedCumulative(3.0, 2.0);
    const std::vector<Real> far = {-infinity, -QL_MAX_REAL, -1.0e200, -40.0, -38.0, -20.0, -10.0, -6.0, -5.61, -5.6, -1.0, 0.0,
                                   1.0, 6.0, 8.5, 10.0, 20.0, 37.0, 38.0, 40.0, 1.0e200, QL_MAX_REAL, infinity, undefined};
    out.addCase("normal", json::object(),
                {{"density", table(far, [&](Real x) { return density(x); })},
                 {"density_derivative", table(far, [&](Real x) { return density.derivative(x); })},
                 {"shifted_density_derivative", table(far, [&](Real x) { return shiftedDensity.derivative(x); })},
                 {"cumulative", table(far, [&](Real x) { return cumulative(x); })},
                 {"shifted_cumulative", table(far, [&](Real x) { return shiftedCumulative(x); })},
                 {"cumulative_derivative", table(far, [&](Real x) { return cumulative.derivative(x); })},
                 {"maddock_cumulative", table(far, [&](Real x) { return maddock(x); })}});

    const std::vector<Real> sigmas = {0.0, -1.0, -0.0123456789, undefined};
    out.addCase("sigma", json::object(),
                {{"density", table(sigmas, [](Real s) { return NormalDistribution(0.0, s)(0.3); })},
                 {"cumulative", table(sigmas, [](Real s) { return CumulativeNormalDistribution(0.0, s)(0.3); })},
                 {"acklam", table(sigmas, [](Real s) { return InverseCumulativeNormal(0.0, s)(0.3); })},
                 {"moro", table(sigmas, [](Real s) { return MoroInverseCumulativeNormal(0.0, s)(0.3); })},
                 {"maddock", table(sigmas, [](Real s) { MaddockCumulativeNormal f(0.0, s); return 0.0; })},
                 {"maddock_inverse", table(sigmas, [](Real s) { MaddockInverseCumulativeNormal f(0.0, s); return 0.0; })}});

    // Boost has exact formulas for 1, 2 and 4 degrees of freedom, one of its own for 6 and changes to the normal
    // distribution from 2^28 on; close to 0.5 the formula for 4 loses half of the digits.
    const std::vector<Real> y = {0.0, 1.0, -0.5 * QL_EPSILON, -2.0 * QL_EPSILON, -0.1, 1.1, 1.0 + 40.0 * QL_EPSILON, 1.0 - QL_EPSILON,
                                 1.0 - 60.0 * QL_EPSILON, 1.0e-300, 1.0e-160, 1.0e-100, 1.0e-20, 1.0e-12, 1.0e-10, 1.0e-9, 1.0e-8,
                                 1.0e-6, 1.0e-4, 0.001, 0.01, 0.05, 0.1, 0.25, 0.3, 0.4, 0.49, 0.4999, 0.5 - 1.0e-7, 0.5 - 1.0e-10,
                                 0.5, 0.5 + 1.0e-10, 0.5 + 1.0e-7, 0.51, 0.6, 0.75, 0.9, 0.99, 0.999, 1.0 - 1.0e-4, 1.0 - 1.0e-6,
                                 1.0 - 1.0e-8, 1.0 - 1.0e-9, 1.0 - 1.0e-10, 1.0 - 1.0e-12, undefined};
    for (const Integer n : {1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 19, 20, 30, 60, 100, 1000, 100000, 268435456, 268435457, 2000000000}) {
        const InverseCumulativeStudent inverse(n);
        out.addCase("inverse student " + std::to_string(n), {{"n", n}},
                    {{"inverse", table(y, [&](Real p) { return inverse(p); })}});
    }
    const std::vector<Real> freedom = {0.0, -1.0, 1.0};
    out.addCase("degrees of freedom", json::object(),
                {{"density", table(freedom, [](Real n) { return StudentDistribution(Integer(n))(0.3); })},
                 {"cumulative", table(freedom, [](Real n) { return CumulativeStudentDistribution(Integer(n))(0.3); })},
                 {"inverse", table(freedom, [](Real n) { return InverseCumulativeStudent(Integer(n))(0.3); })}});

    const std::vector<Real> rhos = {-1.1, -1.0, 1.0, 1.1, 1.23456789, undefined, infinity, -infinity};
    out.addCase("bivariate student", json::object(),
                {{"rho", table(rhos, [](Real rho) { return BivariateCumulativeStudentDistribution(5, rho)(0.3, -0.2); })},
                 {"no freedom", attempt([] { return BivariateCumulativeStudentDistribution(0, 0.0)(0.3, -0.2); })}});

    json poisson = json::array();
    for (const Real lambda : {0.5, 1.0, 4.0})
        poisson.push_back({lambda, table({-1.0e-20, 0.0, 1.0e-300, 1.0e-17, 0.1, 0.5, 0.9, 0.99, 1.0, 1.0 + QL_EPSILON, 1.1, -0.1, undefined},
                                         [&](Real p) { return InverseCumulativePoisson(lambda)(p); })});
    out.addCase("poisson", json::object(),
                {{"inverse", poisson},
                 {"mu", table({-1.0, -0.0123456789, 0.0, undefined}, [](Real mu) { return PoissonDistribution(mu)(0); })},
                 {"lambda", table({-1.0, 0.0, 1.0}, [](Real lambda) { return InverseCumulativePoisson(lambda)(0.3); })}});

    json pratt = json::array();
    for (const BigNatural n : {1, 5, 51, 1001, 4})
        pratt.push_back({n, table({-infinity, -1.0e3, -200.0, -60.0, -20.0, -9.0, -5.0, -1.0, -1.0e-9, 0.0, 1.0e-9, 1.0, 5.0, 9.0, 20.0, 1.0e3,
                                   infinity, undefined},
                                  [&](Real z) { return PeizerPrattMethod2Inversion(z, n); })});
    out.addCase("peizer pratt", json::object(), {{"values", pratt}});

    out.addCase("binomial", json::object(),
                {{"density_p", table({-0.1, 1.1, 0.0, 1.0, undefined}, [](Real p) { return BinomialDistribution(p, 4)(1); })},
                 {"cumulative_p", table({-0.1, 1.1, 0.0, 1.0, undefined}, [](Real p) { return CumulativeBinomialDistribution(p, 4)(1); })},
                 {"coefficient", attempt([] { return binomialCoefficientLn(2, 3); })}});

    out.write();
    return 0;
}
