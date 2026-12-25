// migration-harness/cpp/probes/v143_ts_cmscalibration/probe.cpp
//
// What of CmsMarketCalibration (ql/termstructures/volatility/swaption/
// cmsmarketcalibration.{hpp,cpp}) can be compared without a swaption volatility
// cube that recalibrates: the four parameter transformations, and how compute()
// runs the optimizer and measures the error, here with residuals of this probe
// in the place of the errors of the CMS market.
//
// Emits JSON on stdout; redirect to references/v143/ts/cmscalibration.json.

#include <ql/math/optimization/constraint.hpp>
#include <ql/math/optimization/costfunction.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/math/optimization/problem.hpp>
#include <ql/math/optimization/simplex.hpp>
#include <ql/termstructures/volatility/swaption/cmsmarketcalibration.hpp>

#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace QuantLib;

namespace {

    void print(Real v) {
        if (std::isfinite(v))
            std::cout << v;
        else
            std::cout << "\"" << (std::isnan(v) ? "nan" : v > 0 ? "inf" : "-inf") << "\"";
    }

    void transform(const char* name, Real (*f)(Real), const std::vector<Real>& xs, bool last = false) {
        std::cout << "    \"" << name << "\": [";
        for (Size i = 0; i < xs.size(); ++i) {
            std::cout << (i == 0 ? "[" : ", [") << xs[i] << ", ";
            print(f(xs[i]));
            std::cout << "]";
        }
        std::cout << (last ? "]\n" : "],\n");
    }

    const Array target = {0.04, 0.5, 0.4, -0.2};

    Array distance(const Array& x) { return x - target; }

    // six points of a exp(-b t) + c, with weights
    Array decay(const Array& x) {
        const Array t = {0.5, 1.0, 2.0, 5.0, 7.0, 10.0};
        const Array y = {0.012, 0.0112, 0.0095, 0.0071, 0.0063, 0.0060};
        const Array w = {1.0, 1.0, 2.0, 1.0, 0.5, 0.25};
        Array r(6);
        for (Size i = 0; i < 6; ++i)
            r[i] = std::sqrt(w[i]) * (x[0] * std::exp(-x[1] * t[i]) + x[2] - y[i]);
        return r;
    }

    Array cosine(const Array& x) { return Array(1, std::cos(x[0]) - 0.3); }

    void fit(const std::string& residuals, const std::string& method, Size maxIterations, const Array& guess,
             bool& first) {
        std::function<Array(const Array&)> f = residuals == "distance" ? distance :
                                               residuals == "decay"    ? decay :
                                                                         cosine;
        SimpleCostFunction<std::function<Array(const Array&)>> cost(f);
        const EndCriteria endCriteria(maxIterations, maxIterations / 2, 1.0e-8, 1.0e-8, 1.0e-8);
        ext::shared_ptr<OptimizationMethod> optimizer;
        if (method == "LevenbergMarquardt")
            optimizer = ext::make_shared<LevenbergMarquardt>();
        else
            optimizer = ext::make_shared<Simplex>(0.05);
        // the steps of CmsMarketCalibration::compute
        NoConstraint constraint;
        Problem problem(cost, constraint, guess);
        const EndCriteria::Type type = optimizer->minimize(problem, endCriteria);
        const Array result = problem.currentValue();
        const Real error = cost.value(result);
        std::cout << (first ? "" : ",") << "\n    {\"residuals\": \"" << residuals << "\", \"method\": \"" << method
                  << "\", \"max_iterations\": " << maxIterations << ", \"guess\": [";
        first = false;
        for (Size i = 0; i < guess.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << guess[i];
        std::cout << "], \"result\": [";
        for (Size i = 0; i < result.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << result[i];
        std::cout << "], \"error\": " << error << ", \"end_criteria\": " << Integer(type) << "}";
    }
}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"transformations\": {\n";
    transform("beta_direct", CmsMarketCalibration::betaTransformDirect,
              {-12.0, -10.0, -9.9999, -3.7, -1.0, -0.3, -1.0e-4, 0.0, 1.0e-4, 0.05, 0.4, 0.83, 1.7, 3.0, 3.71, 3.72, 5.0,
               10.0, 30.0});
    transform("beta_inverse", CmsMarketCalibration::betaTransformInverse,
              {0.0, 1.0e-6, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999999, 1.0, 1.2, -0.1});
    transform("reversion_direct", CmsMarketCalibration::reversionTransformDirect,
              {-0.01, 0.0, 1.0e-6, 0.0003, 0.01, 0.2, 1.0, 4.0});
    transform("reversion_inverse", CmsMarketCalibration::reversionTransformInverse,
              {-0.1, 0.0, 0.001, 0.017, 0.1, 0.5, 1.0, 2.0}, true);
    std::cout << "  },\n  \"fits\": [";
    bool first = true;
    fit("distance", "LevenbergMarquardt", 1000, {0.05, 0.4, 0.3, -0.1}, first);
    fit("distance", "Simplex", 1000, {0.05, 0.4, 0.3, -0.1}, first);
    fit("decay", "LevenbergMarquardt", 1000, {0.01, 0.3, 0.004}, first);
    fit("decay", "LevenbergMarquardt", 4, {0.01, 3.0, 0.004}, first);
    fit("decay", "Simplex", 1000, {0.01, 0.3, 0.004}, first);
    fit("cosine", "LevenbergMarquardt", 1000, {0.8}, first);
    std::cout << "\n  ]\n}\n";
    return 0;
}
