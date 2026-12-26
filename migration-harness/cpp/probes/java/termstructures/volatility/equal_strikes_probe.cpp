// migration-harness/cpp/probes/termstructures/volatility/equal_strikes_probe.cpp
// Interpolated smile sections with equal strikes, which C++ takes, and with unsorted ones, which it does not.

#include <ql/version.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/interpolatedsmilesection.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    template <class Interpolator>
    void add(ReferenceWriter& out, const std::string& kind, const Interpolator& interpolator) {
        const std::vector<std::pair<std::string, std::vector<Rate>>> strikes = {
            {"twice", {0.01, 0.02, 0.02, 0.03, 0.04}},
            {"three times", {0.01, 0.02, 0.02, 0.02, 0.04}},
            {"at the start", {0.01, 0.01, 0.02, 0.03, 0.04}},
            {"at the end", {0.01, 0.02, 0.03, 0.04, 0.04}},
            {"unsorted", {0.01, 0.03, 0.02, 0.03, 0.04}},
        };
        const std::vector<Real> deviations = {0.30, 0.25, 0.22, 0.24, 0.27};
        for (const auto& [name, k] : strikes)
            for (bool flat : {false, true}) {
                json expected = json::array();
                try {
                    const InterpolatedSmileSection<Interpolator> smile(2.0, k, deviations, 0.025, interpolator, Actual365Fixed(),
                                                                       ShiftedLognormal, 0.0, flat);
                    for (Rate x : {0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05})
                        expected.push_back({x, smile.volatility(x), smile.variance(x)});
                } catch (const std::exception& e) {
                    expected = e.what();
                }
                out.addCase(kind + ", " + name + (flat ? ", flat" : ""),
                            {{"kind", kind}, {"strikes", k}, {"deviations", deviations}, {"flat", flat}}, expected);
            }
    }

}

int main() {
    ReferenceWriter out("termstructures/volatility/equal_strikes", QL_VERSION, "equal_strikes_probe");
    Settings::instance().evaluationDate() = Date(16, September, 2015);
    add(out, "Linear", Linear());
    add(out, "Cubic", Cubic(CubicInterpolation::Spline, false, CubicInterpolation::SecondDerivative, 0.0,
                            CubicInterpolation::SecondDerivative, 0.0));
    out.write();
    return 0;
}
