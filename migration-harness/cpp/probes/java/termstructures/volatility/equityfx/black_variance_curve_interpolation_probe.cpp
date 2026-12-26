// BlackVarianceCurve after a call of setInterpolation, inside its dates and after them.

#include <ql/version.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancecurve.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../../common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

int main() {
    ReferenceWriter out("termstructures/volatility/equityfx/black_variance_curve_interpolation", QL_VERSION,
                        "black_variance_curve_interpolation_probe");

    const Date today(15, January, 2026);
    const std::vector<int> days = {90, 200, 365, 730};
    std::vector<Date> dates;
    for (int d : days)
        dates.push_back(today + d);
    const std::vector<Real> times = {0.0, 0.1, 90 / 365.0, 0.4, 0.75, 1.0, 1.5, 2.0, 2.5};

    const std::vector<Volatility> vols = {0.25, 0.22, 0.20, 0.21};
    BlackVarianceCurve curve(today, dates, vols, Actual365Fixed());
    curve.setInterpolation(Cubic(CubicInterpolation::Spline, false, CubicInterpolation::SecondDerivative, 0.0,
                                 CubicInterpolation::SecondDerivative, 0.0));
    json variances = json::array();
    for (Time t : times)
        variances.push_back(curve.blackVariance(t, 100.0, true));
    out.addCase("natural spline", json{{"days", days}, {"vols", vols}, {"times", times}}, variances);

    out.write();
    return 0;
}
