// BlackVarianceCurve and BlackVarianceSurface after a call of setInterpolation, inside their dates and strikes and outside of them.

#include <ql/version.hpp>
#include <ql/math/interpolations/bicubicsplineinterpolation.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancecurve.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancesurface.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../../common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

int main() {
    ReferenceWriter out("termstructures/volatility/equityfx/black_variance_interpolation", QL_VERSION,
                        "black_variance_interpolation_probe");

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
    out.addCase("curve", json{{"days", days}, {"vols", vols}, {"times", times}}, variances);

    const std::vector<Real> strikes = {80.0, 95.0, 110.0, 130.0};
    const std::vector<std::vector<Volatility>> grid = {
        {0.30, 0.28, 0.27, 0.26}, {0.24, 0.23, 0.235, 0.23}, {0.20, 0.21, 0.22, 0.225}, {0.22, 0.23, 0.225, 0.23}};
    Matrix matrix(4, 4);
    for (Size i = 0; i < 4; ++i)
        for (Size j = 0; j < 4; ++j)
            matrix[i][j] = grid[i][j];
    BlackVarianceSurface surface(today, NullCalendar(), dates, strikes, matrix, Actual365Fixed());
    surface.setInterpolation<Bicubic>();
    for (Real strike : {70.0, 80.0, 90.0, 104.0, 130.0, 140.0}) {
        json values = json::array();
        for (Time t : times)
            values.push_back(surface.blackVariance(t, strike, true));
        out.addCase("surface/" + std::to_string(int(strike)),
                    json{{"days", days}, {"strikes", strikes}, {"vols", grid}, {"times", times}, {"strike", strike}}, values);
    }

    out.write();
    return 0;
}
