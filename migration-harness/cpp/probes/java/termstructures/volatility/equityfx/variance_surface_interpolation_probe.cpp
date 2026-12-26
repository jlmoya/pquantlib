// migration-harness/cpp/probes/java/termstructures/volatility/equityfx/variance_surface_interpolation_probe.cpp
// BlackVarianceSurface::setInterpolation: variances with the default, with bicubic splines and with the bilinear one again.

#include "../../../common.hpp"
#include <ql/math/interpolations/bicubicsplineinterpolation.hpp>
#include <ql/math/interpolations/bilinearinterpolation.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancesurface.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using jqml_harness::json;

int main() {
    jqml_harness::ReferenceWriter out("termstructures/volatility/equityfx/variance/surface/interpolation", QL_VERSION,
                                      "variance_surface_interpolation_probe");
    const Date today(5, July, 2002);
    const std::vector<int> days{13, 75, 256, 703};
    const std::vector<Real> strikes{3400.0, 4000.0, 4500.0, 5000.0, 7500.0};
    const std::vector<std::vector<Real>> vols{{0.516034, 0.447713, 0.355064, 0.306859},
                                              {0.461866, 0.398092, 0.324680, 0.292785},
                                              {0.420971, 0.361317, 0.303697, 0.282948},
                                              {0.390685, 0.334344, 0.287149, 0.274588},
                                              {0.399925, 0.338895, 0.265509, 0.249665}};
    std::vector<Date> dates;
    for (int d : days)
        dates.push_back(today + d);
    Matrix m(strikes.size(), dates.size());
    for (Size i = 0; i < m.rows(); ++i)
        for (Size j = 0; j < m.columns(); ++j)
            m[i][j] = vols[i][j];
    BlackVarianceSurface surface(today, TARGET(), dates, strikes, m, Actual365Fixed());

    // inside, between today and the first date, on a pillar, and outside in every direction
    const std::vector<std::vector<Real>> points{{0.3, 4200.0}, {0.01, 4600.0}, {75 / 365.0, 4500.0}, {1.5, 7000.0},
                                                {0.5, 3000.0}, {0.5, 9000.0}, {2.5, 4400.0}, {3.0, 8000.0}};
    const auto variances = [&]() {
        std::vector<Real> v;
        for (const auto& p : points)
            v.push_back(surface.blackVariance(p[0], p[1], true));
        return v;
    };
    const auto atStart = variances();
    surface.setInterpolation<Bicubic>();
    const auto bicubic = variances();
    surface.setInterpolation<Bilinear>();
    out.addCase("bicubic", {{"days", days}, {"strikes", strikes}, {"vols", vols}, {"points", points}},
                {{"at_start", atStart}, {"bicubic", bicubic}, {"bilinear", variances()}});
    out.write();
    return 0;
}
