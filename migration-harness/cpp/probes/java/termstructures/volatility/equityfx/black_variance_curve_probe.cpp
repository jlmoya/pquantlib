// BlackVarianceCurve as built, without a call of setInterpolation, inside its dates and after them for each kind of
// time extrapolation.

#include <ql/version.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancecurve.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../../common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

int main() {
    ReferenceWriter out("termstructures/volatility/equityfx/black_variance_curve", QL_VERSION, "black_variance_curve_probe");

    const Date today(15, January, 2026);
    const std::vector<int> days = {90, 200, 365, 730};
    std::vector<Date> dates;
    for (int d : days)
        dates.push_back(today + d);
    const std::vector<Real> times = {0.0, 0.1, 90 / 365.0, 0.4, 0.75, 1.0, 1.5, 2.0, 2.5, 7.0};

    const std::vector<std::pair<std::string, std::vector<Volatility>>> vols = {
        {"increasing", {0.25, 0.22, 0.20, 0.21}}, {"decreasing", {0.25, 0.22, 0.20, 0.10}}};
    const std::vector<std::pair<std::string, BlackVolTimeExtrapolation::Type>> types = {
        {"FlatVolatility", BlackVolTimeExtrapolation::FlatVolatility},
        {"UseInterpolator", BlackVolTimeExtrapolation::UseInterpolator},
        {"LinearVariance", BlackVolTimeExtrapolation::LinearVariance}};

    for (const auto& [name, v] : vols) {
        for (const auto& [typeName, type] : types) {
            BlackVarianceCurve curve(today, dates, v, Actual365Fixed(), false, type);
            json variances = json::array();
            for (Time t : times) {
                try {
                    variances.push_back(curve.blackVariance(t, 100.0, true));
                } catch (const Error&) {
                    variances.push_back(nullptr);
                }
            }
            out.addCase(name + "/" + typeName,
                        json{{"days", days}, {"vols", v}, {"type", typeName}, {"times", times}},
                        json{{"variances", variances}});
        }
    }

    out.write();
    return 0;
}
