// The inflation volatility surfaces: volatility and total variance for a date and for a tenor, with their own
// observation lag and with another one, and what they refuse.

#include <functional>

#include <ql/settings.hpp>
#include <ql/termstructures/volatility/inflation/constantcpivolatility.hpp>
#include <ql/termstructures/volatility/inflation/yoyinflationoptionletvolatilitystructure.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "common.hpp"

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    json outcome(const std::function<Real()>& f) {
        try {
            return f();
        } catch (std::exception& e) {
            return e.what();
        }
    }

    template <class Surface>
    json values(const Surface& s) {
        json result = json::array();
        for (const Period& lag : {Period(-1, Days), Period(2, Months)}) {
            for (const Period& tenor : {Period(1, Months), Period(18, Months), Period(5, Years), Period(-1, Years)}) {
                const Date d = s.optionDateFromTenor(tenor);
                result.push_back({outcome([&] { return s.volatility(d, 0.02, lag); }),
                                  outcome([&] { return s.volatility(tenor, 0.02, lag); }),
                                  outcome([&] { return s.totalVariance(d, 0.02, lag); }),
                                  outcome([&] { return s.totalVariance(tenor, 0.02, lag); })});
            }
        }
        return result;
    }
}

int main() {
    jqml_harness::ReferenceWriter out("termstructures/volatility/inflation/tenors", QL_VERSION,
                                      "inflation_volatility_tenors_probe");
    Settings::instance().evaluationDate() = Date(16, September, 2015);
    const Period lag(3, Months);
    for (const bool interpolated : {false, true}) {
        const ConstantCPIVolatility cpi(0.12, 2, TARGET(), ModifiedFollowing, Actual365Fixed(), lag, Monthly, interpolated);
        const ConstantYoYOptionletVolatility yoy(0.09, 2, TARGET(), ModifiedFollowing, Actual365Fixed(), lag, Monthly,
                                                 interpolated, -0.03, 0.05);
        out.addCase(interpolated ? "interpolated" : "not interpolated",
                    json{{"tenors", {"1M", "18M", "5Y", "-1Y"}}, {"lags", {"-1D", "2M"}}},
                    json{{"cpi", values(cpi)},
                         {"yoy", values(yoy)},
                         {"high strike", outcome([&] { return yoy.volatility(Period(1, Years), 0.0625); })},
                         {"high strike, extrapolated",
                          outcome([&] { return yoy.volatility(Period(1, Years), 0.0625, Period(-1, Days), true); })}});
    }
    out.write();
    return 0;
}
