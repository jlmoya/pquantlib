// migration-harness/cpp/probes/java/termstructures/inflation/lagged_rates_probe.cpp
// The deprecated zeroRate and yoyRate that take an observation lag, with and without linear interpolation inside of
// the period, with a seasonality, and out of the range of the curve.

#include <ql/version.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/termstructures/inflation/seasonality.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    template <class F>
    json result(const F& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
    }
}

int main() {
    ReferenceWriter out("java/termstructures/inflation/lagged/rates", QL_VERSION, "lagged_rates_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Date base(1, June, 2015);
    const std::vector<Date> dates = {base, Date(1, June, 2016), Date(1, June, 2018), Date(1, June, 2020)};
    const std::vector<Rate> rates = {0.01, 0.015, 0.022, 0.025};
    const std::vector<Rate> factors = {1.003, 1.001, 0.999, 1.002, 0.998, 1.004, 0.997, 1.0, 1.001, 0.996, 1.002, 0.997};

    QL_DEPRECATED_DISABLE_WARNING
    for (const Frequency frequency : {Monthly, Quarterly}) {
        for (const bool seasonal : {false, true}) {
            const ext::shared_ptr<Seasonality> seasonality =
                seasonal ? ext::make_shared<MultiplicativePriceSeasonality>(Date(1, January, 2015), Monthly, factors) :
                           ext::shared_ptr<Seasonality>();
            const ZeroInflationCurve zero(today, dates, rates, frequency, Actual365Fixed(), seasonality);
            const YoYInflationCurve yoy(today, dates, rates, frequency, Actual365Fixed(), seasonality);
            const std::string curve = std::string(frequency == Monthly ? "monthly" : "quarterly") +
                                      (seasonal ? "/seasonal" : "/plain");
            for (const Date& d : {Date(20, July, 2015), Date(15, September, 2016), Date(29, February, 2020),
                                  Date(1, June, 2020), Date(10, June, 2020), Date(10, September, 2020)}) {
                for (const auto& lag : std::vector<std::pair<std::string, Period>>{
                         {"-1D", Period(-1, Days)}, {"0D", Period(0, Days)}, {"3M", Period(3, Months)}}) {
                    for (const bool linear : {false, true}) {
                        for (const bool extrapolate : {false, true}) {
                            const std::string name = curve + "/" + std::to_string(d.serialNumber()) + "/" + lag.first +
                                                     (linear ? "/linear" : "/flat") + (extrapolate ? "/extrapolate" : "");
                            out.addCase(
                                name,
                                {{"quarterly", frequency == Quarterly}, {"seasonal", seasonal},
                                 {"date", d.serialNumber()}, {"lag", lag.second.length()},
                                 {"months", lag.second.units() == Months}, {"linear", linear},
                                 {"extrapolate", extrapolate}},
                                {{"zero", result([&] { return zero.zeroRate(d, lag.second, linear, extrapolate); })},
                                 {"yoy", result([&] { return yoy.yoyRate(d, lag.second, linear, extrapolate); })}});
                        }
                    }
                }
            }
        }
    }
    QL_DEPRECATED_ENABLE_WARNING
    out.write();
    return 0;
}
