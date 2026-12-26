// migration-harness/cpp/probes/experimental/callablebonds/volatility_structure_probe.cpp
// Volatilities of callable bonds by date and by tenor, and what they refuse.

#include <ql/version.hpp>
#include <ql/experimental/callablebonds/callablebondconstantvol.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    // A surface up to 10 years of bond tenor and strikes from 1% to 10%, with 0.1 + time / 100 + length / 1000 + strike.
    class Surface : public CallableBondVolatilityStructure {
      public:
        Surface(const Date& reference, BusinessDayConvention bdc)
        : CallableBondVolatilityStructure(reference, TARGET(), Actual365Fixed(), bdc) {}
        Date maxDate() const override { return referenceDate() + 5 * Years; }
        const Period& maxBondTenor() const override { return maxTenor_; }
        Rate minStrike() const override { return 0.01; }
        Rate maxStrike() const override { return 0.10; }

      protected:
        ext::shared_ptr<SmileSection> smileSectionImpl(Time t, Time length) const override {
            return ext::make_shared<FlatSmileSection>(t, volatilityImpl(t, length, 0.0), Actual365Fixed());
        }
        Volatility volatilityImpl(Time t, Time length, Rate k) const override {
            return 0.1 + t / 100.0 + length / 1000.0 + k;
        }

      private:
        Period maxTenor_ = 10 * Years;
    };

}

int main() {
    ReferenceWriter out("experimental/callablebonds/volatility_structure", QL_VERSION, "volatility_structure_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Surface surface(today, ModifiedFollowing);
    const Date saturday(17, September, 2016), option(29, January, 2016);

    const auto dates = [&](const std::string& name, const Date& d, const Period& tenor) {
        const auto times = surface.convertDates(d, tenor);
        out.addCase(name, json::object(),
                    {times.first, times.second, surface.volatility(d, tenor, 0.03), surface.blackVariance(d, tenor, 0.03),
                     surface.smileSection(d, tenor)->volatility(0.03)});
    };
    dates("dates 1M", option, 1 * Months);
    dates("dates 3M", option, 3 * Months);
    dates("dates 1Y", option, 1 * Years);
    dates("dates 10Y", option, 10 * Years);
    dates("dates from a Saturday", saturday, 1 * Years);
    dates("dates 2W", saturday, 2 * Weeks);

    const auto tenors = [&](const std::string& name, const Period& start, const Period& tenor) {
        out.addCase(name, json::object(),
                    {surface.volatility(start, tenor, 0.03), surface.blackVariance(start, tenor, 0.03),
                     surface.smileSection(start, tenor)->volatility(0.03)});
    };
    tenors("tenors 1Y 5Y", 1 * Years, 5 * Years);
    tenors("tenors 8M 1M", 8 * Months, 1 * Months);
    out.addCase("limits", json::object(), {surface.maxBondLength(), surface.maxTime()});

    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase(name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    refused("refused negative tenor", [&] { surface.volatility(option, -1 * Years, 0.03); });
    refused("refused no tenor", [&] { surface.volatility(option, 0 * Days, 0.03); });
    refused("refused negative tenor for a smile", [&] { surface.smileSection(option, -3 * Months); });
    refused("refused no tenor for times", [&] { surface.convertDates(option, 0 * Months); });
    refused("refused long tenor", [&] { surface.volatility(option, 11 * Years, 0.03); });
    refused("refused long tenor in months", [&] { surface.volatility(option, 121 * Months, 0.03); });
    refused("refused undecidable tenor", [&] { surface.volatility(option, 3652 * Days, 0.03); });
    refused("refused low strike", [&] { surface.volatility(option, 1 * Years, 0.0012345678); });
    refused("refused high strike", [&] { surface.volatility(option, 1 * Years, 0.2); });
    refused("refused early option", [&] { surface.volatility(today - 30, 1 * Years, 0.03); });
    refused("refused late option", [&] { surface.volatility(today + 6 * Years, 1 * Years, 0.03); });
    refused("refused negative length", [&] { surface.volatility(1.0, -0.5, 0.03); });
    refused("refused long length", [&] { surface.volatility(1.0, 12.3456789, 0.03); });
    refused("refused tenor before strike", [&] { surface.volatility(option, 11 * Years, 0.2); });
    out.addCase("extrapolated", json::object(),
                {surface.volatility(option, 11 * Years, 0.2, true), surface.volatility(today + 6 * Years, 1 * Years, 0.03, true)});

    const CallableBondConstantVolatility constant(today, 0.2, Actual365Fixed());
    refused("refused negative tenor, constant", [&] { constant.volatility(option, -1 * Years, 0.03); });
    refused("refused long tenor, constant", [&] { constant.volatility(option, 101 * Years, 0.03); });
    const auto times = constant.convertDates(saturday, 2 * Years);
    out.addCase("constant", json::object(),
                {times.first, times.second, constant.volatility(saturday, 2 * Years, 0.03),
                 constant.blackVariance(saturday, 2 * Years, 0.03), constant.maxBondLength(), constant.minStrike(),
                 constant.maxStrike()});
    refused("refused option tenor, no calendar", [&] { constant.volatility(3 * Months, 2 * Years, 0.03); });
    const CallableBondConstantVolatility moving(2, TARGET(), 0.2, Actual365Fixed());
    out.addCase("constant, moving", json::object(),
                {moving.volatility(3 * Months, 2 * Years, 0.03), moving.blackVariance(3 * Months, 2 * Years, 0.03)});
    out.write();
    return 0;
}
