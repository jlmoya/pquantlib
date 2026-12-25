// migration-harness/cpp/probes/java/indexes/index_corners_probe.cpp
// What a spread of two swap rates refuses, the names of the business-day conventions, and CDI and zero-inflation
// fixings on curves with extreme rates.

#include <ql/version.hpp>
#include <ql/currencies/america.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/coupons/swapspreadindex.hpp>
#include <ql/indexes/ibor/cdi.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/rebatedexercise.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include <sstream>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json attempt(const std::function<json()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }
}

int main() {
    ReferenceWriter out("indexes/index_corners", QL_VERSION, "index_corners_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;

    const std::vector<BusinessDayConvention> conventions = {
        Following, ModifiedFollowing, Preceding, ModifiedPreceding, Unadjusted, HalfMonthModifiedFollowing, Nearest};
    json names = json::array();
    for (const auto c : conventions) {
        std::ostringstream s;
        s << c;
        names.push_back(s.str());
    }
    out.addCase("conventions", json::object(), names);

    const auto euribor = ext::make_shared<Euribor6M>();
    const auto swap = [&](Natural days, const Currency& currency, const Calendar& calendar, const Period& fixedTenor,
                          BusinessDayConvention convention, const DayCounter& dc) {
        return ext::make_shared<SwapIndex>("Test", 10 * Years, days, currency, calendar, fixedTenor, convention, dc,
                                           euribor);
    };
    const Thirty360 bond(Thirty360::BondBasis);
    const auto base = swap(2, EURCurrency(), TARGET(), 1 * Years, ModifiedFollowing, bond);
    const std::map<std::string, ext::shared_ptr<SwapIndex>> others = {
        {"same", base},
        {"fixing days", swap(3, EURCurrency(), TARGET(), 1 * Years, ModifiedFollowing, bond)},
        {"calendar", swap(2, EURCurrency(), UnitedKingdom(), 1 * Years, ModifiedFollowing, bond)},
        {"currency", swap(2, USDCurrency(), TARGET(), 1 * Years, ModifiedFollowing, bond)},
        {"day counter", swap(2, EURCurrency(), TARGET(), 1 * Years, ModifiedFollowing, Actual360())},
        {"fixed tenor", swap(2, EURCurrency(), TARGET(), 6 * Months, ModifiedFollowing, bond)},
        {"convention", swap(2, EURCurrency(), TARGET(), 1 * Years, Unadjusted, bond)}};
    for (const auto& other : others)
        out.addCase("spread " + other.first, json::object(),
                    attempt([&] { return json(SwapSpreadIndex("Spread", base, other.second).name()); }));

    const std::vector<Date> dates = {Date(16, March, 2016), Date(16, September, 2016)};
    out.addCase("rebates", json::object(), attempt([&] {
                    return json(RebatedExercise(BermudanExercise(dates), std::vector<Real>(3, 1.0)).rebates().size());
                }));
    out.addCase("rebates of an american exercise", json::object(), attempt([&] {
                    return json(
                        RebatedExercise(AmericanExercise(dates[0], dates[1]), std::vector<Real>(2, 1.0)).rebates().size());
                }));
    out.addCase("missing rebate", json::object(),
                attempt([&] { return json(RebatedExercise(BermudanExercise(dates), 1.0).rebate(2)); }));

    for (const Real rate : {0.05, 1000.0, 2000.0, 1.0e6, -1000.0, -2000.0, -1.0e6}) {
        const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, rate, Actual365Fixed()));
        out.addCase("cdi " + std::to_string(int(rate)), {{"rate", rate}},
                    attempt([&] { return json(Cdi(curve).fixing(Date(17, September, 2015))); }));
    }

    for (const Real rate : {0.02, 1.0e60, -0.5, -1.0, -1.5}) {
        std::ostringstream name;
        name << "inflation " << rate;
        out.addCase(name.str(), {{"rate", rate}}, attempt([&] {
                        const Date first(1, July, 2015);
                        const auto curve = ext::make_shared<ZeroInflationCurve>(
                            today, std::vector<Date>{first, Date(1, July, 2025)}, std::vector<Rate>{0.02, rate}, Monthly,
                            Actual365Fixed());
                        const auto index = ext::make_shared<EUHICP>(Handle<ZeroInflationTermStructure>(curve));
                        index->addFixing(first, 100.0, true);
                        return json(index->fixing(Date(1, July, 2024)));
                    }));
    }
    out.write();
    return 0;
}
