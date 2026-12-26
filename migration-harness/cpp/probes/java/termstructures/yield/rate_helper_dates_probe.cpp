// migration-harness/cpp/probes/termstructures/yield/rate_helper_dates_probe.cpp
// The dates of deposit, FRA, BMA, vanilla, overnight-indexed and multiple-resets swap rate helpers for every evaluation date in
// 2026, as serial numbers, and what these helpers and the overnight future helper refuse.

#include <ql/version.hpp>
#include <ql/experimental/termstructures/overnightindexedfundingratehelper.hpp>
#include <ql/indexes/bmaindex.hpp>
#include <ql/indexes/ibor/corra.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/sonia.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/inflationhelpers.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/multipleresetsswaphelper.hpp>
#include <ql/termstructures/yield/oisratehelper.hpp>
#include <ql/termstructures/yield/overnightindexfutureratehelper.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/jointcalendar.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("termstructures/yield/rate_helper_dates", QL_VERSION, "rate_helper_dates_probe");

    typedef std::function<ext::shared_ptr<RateHelper>()> Factory;
    const auto euribor3m = ext::make_shared<Euribor3M>();
    const auto usdLibor3m = ext::make_shared<USDLibor>(3 * Months);
    const Handle<Quote> quote(ext::make_shared<SimpleQuote>(0.03));
    const Calendar us = UnitedStates(UnitedStates::Settlement);
    const Calendar joint = JointCalendar(BMAIndex().fixingCalendar(), usdLibor3m->fixingCalendar());

    const auto bma = [&](const Calendar& calendar, const ext::shared_ptr<IborIndex>& libor) {
        return ext::make_shared<BMASwapRateHelper>(quote, 5 * Years, 3, calendar, 3 * Months, Following, Actual360(),
                                                   ext::make_shared<BMAIndex>(), libor);
    };
    const auto resets = [&](const ext::shared_ptr<IborIndex>& index, const Period& tenor, Size n) {
        return ext::make_shared<MultipleResetsSwapRateHelper>(2, tenor, quote, index, n);
    };
    const auto swap = [&](Natural settlementDays) {
        return ext::make_shared<SwapRateHelper>(quote, 2 * Years, euribor3m->fixingCalendar(), Annual, Following,
                                                Actual360(), euribor3m, Handle<Quote>(), 0 * Days,
                                                Handle<YieldTermStructure>(), settlementDays);
    };
    const auto ois = [&](Natural settlementDays, const Period& tenor, const ext::shared_ptr<OvernightIndex>& index,
                         Integer lag) {
        return ext::make_shared<OISRateHelper>(settlementDays, tenor, quote, index, Handle<YieldTermStructure>(), true,
                                               lag);
    };

    const std::vector<std::pair<std::string, Factory>> dates = {
        {"deposit/Euribor3M", [&] { return ext::make_shared<DepositRateHelper>(quote, euribor3m); }},
        {"deposit/USDLibor3M", [&] { return ext::make_shared<DepositRateHelper>(quote, usdLibor3m); }},
        {"deposit/Sofr", [&] { return ext::make_shared<DepositRateHelper>(quote, ext::make_shared<Sofr>()); }},
        {"fra/USDLibor3M", [&] { return ext::make_shared<FraRateHelper>(quote, 3, usdLibor3m); }},
        {"fra/USDLibor3M/par",
         [&] {
             return ext::make_shared<FraRateHelper>(quote, 3 * Months, usdLibor3m, Pillar::LastRelevantDate, Date(),
                                                    false);
         }},
        {"fra/imm", [&] { return ext::make_shared<FraRateHelper>(quote, 1, 2, euribor3m); }},
        {"bma/joint", [&] { return bma(joint, usdLibor3m); }},
        {"bma/US", [&] { return bma(us, usdLibor3m); }},
        {"swap/Euribor3M/index", [&] { return swap(Null<Natural>()); }},
        {"swap/Euribor3M/2days", [&] { return swap(2); }},
        {"ois/Estr", [&] { return ois(2, 1 * Years, ext::make_shared<Estr>(), 0); }},
        {"ois/Sofr", [&] { return ois(2, 2 * Years, ext::make_shared<Sofr>(), 2); }},
        {"ois/Sonia", [&] { return ois(Null<Natural>(), 6 * Months, ext::make_shared<Sonia>(), 0); }},
        {"ois/Corra", [&] { return ois(Null<Natural>(), 3 * Months, ext::make_shared<Corra>(), 1); }},
        {"multiple_resets/Euribor3M/2Y", [&] { return resets(euribor3m, 2 * Years, 2); }},
        {"multiple_resets/Euribor3M/5Y", [&] { return resets(euribor3m, 5 * Years, 4); }},
        {"multiple_resets/USDLibor1M/1Y", [&] { return resets(ext::make_shared<USDLibor>(1 * Months), 1 * Years, 3); }},
    };
    for (const auto& [name, make] : dates) {
        json rows = json::array();
        for (Date d(1, January, 2026); d <= Date(31, December, 2026); ++d) {
            Settings::instance().evaluationDate() = d;
            const auto helper = make();
            std::ostringstream row;
            row << d.serialNumber() << ' ' << helper->earliestDate().serialNumber() << ' '
                << helper->maturityDate().serialNumber() << ' ' << helper->latestRelevantDate().serialNumber() << ' '
                << helper->pillarDate().serialNumber() << ' ' << helper->latestDate().serialNumber();
            rows.push_back(row.str());
        }
        out.addCase("dates/" + name,
                    json{{"columns", "evaluationDate earliestDate maturityDate latestRelevantDate pillarDate latestDate"}},
                    json{{"rows", rows}});
    }

    // what is refused
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto curve = ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed());
    const Handle<YieldTermStructure> forwarding(curve);
    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase("error/" + name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase("error/" + name, json::object(), e.what());
        }
    };
    const Date start(16, December, 2015), end(16, March, 2016);
    const auto future = [&](Pillar::Choice pillar, const Date& date) {
        return ext::make_shared<OvernightIndexFutureRateHelper>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(97.0)), start, end, ext::make_shared<Estr>(), Handle<Quote>(),
            RateAveraging::Compound, pillar, date);
    };
    const auto oisPillar = [&](const Date& date) {
        return ext::make_shared<OISRateHelper>(2, 1 * Years, quote, ext::make_shared<Estr>(),
                                               Handle<YieldTermStructure>(), false, 0, Following, Annual, Calendar(),
                                               0 * Days, 0.0, Pillar::CustomDate, date);
    };
    const std::vector<std::pair<std::string, Factory>> without = {
        {"deposit", [&] { return ext::make_shared<DepositRateHelper>(quote, euribor3m); }},
        {"fra", [&] { return ext::make_shared<FraRateHelper>(quote, 3, euribor3m); }},
        {"bma", [&] { return bma(joint, usdLibor3m); }},
        {"bma with a Libor curve", [&] { return bma(joint, ext::make_shared<USDLibor>(3 * Months, forwarding)); }},
        {"ois", [&] { return ois(2, 1 * Years, ext::make_shared<Estr>(), 0); }},
        {"multiple resets", [&] { return resets(euribor3m, 2 * Years, 2); }},
    };
    for (const auto& [name, make] : without) {
        const auto helper = make();
        refused(name + " without a curve", [&] { helper->impliedQuote(); });
        helper->setTermStructure(curve.get());
        refused(name + " on a curve", [&] { helper->impliedQuote(); });
    }
    refused("overnight future: pillar too early", [&] { future(Pillar::CustomDate, start - 1); });
    refused("overnight future: pillar too late", [&] { future(Pillar::CustomDate, end + 1); });
    refused("ois: pillar too early", [&] { oisPillar(today); });
    refused("ois: pillar too late", [&] { oisPillar(today + 2 * Years); });

    // a custom pillar date is asked for, but not given
    const Date none;
    const Calendar target = euribor3m->fixingCalendar();
    refused("fra: no pillar date", [&] {
        FraRateHelper(quote, 3, euribor3m, Pillar::CustomDate, none);
    });
    refused("swap: no pillar date", [&] {
        SwapRateHelper(quote, 2 * Years, target, Annual, Following, Actual360(), euribor3m, Handle<Quote>(), 0 * Days,
                       Handle<YieldTermStructure>(), Null<Natural>(), Pillar::CustomDate, none);
    });
    refused("ois: no pillar date", [&] { oisPillar(none); });
    refused("overnight future: no pillar date", [&] { future(Pillar::CustomDate, none); });
    refused("funding: no pillar date", [&] {
        OvernightIndexedFundingRateHelper(0.003, 1 * Years, 2, target, Following, false,
                                          ext::make_shared<Estr>(forwarding), 3 * Months, Actual360(), 0, false,
                                          DateGeneration::Backward, Pillar::CustomDate, none);
    });
    for (const auto& [name, interpolation] : {std::pair<std::string, CPI::InterpolationType>{"flat", CPI::Flat},
                                              std::pair<std::string, CPI::InterpolationType>{"linear", CPI::Linear}}) {
        const auto type = interpolation;
        refused("zero inflation, " + name + ": no pillar date", [&] {
            ZeroCouponInflationSwapHelper(quote, 3 * Months, today + 2 * Years, target, Following, Actual360(),
                                          ext::make_shared<EUHICP>(), type, Pillar::CustomDate, none);
        });
        refused("yoy inflation, " + name + ": no pillar date", [&] {
            YearOnYearInflationSwapHelper(quote, 3 * Months, today + 2 * Years, target, Following, Actual360(),
                                          ext::make_shared<YoYInflationIndex>(ext::make_shared<EUHICP>()), type,
                                          forwarding, Pillar::CustomDate, none);
        });
    }
    refused("multiple resets: odd number", [&] { resets(euribor3m, 9 * Months, 2); });
    out.write();
    return 0;
}
