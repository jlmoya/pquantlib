// migration-harness/cpp/probes/java/termstructures/inflation/swap_helpers_probe.cpp
// The swaps in the helpers of inflation curves: their values, which are not discounted for a zero-coupon swap, and
// whom the helpers tell when the evaluation date moves.

#include <ql/version.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/inflationhelpers.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015);

    struct Flag : Observer {
        bool up = false;
        void update() override { up = true; }
    };

    template <class Curve>
    ext::shared_ptr<Curve> curve() {
        return ext::make_shared<Curve>(today,
                                       std::vector<Date>{Date(1, June, 2015), Date(1, June, 2018), Date(1, June, 2026)},
                                       std::vector<Rate>{0.01, 0.03, 0.02}, Monthly, Actual365Fixed());
    }

}

int main() {
    ReferenceWriter out("termstructures/inflation/swap_helpers", QL_VERSION, "swap_helpers_probe");
    const Handle<Quote> quote{ext::make_shared<SimpleQuote>(0.02)};
    const DayCounter dayCounter = Thirty360(Thirty360::BondBasis);
    const Date end(16, September, 2020);

    const auto addCase = [&](const std::string& name, const Date& start, Integer move, const auto& helper,
                             const auto& curve, const auto& values) {
        helper->setTermStructure(curve.get());
        Flag flag;
        flag.registerWith(helper);
        Settings::instance().evaluationDate() = today + move;
        json expected = {{"told", flag.up}};
        expected["start"] = helper->swap()->startDate().serialNumber();
        const auto tried = [&](const auto& f) {
            try {
                return json(f());
            } catch (std::exception& e) {
                return json{{"error", e.what()}};
            }
        };
        expected["implied"] = tried([&] { return helper->impliedQuote(); });
        expected["values"] = tried([&] { return values(*helper->swap()); });
        out.addCase(name + (start == Date() ? "" : "/started") + "/" + std::to_string(move),
                    {{"start", start.serialNumber()}, {"move", move}}, expected);
        Settings::instance().evaluationDate() = today;
    };

    for (const Date& start : {Date(), Date(16, September, 2015)})
        for (Integer move : {0, 1, 40, 2000}) {
            if (start == Date() && move == 2000)
                continue; // the swap would start after its end
            Settings::instance().evaluationDate() = today;
            const auto level = ext::make_shared<EUHICP>();
            const auto rate = ext::make_shared<YYEUHICP>();
            for (Month month : {May, June, July, August}) {
                level->addFixing(Date(1, month, 2015), 100.0 + month, true);
                rate->addFixing(Date(1, month, 2015), 0.01, true);
            }
            const Handle<YieldTermStructure> nominal(ext::make_shared<FlatForward>(today, 0.04, Actual365Fixed()));
            addCase("zero", start, move,
                    start == Date() ?
                        ext::make_shared<ZeroCouponInflationSwapHelper>(quote, 3 * Months, end, TARGET(),
                                                                        ModifiedFollowing, dayCounter, level, CPI::Flat) :
                        ext::make_shared<ZeroCouponInflationSwapHelper>(quote, 3 * Months, start, end, TARGET(),
                                                                        ModifiedFollowing, dayCounter, level, CPI::Flat),
                    curve<ZeroInflationCurve>(), [](const ZeroCouponInflationSwap& swap) {
                        return std::vector<Real>{swap.fixedLegNPV(), swap.inflationLegNPV(), swap.legBPS(0)};
                    });
            addCase("yoy", start, move,
                    start == Date() ?
                        ext::make_shared<YearOnYearInflationSwapHelper>(quote, 3 * Months, end, TARGET(),
                                                                        ModifiedFollowing, dayCounter, rate, CPI::Flat,
                                                                        nominal) :
                        ext::make_shared<YearOnYearInflationSwapHelper>(quote, 3 * Months, start, end, TARGET(),
                                                                        ModifiedFollowing, dayCounter, rate, CPI::Flat,
                                                                        nominal),
                    curve<YoYInflationCurve>(), [](const YearOnYearInflationSwap& swap) {
                        return std::vector<Real>{swap.fixedLegNPV(), swap.yoyLegNPV(), swap.legBPS(0)};
                    });
        }
    out.write();
    return 0;
}
