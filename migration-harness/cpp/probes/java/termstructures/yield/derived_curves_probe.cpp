// migration-harness/cpp/probes/termstructures/yield/derived_curves_probe.cpp
// The curves that are built on another one: what they take from it (dates, calendar, settlement days, extrapolation),
// when they are built, after either of them is told to extrapolate, and after their inputs change.

#include <ql/version.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/forwardspreadedtermstructure.hpp>
#include <ql/termstructures/yield/impliedtermstructure.hpp>
#include <ql/termstructures/yield/piecewiseforwardspreadedtermstructure.hpp>
#include <ql/termstructures/yield/piecewisespreadyieldcurve.hpp>
#include <ql/termstructures/yield/piecewisezerospreadedtermstructure.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/termstructures/yield/spreaddiscountcurve.hpp>
#include <ql/termstructures/yield/ultimateforwardtermstructure.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/termstructures/yield/zerospreadedtermstructure.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015), settlement(18, September, 2015);

    struct Market {
        ext::shared_ptr<YieldTermStructure> base;
        std::vector<ext::shared_ptr<SimpleQuote>> spreads = {ext::make_shared<SimpleQuote>(0.001),
                                                             ext::make_shared<SimpleQuote>(0.0035),
                                                             ext::make_shared<SimpleQuote>(0.002)};
        Handle<YieldTermStructure> curve() const { return Handle<YieldTermStructure>(base); }
        std::vector<Handle<Quote>> quotes() const {
            return {Handle<Quote>(spreads[0]), Handle<Quote>(spreads[1]), Handle<Quote>(spreads[2])};
        }
    };

    typedef std::function<ext::shared_ptr<YieldTermStructure>(const Market&)> Factory;

    // ends after five years
    ext::shared_ptr<YieldTermStructure> zeroCurve() {
        return ext::make_shared<InterpolatedZeroCurve<Linear>>(
            std::vector<Date>{settlement, settlement + 1 * Years, settlement + 5 * Years},
            std::vector<Rate>{0.025, 0.028, 0.033}, Actual365Fixed(), UnitedKingdom());
    }

    // never ends, and starts two days after the evaluation date
    ext::shared_ptr<YieldTermStructure> flatCurve() {
        return ext::make_shared<FlatForward>(2, TARGET(), 0.03, Actual360());
    }

    // has another idea of its last time than its day counter
    class LongerThanItLooks : public FlatForward {
      public:
        LongerThanItLooks() : FlatForward(settlement, 0.03, Actual365Fixed()) {}
        Date maxDate() const override { return settlement + 5 * Years; }
        Time maxTime() const override { return 7.0; }
    };

    // The number of notifications depends on the order of the observers, which is that of their addresses.
    struct Listener : public Observer {
        ext::shared_ptr<YieldTermStructure> curve;
        std::set<bool> seen;
        void update() override { seen.insert(curve->allowsExtrapolation()); }
    };

    // without what each notification on the way has put in front
    std::string cause(std::string message) {
        const std::string prefix = "could not notify one or more observers: ";
        while (message.compare(0, prefix.size(), prefix) == 0)
            message.erase(0, prefix.size());
        return message;
    }

    json orError(const std::function<json()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return cause(e.what());
        }
    }

    json state(const YieldTermStructure& c) {
        json s;
        s["extrapolates"] = c.allowsExtrapolation();
        s["reference"] = orError([&] { return json(c.referenceDate().serialNumber()); });
        s["max_date"] = orError([&] { return json(c.maxDate().serialNumber()); });
        s["max_time"] = orError([&] { return json(c.maxTime()); });
        s["day_counter"] = orError([&] { return json(c.dayCounter().name()); });
        s["calendar"] = orError([&] { return json(c.calendar().name()); });
        s["settlement_days"] = orError([&] { return json(c.settlementDays()); });
        s["within"] = orError([&] { return json(c.discount(1.5)); });
        s["beyond"] = orError([&] { return json(c.discount(9.25)); });
        return s;
    }

}

int main() {
    ReferenceWriter out("termstructures/yield/derived_curves", QL_VERSION, "derived_curves_probe");
    Settings::instance().evaluationDate() = today;

    const std::vector<Date> spreadDates = {settlement + 1 * Years, settlement + 3 * Years, settlement + 8 * Years};
    const std::vector<std::pair<std::string, Factory>> derived = {
        {"implied",
         [&](const Market& m) { return ext::make_shared<ImpliedTermStructure>(m.curve(), settlement + 6 * Months); }},
        {"implied_moving", [&](const Market& m) { return ext::make_shared<ImpliedTermStructure>(m.curve(), 5, TARGET()); }},
        {"forward_spreaded",
         [&](const Market& m) { return ext::make_shared<ForwardSpreadedTermStructure>(m.curve(), m.quotes()[0]); }},
        {"zero_spreaded",
         [&](const Market& m) {
             return ext::make_shared<ZeroSpreadedTermStructure>(m.curve(), m.quotes()[0], Compounded, Annual);
         }},
        {"ultimate_forward",
         [&](const Market& m) {
             return ext::make_shared<UltimateForwardTermStructure>(m.curve(), m.quotes()[0], m.quotes()[1], 2 * Years,
                                                                   0.1);
         }},
        {"piecewise_zero_spreaded",
         [&](const Market& m) {
             return ext::make_shared<PiecewiseZeroSpreadedTermStructure>(m.curve(), m.quotes(), spreadDates);
         }},
        {"piecewise_forward_spreaded",
         [&](const Market& m) {
             return ext::make_shared<InterpolatedPiecewiseForwardSpreadedTermStructure<Linear>>(m.curve(), m.quotes(), spreadDates);
         }},
        {"spread_discount",
         [&](const Market& m) {
             return ext::make_shared<SpreadDiscountCurve>(
                 m.curve(), std::vector<Date>{settlement, settlement + 1 * Years, settlement + 8 * Years},
                 std::vector<DiscountFactor>{1.0, 0.99, 0.95});
         }},
        {"piecewise_spread",
         [&](const Market& m) {
             std::vector<ext::shared_ptr<RateHelper>> helpers;
             for (const Integer months : {6, 24})
                 helpers.push_back(ext::make_shared<DepositRateHelper>(
                     Handle<Quote>(m.spreads[months / 24]), months * Months, 2, TARGET(), Following, false,
                     Actual360()));
             return ext::make_shared<PiecewiseSpreadYieldCurve<Discount, LogLinear>>(m.curve(), helpers);
         }},
    };
    const std::vector<std::pair<std::string, std::function<ext::shared_ptr<YieldTermStructure>()>>> bases = {
        {"zero", zeroCurve}, {"flat", flatCurve}, {"longer", [] { return ext::make_shared<LongerThanItLooks>(); }}};

    for (const auto& [name, make] : derived)
        for (const auto& [baseName, makeBase] : bases)
            for (const bool flag : {false, true}) {
                Settings::instance().evaluationDate() = today;
                Market m;
                m.base = makeBase();
                m.base->enableExtrapolation(flag);
                Listener listener;
                listener.curve = make(m);
                listener.registerWith(listener.curve);
                json steps = json::array();
                const auto record = [&](const std::string& step, const std::function<void()>& change) {
                    listener.seen.clear();
                    const json refused = orError([&] {
                        change();
                        return json();
                    });
                    json s = state(*listener.curve);
                    s["step"] = step;
                    s["seen"] = listener.seen;
                    s["refused"] = refused;
                    steps.push_back(s);
                };
                record("built", [] {});
                record("base_told", [&] { m.base->enableExtrapolation(!flag); });
                record("base_moves", [&] { m.base->notifyObservers(); });
                record("curve_told", [&] { listener.curve->enableExtrapolation(flag); });
                record("spread_moves", [&] { m.spreads[0]->setValue(0.0015); });
                record("base_told_again", [&] { m.base->enableExtrapolation(flag); });
                // the flat curve starts a week later, and a curve with dates of its own may refuse that
                record("next_week", [] { Settings::instance().evaluationDate() = today + 7; });
                out.addCase(name + "/" + baseName + (flag ? "/extrapolates" : "/ends"),
                            json{{"curve", name}, {"base", baseName}, {"extrapolates", flag}}, steps);
            }
    out.write();
    return 0;
}
