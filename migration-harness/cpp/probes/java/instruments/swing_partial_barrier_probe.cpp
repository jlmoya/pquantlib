// migration-harness/cpp/probes/instruments/swing_partial_barrier_probe.cpp
// What swing options and partial-time and soft barrier options refuse, and corner cases that they take.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/partialtimebarrieroption.hpp>
#include <ql/instruments/softbarrieroption.hpp>
#include <ql/instruments/vanillaswingoption.hpp>
#include <ql/pricingengines/barrier/analyticpartialtimebarrieroptionengine.hpp>
#include <ql/pricingengines/barrier/analyticsoftbarrierengine.hpp>
#include <ql/pricingengines/vanilla/fdsimplebsswingengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("instruments/swing_partial_barrier", QL_VERSION, "swing_partial_barrier_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto process = ext::make_shared<BlackScholesMertonProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed())),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.05, Actual365Fixed())),
        Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.25, Actual365Fixed())));

    const auto add = [&](const std::string& name, const std::function<json()>& f) {
        try {
            out.addCase(name, json::object(), f());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };

    const auto partial = [&](const std::string& name, PartialBarrier::Range range, Real barrier, Real rebate, const Date& cover,
                             Real strike = 100.0, const Date& expiry = Date(16, September, 2016),
                             Barrier::Type type = Barrier::DownOut, Option::Type side = Option::Call) {
        add("partial, " + name, [&]() -> json {
            PartialTimeBarrierOption option(type, range, barrier, rebate, cover,
                                            ext::make_shared<PlainVanillaPayoff>(side, strike),
                                            ext::make_shared<EuropeanExercise>(expiry));
            option.setPricingEngine(ext::make_shared<AnalyticPartialTimeBarrierOptionEngine>(process));
            return option.NPV();
        });
    };
    const Date middle(16, March, 2016), end(16, September, 2016);
    partial("start", PartialBarrier::Start, 90.0, 0.0, middle);
    partial("no barrier", PartialBarrier::Start, Null<Real>(), 0.0, middle);
    partial("no rebate", PartialBarrier::Start, 90.0, Null<Real>(), middle);
    partial("no cover event", PartialBarrier::Start, 90.0, 0.0, Date());
    partial("cover event at the end", PartialBarrier::Start, 90.0, 0.0, end);
    partial("cover event after the end", PartialBarrier::EndB1, 90.0, 0.0, end + 1);
    partial("cover event a day before the end", PartialBarrier::EndB1, 90.0, 0.0, end - 1);
    partial("negative barrier", PartialBarrier::Start, -1.0, 0.0, middle);
    partial("negative rebate", PartialBarrier::Start, 90.0, -2.0, middle);
    partial("rebate", PartialBarrier::Start, 90.0, 2.0, middle);
    partial("barrier of zero, start", PartialBarrier::Start, 0.0, 0.0, middle);
    partial("barrier of zero, end B1", PartialBarrier::EndB1, 0.0, 0.0, middle);
    partial("barrier of zero, end B2", PartialBarrier::EndB2, 0.0, 0.0, middle);
    partial("barrier of zero, up and out, end B1", PartialBarrier::EndB1, 0.0, 0.0, middle, 100.0, end, Barrier::UpOut);
    partial("barrier of zero, up and out put, start", PartialBarrier::Start, 0.0, 0.0, middle, 100.0, end, Barrier::UpOut,
            Option::Put);
    partial("barrier of zero, up and out put, end B1", PartialBarrier::EndB1, 0.0, 0.0, middle, 100.0, end, Barrier::UpOut,
            Option::Put);

    const auto soft = [&](const std::string& name, Real low, Real high) {
        add("soft, " + name, [&]() -> json {
            SoftBarrierOption option(Barrier::DownOut, low, high, ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0),
                                     ext::make_shared<EuropeanExercise>(end));
            option.setPricingEngine(ext::make_shared<AnalyticSoftBarrierEngine>(process));
            return option.NPV();
        });
    };
    soft("two barriers", 80.0, 90.0);
    soft("low barrier of zero", 0.0, 90.0);
    soft("negative high barrier", 80.0, -90.0);
    soft("barriers the other way round", 90.0, 80.0);
    soft("no low barrier", Null<Real>(), 90.0);
    soft("no high barrier", 80.0, Null<Real>());

    // one barrier: the engine makes a process of its own, with rates and a volatility by Actual360 from today
    const auto softly = [&](const std::string& name, Barrier::Type type, Real low, Real high, Rate dividend,
                            const ext::shared_ptr<StrikedTypePayoff>& payoff) {
        add("soft, " + name, [&]() -> json {
            const auto other = ext::make_shared<BlackScholesMertonProcess>(
                Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
                Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, dividend, Actual365Fixed())),
                Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.05, Actual365Fixed())),
                Handle<BlackVolTermStructure>(
                    ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.25, Actual365Fixed())));
            SoftBarrierOption option(type, low, high, payoff, ext::make_shared<EuropeanExercise>(end));
            option.setPricingEngine(ext::make_shared<AnalyticSoftBarrierEngine>(other));
            return option.NPV();
        });
    };
    const auto call = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
    const auto put = ext::make_shared<PlainVanillaPayoff>(Option::Put, 100.0);
    softly("one barrier, down and out", Barrier::DownOut, 90.0, 90.0, 0.02, call);
    softly("one barrier, down and in", Barrier::DownIn, 90.0, 90.0, 0.02, call);
    softly("one barrier, up and out put", Barrier::UpOut, 110.0, 110.0, 0.02, put);
    softly("rates alike, down and out", Barrier::DownOut, 80.0, 90.0, 0.05, call);
    softly("rates alike, down and in", Barrier::DownIn, 80.0, 90.0, 0.05, call);
    softly("rates alike, up and in put", Barrier::UpIn, 110.0, 120.0, 0.05, put);
    softly("other payoff", Barrier::DownOut, 80.0, 90.0, 0.02,
           ext::make_shared<CashOrNothingPayoff>(Option::Call, 100.0, 1.0));

    const auto plain = ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0);
    const std::vector<Date> dates = {Date(16, December, 2015), Date(16, March, 2016), Date(16, June, 2016)};
    const auto swing = [&](const std::string& name, const std::function<ext::shared_ptr<SwingExercise>()>& exercise, Size least,
                           Size most, const ext::shared_ptr<Payoff>& payoff) {
        add("swing, " + name, [&]() -> json {
            VanillaSwingOption option(payoff, exercise(), least, most);
            option.setPricingEngine(ext::make_shared<FdSimpleBSSwingEngine>(process, 20, 40));
            return option.NPV();
        });
    };
    const auto of = [](std::vector<Date> d, std::vector<Size> s = {}) {
        return [d, s] { return ext::make_shared<SwingExercise>(d, s); };
    };
    swing("one to two", of(dates), 1, 2, plain);
    swing("minimum above maximum", of(dates), 2, 1, plain);
    swing("too many rights", of(dates), 0, 4, plain);
    swing("no payoff", of(dates), 0, 1, {});
    swing("other payoff", of(dates), 0, 1, ext::make_shared<FloatingTypePayoff>(Option::Put));
    swing("unsorted dates", of({dates[1], dates[0], dates[2]}), 0, 1, plain);
    swing("no dates", of({}), 0, 0, plain);
    swing("other number of seconds", of(dates, {0, 3600}), 0, 1, plain);
    swing("too many seconds", of(dates, {0, 86400, 0}), 0, 1, plain);
    swing("same date twice", of({dates[0], dates[0]}), 0, 1, plain);
    swing("same date with later seconds", of({dates[0], dates[0]}, {0, 7200}), 0, 2, plain);
    swing("same date with earlier seconds", of({dates[0], dates[0]}, {7200, 3600}), 0, 2, plain);
    swing("past date", of({today - 10, dates[0]}), 0, 1, plain);

    const auto list = [](const SwingExercise& e) {
        json rows = json::array();
        for (Size i = 0; i < e.dates().size(); ++i)
            rows.push_back({e.dates()[i].serialNumber(), e.seconds()[i]});
        return rows;
    };
    add("range, 8 hours", [&] { return list(SwingExercise(today, today + 1, 8 * 3600)); });
    add("range, 7 hours", [&] { return list(SwingExercise(today, today + 1, 7 * 3600)); });
    add("range, a day", [&] { return list(SwingExercise(today, today + 2, 24 * 3600)); });
    add("range, backwards", [&] { return list(SwingExercise(today + 1, today, 24 * 3600)); });
    add("times", [&] { return SwingExercise(dates, {0, 3600, 86399}).exerciseTimes(Actual365Fixed(), today); });
    add("times with a past date", [&] {
        return SwingExercise({today - 1, today + 1}).exerciseTimes(Actual365Fixed(), today);
    });
    out.write();
    return 0;
}
