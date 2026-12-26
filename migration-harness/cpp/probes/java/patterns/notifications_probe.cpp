// migration-harness/cpp/probes/java/patterns/notifications_probe.cpp
// Who is told, and how often, when an observer registers twice, leaves while its update waits, or is equal to another
// one, when a lazy object is frozen and thawed, and when a flat curve or a lazy quote was used or not before a change.

#include <ql/version.hpp>
#include <ql/experimental/commodities/commoditycurve.hpp>
#include <ql/experimental/commodities/petroleumunitsofmeasure.hpp>
#include <ql/currencies/america.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/patterns/lazyobject.hpp>
#include <ql/quotes/eurodollarfuturesquote.hpp>
#include <ql/quotes/forwardswapquote.hpp>
#include <ql/quotes/impliedstddevquote.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    class Counter : public Observer {
      public:
        int count = 0;
        void update() override { ++count; }
    };

    class Lazy : public LazyObject {
      public:
        mutable int calculations = 0;
        void performCalculations() const override { ++calculations; }
        void force() { calculate(); }
    };

    // the first of a pair that is told makes the other one leave
    class Rival : public Counter {
      public:
        Rival* other = nullptr;
        ext::shared_ptr<Observable> observable;
        void update() override {
            Counter::update();
            other->unregisterWith(observable);
        }
    };

    // the number of updates after each of: change, change, use and change, change, use twice and change
    json changes(const ext::shared_ptr<Observable>& object, const std::function<void()>& change, const std::function<void()>& use) {
        Counter counter;
        counter.registerWith(object);
        json r = json::array();
        const auto step = [&] { change(); r.push_back(counter.count); };
        step();
        step();
        use();
        step();
        step();
        use();
        use();
        step();
        return r;
    }
}

int main() {
    ReferenceWriter out("java/patterns/notifications", QL_VERSION, "notifications_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    {
        const auto lazy = ext::make_shared<Lazy>();
        Counter counter;
        counter.registerWith(lazy);
        json steps = json::array();
        const auto step = [&] { steps.push_back({counter.count, lazy->calculations}); };
        lazy->force();
        step();
        lazy->unfreeze(); // not frozen
        step();
        lazy->freeze();
        lazy->update();
        step();
        lazy->force();
        step();
        lazy->unfreeze();
        step();
        lazy->unfreeze();
        step();
        lazy->force();
        step();
        lazy->freeze();
        lazy->recalculate();
        step();
        out.addCase("lazy", json::object(), steps);
    }
    {
        const auto q = ext::make_shared<SimpleQuote>(1.0);
        Counter twice, once;
        json steps = json::array();
        const auto step = [&] { steps.push_back({twice.count, once.count}); };
        twice.registerWith(q);
        once.registerWith(q);
        twice.registerWith(q);
        q->setValue(2.0);
        step();
        twice.unregisterWith(q);
        q->setValue(3.0);
        step();
        twice.unregisterWith(q); // not there any more
        twice.registerWith(q);
        q->setValue(4.0);
        step();
        out.addCase("registered twice", json::object(), steps);
    }
    {
        const auto q = ext::make_shared<SimpleQuote>(1.0);
        Counter leaves, stays;
        leaves.registerWith(q);
        stays.registerWith(q);
        ObservableSettings::instance().disableUpdates(true);
        q->setValue(2.0);
        leaves.unregisterWith(q);
        ObservableSettings::instance().enableUpdates();
        out.addCase("leaves while deferred", json::object(), json{leaves.count, stays.count});
    }
    for (const bool deferred : {false, true}) {
        const auto q = ext::make_shared<SimpleQuote>(1.0);
        Rival a, b;
        a.other = &b;
        b.other = &a;
        a.observable = b.observable = q;
        a.registerWith(q);
        b.registerWith(q);
        if (deferred)
            ObservableSettings::instance().disableUpdates(true);
        q->setValue(2.0);
        ObservableSettings::instance().enableUpdates();
        out.addCase(deferred ? "leaves during deferred updates" : "leaves during updates", json::object(), a.count + b.count);
    }
    {
        // two curves with the same name are equal
        const auto q = ext::make_shared<SimpleQuote>(1.0);
        const auto curve = [&] {
            const auto c = ext::make_shared<CommodityCurve>("curve", CommodityType("HO", "Heating Oil"), USDCurrency(),
                                                            BarrelUnitOfMeasure(), NullCalendar(), Actual365Fixed());
            c->registerWith(q);
            return c;
        };
        const auto first = curve(), second = curve();
        Counter ofFirst, ofSecond;
        ofFirst.registerWith(first);
        ofSecond.registerWith(second);
        json steps = json::array({bool(*first == *second)});
        q->setValue(2.0);
        steps.push_back({ofFirst.count, ofSecond.count});
        first->unregisterWith(q);
        q->setValue(3.0);
        steps.push_back({ofFirst.count, ofSecond.count});
        out.addCase("equal observers", json::object(), steps);
    }

    const auto quote = ext::make_shared<SimpleQuote>(0.03);
    const auto change = [&] { quote->setValue(quote->value() + 0.001); };
    {
        const auto curve = ext::make_shared<FlatForward>(today, Handle<Quote>(quote), Actual365Fixed());
        const auto moving = ext::make_shared<FlatForward>(0, NullCalendar(), Handle<Quote>(quote), Actual365Fixed());
        out.addCase("flat curve", json::object(), changes(curve, change, [&] { curve->discount(1.0); }));
        out.addCase("moving flat curve", json::object(), changes(moving, change, [&] { moving->discount(1.0); }));
        const auto nextDay = [&] { Settings::instance().evaluationDate() = Date(Settings::instance().evaluationDate()) + 1; };
        out.addCase("moving flat curve, next day", json::object(), changes(moving, nextDay, [&] { moving->discount(1.0); }));
        Settings::instance().evaluationDate() = today;
    }
    {
        const auto implied = ext::make_shared<ImpliedStdDevQuote>(
            Option::Call, Handle<Quote>(ext::make_shared<SimpleQuote>(0.05)), Handle<Quote>(quote), 0.05, 0.15);
        out.addCase("implied standard deviation", json::object(), changes(implied, change, [&] { implied->value(); }));
        out.addCase("implied standard deviation, only asked whether it is valid", json::object(),
                    changes(implied, change, [&] { implied->isValid(); }));
        const auto futures = ext::make_shared<EurodollarFuturesImpliedStdDevQuote>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(97.0)), Handle<Quote>(quote), Handle<Quote>(quote), 97.0);
        out.addCase("implied standard deviation of futures", json::object(), changes(futures, change, [&] { futures->value(); }));
    }
    {
        const auto spread = ext::make_shared<SimpleQuote>(0.0);
        const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
        const auto index = ext::make_shared<EuriborSwapIsdaFixA>(5 * Years, curve);
        const auto swap = ext::make_shared<ForwardSwapQuote>(index, Handle<Quote>(spread), 1 * Years);
        out.addCase("forward swap", json::object(),
                    changes(swap, [&] { spread->setValue(spread->value() + 0.001); }, [&] { swap->value(); }));
        out.addCase("forward swap, asked for a date", json::object(),
                    changes(swap, [&] { spread->setValue(spread->value() + 0.001); }, [&] { swap->startDate(); }));
    }
    out.write();
    return 0;
}
