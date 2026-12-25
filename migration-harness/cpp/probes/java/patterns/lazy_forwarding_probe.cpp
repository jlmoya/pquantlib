// migration-harness/cpp/probes/patterns/lazy_forwarding_probe.cpp
// Which notifications a lazy object passes on to its observers: by default, in each of its states, and for the
// objects that an instrument or a coupon holds.

#include <ql/version.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/exercise.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/instruments/compositeinstrument.hpp>
#include <ql/instruments/floatfloatswap.hpp>
#include <ql/instruments/floatfloatswaption.hpp>
#include <ql/instruments/makeois.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/instruments/nonstandardswap.hpp>
#include <ql/instruments/nonstandardswaption.hpp>
#include <ql/instruments/stock.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    struct Counter : public Observer {
        int n = 0;
        void update() override { ++n; }
        int take() {
            const int k = n;
            n = 0;
            return k;
        }
    };

    // what an observer of the object sees of two updates without a calculation
    template <class T>
    json updates(const ext::shared_ptr<T>& object) {
        Counter counter;
        counter.registerWith(object);
        json seen = json::array();
        for (int i = 0; i < 2; ++i) {
            object->update();
            seen.push_back(counter.take());
        }
        return seen;
    }
}

int main() {
    ReferenceWriter out("patterns/lazy_forwarding", QL_VERSION, "lazy_forwarding_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    out.addCase("default", json::object(), LazyObject::Defaults::instance().forwardsAllNotifications());

    // a stock whose quote changes
    {
        const auto quote = ext::make_shared<SimpleQuote>(1.0);
        const auto stock = ext::make_shared<Stock>(Handle<Quote>(quote));
        Counter counter;
        counter.registerWith(stock);
        Real value = 1.0;
        json seen;
        const auto change = [&](const std::string& name) {
            quote->setValue(value += 1.0);
            seen[name] = counter.take();
        };
        change("never calculated");
        stock->NPV();
        change("calculated");
        change("not calculated since");
        stock->NPV();
        change("calculated again");
        quote->reset();
        counter.take();
        try {
            stock->NPV();
        } catch (const std::exception&) {}
        change("calculation failed");
        change("after the failed one");
        stock->NPV();
        stock->freeze();
        change("frozen");
        stock->unfreeze();
        seen["unfreeze"] = counter.take();
        change("after unfreeze");
        out.addCase("stock", json::object(), seen);
    }

    // held objects that were never calculated
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto euribor = ext::make_shared<Euribor6M>(curve);
    const auto sofr = ext::make_shared<Sofr>(curve);
    const auto exercise = ext::make_shared<EuropeanExercise>(Date(16, September, 2016));
    const auto vanilla = [&] {
        const ext::shared_ptr<VanillaSwap> swap = MakeVanillaSwap(5 * Years, euribor, 0.03, 1 * Years);
        return swap;
    };
    const auto ois = [&] {
        const ext::shared_ptr<OvernightIndexedSwap> swap = MakeOIS(5 * Years, sofr, 0.03, 1 * Years);
        return swap;
    };
    const auto floatFloat = [&] {
        const Schedule schedule = vanilla()->floatingSchedule();
        return ext::make_shared<FloatFloatSwap>(Swap::Payer, 1.0, 1.0, schedule, euribor, Actual360(), schedule, euribor,
                                                Actual360());
    };
    {
        const auto swap = vanilla();
        out.addCase("swap", json::object(), updates(swap));
        const Swaption swaption(swap, exercise);
        out.addCase("swap of a swaption", json::object(), updates(swap));
        const NonstandardSwaption copy(swaption);
        out.addCase("swap of a nonstandard swaption made from a swaption", json::object(), updates(copy.underlyingSwap()));
    }
    {
        const auto swap = ois();
        out.addCase("overnight swap", json::object(), updates(swap));
        const Swaption swaption(swap, exercise);
        out.addCase("overnight swap of a swaption", json::object(), updates(swap));
    }
    {
        const auto swap = ext::make_shared<NonstandardSwap>(*vanilla());
        out.addCase("nonstandard swap", json::object(), updates(swap));
        const NonstandardSwaption swaption(swap, exercise);
        out.addCase("nonstandard swap of a swaption", json::object(), updates(swap));
    }
    {
        const auto swap = floatFloat();
        out.addCase("float-float swap", json::object(), updates(swap));
        const FloatFloatSwaption swaption(swap, exercise);
        out.addCase("float-float swap of a swaption", json::object(), updates(swap));
    }
    {
        const auto swap = vanilla();
        CompositeInstrument composite;
        composite.add(swap);
        out.addCase("swap added to a composite", json::object(), updates(swap));
        const auto other = vanilla();
        composite.subtract(other);
        out.addCase("swap subtracted from a composite", json::object(), updates(other));
    }
    const auto coupon = [&] {
        return ext::make_shared<OvernightIndexedCoupon>(Date(16, June, 2016), 1.0, Date(16, March, 2016),
                                                        Date(16, June, 2016), sofr);
    };
    for (const bool naked : {false, true}) {
        const std::string option = naked ? "naked option" : "capped coupon";
        const auto underlying = coupon();
        const auto capped =
            ext::make_shared<CappedFlooredOvernightIndexedCoupon>(underlying, 0.04, Null<Real>(), naked);
        out.addCase("coupon of a " + option, json::object(), updates(underlying));
        out.addCase(option, json::object(), updates(capped));
        capped->alwaysForwardNotifications();
        out.addCase("coupon of a forwarding " + option, json::object(), updates(underlying));
        out.addCase("forwarding " + option, json::object(), updates(capped));
    }
    out.write();
    return 0;
}
