// migration-harness/cpp/probes/java/instruments/simplify_notification_graph_probe.cpp
// Which changes reach an instrument and its cash flows, and what the instrument is worth afterwards, when its
// notification graph was simplified; and the same for the swaps of the rate helpers, which do that.

#include <ql/version.hpp>
#include <ql/cashflows/capflooredcoupon.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/cpicoupon.hpp>
#include <ql/cashflows/cpicouponpricer.hpp>
#include <ql/cashflows/digitaliborcoupon.hpp>
#include <ql/cashflows/equitycashflow.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/inflationcouponpricer.hpp>
#include <ql/cashflows/yoyinflationcoupon.hpp>
#include <ql/cashflows/zeroinflationcashflow.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/indexes/equityindex.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/indexmanager.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/instruments/bond.hpp>
#include <ql/instruments/simplifynotificationgraph.hpp>
#include <ql/instruments/swap.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/multipleresetsswaphelper.hpp>
#include <ql/termstructures/yield/oisratehelper.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <map>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(18, September, 2015), fixingDate(17, September, 2015);
    const Date start(21, September, 2015), middle(21, March, 2016), end(21, September, 2016);
    const Date yearStart(16, March, 2014), yearEnd(16, March, 2015);
    const Date cpiBase(1, December, 2013), cpiFixing(1, December, 2014);
    const Real nominal = 100.0;

    struct Counter : public Observer {
        int n = 0;
        void update() override { ++n; }
    };

    // counts how often it is told, not only the first time after a calculation
    template <class T>
    struct Counting : public T {
        using T::T;
        int updates = 0;
        void update() override {
            ++updates;
            T::update();
        }
    };

    Handle<YieldTermStructure> flat(const ext::shared_ptr<SimpleQuote>& quote) {
        return Handle<YieldTermStructure>(
            ext::make_shared<FlatForward>(today, Handle<Quote>(quote), Actual365Fixed()));
    }

    struct Market {
        ext::shared_ptr<SimpleQuote> rate = ext::make_shared<SimpleQuote>(0.03);
        ext::shared_ptr<SimpleQuote> discountRate = ext::make_shared<SimpleQuote>(0.02);
        ext::shared_ptr<SimpleQuote> vol = ext::make_shared<SimpleQuote>(0.2);
        ext::shared_ptr<SimpleQuote> spot = ext::make_shared<SimpleQuote>(110.0);
        Handle<YieldTermStructure> discount = flat(discountRate);
        ext::shared_ptr<IborIndex> euribor = ext::make_shared<Euribor6M>(flat(rate));
        ext::shared_ptr<ZeroInflationIndex> rpi = ext::make_shared<UKRPI>();
        ext::shared_ptr<EquityIndex> equity = ext::make_shared<EquityIndex>(
            "eqIndex", TARGET(), EURCurrency(), flat(rate), Handle<YieldTermStructure>(), Handle<Quote>(spot));
        ext::shared_ptr<CPICouponPricer> cpiPricer = ext::make_shared<CPICouponPricer>();
        Leg floating, others;

        Market() {
            euribor->addFixing(fixingDate, 0.05, true);
            rpi->addFixing(cpiBase, 250.0, true);
            rpi->addFixing(cpiFixing, 255.0, true);
            equity->addFixing(fixingDate, 100.0, true);
            const auto pricer = ext::make_shared<BlackIborCouponPricer>(Handle<OptionletVolatilityStructure>(
                ext::make_shared<ConstantOptionletVolatility>(today, TARGET(), ModifiedFollowing, Handle<Quote>(vol),
                                                              Actual365Fixed())));
            const auto ibor = [&](const Date& from, const Date& to) {
                return ext::make_shared<IborCoupon>(to, nominal, from, to, 2, euribor);
            };
            floating = {ibor(start, middle), ext::make_shared<CappedFlooredCoupon>(ibor(middle, end), 0.031),
                        ext::make_shared<DigitalIborCoupon>(ibor(middle, end), 0.035, Position::Long, false, 0.01,
                                                            0.02)};
            setCouponPricer(floating, pricer);

            const auto yoy = ext::make_shared<YoYInflationCoupon>(end, nominal, yearStart, yearEnd, 0,
                                                                  ext::make_shared<YoYInflationIndex>(rpi), 3 * Months,
                                                                  CPI::Flat, Actual365Fixed());
            yoy->setPricer(ext::make_shared<YoYInflationCouponPricer>());
            const auto cpi = ext::make_shared<CPICoupon>(250.0, end, nominal, yearStart, yearEnd, rpi, 3 * Months,
                                                         CPI::Flat, Actual365Fixed(), 0.02);
            cpi->setPricer(cpiPricer);
            others = {ext::make_shared<FixedRateCoupon>(end, nominal, 0.03, Actual365Fixed(), start, end), yoy, cpi,
                      ext::make_shared<ZeroInflationCashFlow>(nominal, rpi, CPI::Flat, yearStart, yearEnd, 3 * Months,
                                                              end),
                      ext::make_shared<EquityCashFlow>(nominal, equity, fixingDate, middle, end)};
        }

        std::map<std::string, std::function<void()>> changes() const {
            return {{"curve", [this] { rate->setValue(0.04); }},
                    {"discount", [this] { discountRate->setValue(0.03); }},
                    {"volatility", [this] { vol->setValue(0.3); }},
                    {"spot", [this] { spot->setValue(120.0); }},
                    {"Euribor fixing", [this] { euribor->addFixing(fixingDate, 0.06, true); }},
                    {"inflation fixing", [this] { rpi->addFixing(cpiFixing, 256.0, true); }},
                    {"pricer", [this] { cpiPricer->update(); }},
                    {"evaluation date", [] { Settings::instance().evaluationDate() = today + 4; }}};
        }
    };

    template <class T>
    json seen(const Market& m, T& instrument, const std::string& change) {
        json result;
        result["before"] = instrument.NPV();
        Counter counter;
        counter.registerWith(ext::shared_ptr<Observable>(&instrument, [](Observable*) {}));
        instrument.updates = 0;
        m.changes().at(change)();
        result["updates"] = instrument.updates;
        result["observer"] = counter.n;
        json calculated = json::array({instrument.isCalculated()});
        for (const Leg& leg : {m.floating, m.others})
            for (const auto& flow : leg)
                calculated.push_back(flow->isCalculated());
        result["calculated"] = calculated;
        result["after"] = instrument.NPV();
        instrument.deepUpdate();
        result["after a deep update"] = instrument.NPV();
        return result;
    }

}

int main() {
    ReferenceWriter out("java/instruments/simplify/notification/graph", QL_VERSION, "simplify_notification_graph_probe");
    std::vector<std::string> names;
    Settings::instance().evaluationDate() = today;
    for (const auto& change : Market().changes())
        names.push_back(change.first);
    for (const std::string& change : names) {
        json swaps, bonds;
        for (const std::string how : {"as it is", "simplified", "coupons unregistered", "one leg"}) {
            Settings::instance().evaluationDate() = today;
            {
                const Market m;
                Counting<Swap> swap(m.floating, m.others);
                swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(m.discount));
                if (how == "simplified")
                    simplifyNotificationGraph(swap);
                if (how == "coupons unregistered")
                    simplifyNotificationGraph(swap, true);
                if (how == "one leg")
                    simplifyNotificationGraph(swap, m.others, true);
                swaps[how] = seen(m, swap, change);
            }
            if (how != "one leg") {
                Settings::instance().evaluationDate() = today;
                const Market m;
                Leg flows = m.floating;
                flows.insert(flows.end(), m.others.begin(), m.others.end());
                Counting<Bond> bond(0, TARGET(), Date(), flows);
                bond.setPricingEngine(ext::make_shared<DiscountingBondEngine>(m.discount));
                if (how == "simplified")
                    simplifyNotificationGraph(bond);
                if (how == "coupons unregistered")
                    simplifyNotificationGraph(bond, true);
                bonds[how] = seen(m, bond, change);
            }
        }
        out.addCase("swap/" + change, json::object(), swaps);
        out.addCase("bond/" + change, json::object(), bonds);
    }

    // the swaps of the helpers: today is a fixing date of theirs
    const std::vector<std::string> helpers = {"swap", "overnight swap", "swap with multiple resets"};
    for (const auto& name : helpers) {
        json r;
        for (const std::string change : {"discount", "fixing"}) {
            Settings::instance().evaluationDate() = today;
            IndexManager::instance().clearHistories();
            const auto rate = ext::make_shared<SimpleQuote>(0.03), discountRate = ext::make_shared<SimpleQuote>(0.02);
            const Handle<YieldTermStructure> curve = flat(rate), discount = flat(discountRate);
            const Handle<Quote> fixed(ext::make_shared<SimpleQuote>(0.03));
            const auto watch = [&](auto& helper, const ext::shared_ptr<InterestRateIndex>& index) {
                helper.setTermStructure(curve.currentLink().get());
                const auto swap = helper.swap();
                json seen;
                const auto flows = [&] {
                    json calculated = json::array({swap->isCalculated()});
                    for (const auto& leg : swap->legs())
                        for (const auto& flow : leg)
                            calculated.push_back(flow->isCalculated());
                    return calculated;
                };
                seen["before"] = swap->NPV();
                seen["calculated before"] = flows();
                Counter counter;
                counter.registerWith(swap);
                if (change == "discount")
                    discountRate->setValue(0.03);
                else
                    index->addFixing(today, 0.06, true);
                seen["observer"] = counter.n;
                seen["calculated"] = flows();
                seen["after"] = swap->NPV();
                swap->deepUpdate();
                seen["after a deep update"] = swap->NPV();
                seen["implied quote"] = helper.impliedQuote();
                return seen;
            };
            if (name == "swap") {
                const auto index = ext::make_shared<Euribor6M>();
                SwapRateHelper helper(fixed, 2 * Years, TARGET(), Annual, Unadjusted, Actual365Fixed(), index, Handle<Quote>(),
                                      0 * Days, discount);
                r[change] = watch(helper, index);
            } else if (name == "overnight swap") {
                const auto index = ext::make_shared<Eonia>();
                OISRateHelper helper(0, 2 * Years, fixed, index, discount);
                r[change] = watch(helper, index);
            } else {
                const auto index = ext::make_shared<Euribor3M>();
                MultipleResetsSwapRateHelper helper(2, 2 * Years, fixed, index, 2, discount);
                r[change] = watch(helper, index);
            }
        }
        out.addCase("helper/" + name, json::object(), r);
    }
    out.write();
    return 0;
}
