// migration-harness/cpp/probes/cashflows/lazy_cash_flows_probe.cpp
// Cash flows are lazy objects: what their observers see when something changes, and which amounts they keep.
// Then the same for the instruments that hold cash flows, and what a pricer shared by several coupons does.

#include <ql/version.hpp>
#include <ql/cashflows/averagebmacoupon.hpp>
#include <ql/cashflows/blackovernightindexedcouponpricer.hpp>
#include <ql/cashflows/capflooredcoupon.hpp>
#include <ql/cashflows/capflooredinflationcoupon.hpp>
#include <ql/cashflows/cashflowvectors.hpp>
#include <ql/cashflows/cmscoupon.hpp>
#include <ql/cashflows/conundrumpricer.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/cpicoupon.hpp>
#include <ql/cashflows/cpicouponpricer.hpp>
#include <ql/cashflows/digitaliborcoupon.hpp>
#include <ql/cashflows/dividend.hpp>
#include <ql/cashflows/equitycashflow.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/inflationcouponpricer.hpp>
#include <ql/cashflows/lineartsrpricer.hpp>
#include <ql/cashflows/multipleresetscoupon.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/cashflows/simplecashflow.hpp>
#include <ql/cashflows/zeroinflationcashflow.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/coupons/strippedcapflooredcoupon.hpp>
#include <ql/indexes/bmaindex.hpp>
#include <ql/indexes/equityindex.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/instruments/bonds/fixedratebond.hpp>
#include <ql/instruments/bonds/floatingratebond.hpp>
#include <ql/instruments/capfloor.hpp>
#include <ql/instruments/compositeinstrument.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/pricingengines/capfloor/blackcapfloorengine.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/pricingengines/swaption/blackswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/inflation/yoyinflationoptionletvolatilitystructure.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <map>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    using Change = std::function<void()>;
    using Changes = std::map<std::string, Change>;

    const Date today(16, September, 2015);
    const Date fixingDate(17, September, 2015);
    const Date start(21, September, 2015), end(21, March, 2016);
    const Real nominal = 100.0;

    struct Counter : public Observer {
        int n = 0;
        void update() override { ++n; }
        int take() {
            const int k = n;
            n = 0;
            return k;
        }
    };

    struct Subject {
        ext::shared_ptr<LazyObject> object;
        ext::shared_ptr<LazyObject> held;  // what it is made from, if anything
        std::function<Real()> value;
        Changes changes;
    };
    using Make = std::function<Subject()>;

    json valueOf(const Subject& s) {
        try {
            return s.value();
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    struct Watch {
        Counter own, held;
        explicit Watch(const Subject& s) {
            own.registerWith(s.object);
            if (s.held)
                held.registerWith(s.held);
        }
        json take() {
            const int a = own.take(), b = held.take();
            return json::array({a, b});
        }
    };

    // the notifications of a change before a calculation, after one, and once more without one
    json steps(const Subject& s, const Change& change) {
        Watch watch(s);
        json seen;
        change();
        seen["never calculated"] = watch.take();
        seen["value"] = valueOf(s);
        seen["value seen"] = watch.take();
        change();
        seen["calculated"] = watch.take();
        change();
        seen["not calculated since"] = watch.take();
        seen["next value"] = valueOf(s);
        watch.take();
        change();
        seen["calculated again"] = watch.take();
        seen["last value"] = valueOf(s);
        return seen;
    }

    Change bump(const ext::shared_ptr<SimpleQuote>& quote) {
        return [quote] { quote->setValue(1.1 * quote->value()); };
    }

    Change nextDay() {
        return [] {
            const Date d = Settings::instance().evaluationDate();
            Settings::instance().evaluationDate() = d + 1;
        };
    }

    struct Market {
        ext::shared_ptr<SimpleQuote> rate = ext::make_shared<SimpleQuote>(0.03);
        ext::shared_ptr<SimpleQuote> discountRate = ext::make_shared<SimpleQuote>(0.02);
        ext::shared_ptr<SimpleQuote> vol = ext::make_shared<SimpleQuote>(0.2);
        Handle<YieldTermStructure> curve{ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed())};
        Handle<YieldTermStructure> discount{
            ext::make_shared<FlatForward>(today, Handle<Quote>(discountRate), Actual365Fixed())};

        Handle<OptionletVolatilityStructure> optionletVol() const {
            return Handle<OptionletVolatilityStructure>(ext::make_shared<ConstantOptionletVolatility>(
                today, TARGET(), ModifiedFollowing, Handle<Quote>(vol), Actual365Fixed()));
        }
        Handle<SwaptionVolatilityStructure> swaptionVol() const {
            return Handle<SwaptionVolatilityStructure>(ext::make_shared<ConstantSwaptionVolatility>(
                today, TARGET(), ModifiedFollowing, Handle<Quote>(vol), Actual365Fixed()));
        }
    };

    Change newFixing(const ext::shared_ptr<Index>& index, const Date& d, Real first) {
        index->addFixing(d, first, true);
        const auto value = ext::make_shared<Real>(first);
        return [=] { index->addFixing(d, *value *= 1.1, true); };
    }

    template <class T>
    Subject cashFlow(const ext::shared_ptr<T>& flow, const ext::shared_ptr<LazyObject>& held, Changes changes) {
        changes["deep update"] = [flow] { flow->deepUpdate(); };
        changes["update"] = [flow] { flow->update(); };
        changes["evaluation date"] = nextDay();
        return {flow, held, [flow] { return flow->amount(); }, changes};
    }

    // a coupon that has a pricer, which is made anew for the change "pricer"
    template <class T, class P>
    Subject floating(const ext::shared_ptr<T>& coupon,
                     const ext::shared_ptr<LazyObject>& held,
                     const Market& m,
                     const P& newPricer,
                     Changes changes = {}) {
        const auto pricer = newPricer();
        coupon->setPricer(pricer);
        changes["curve"] = bump(m.rate);
        changes["volatility"] = bump(m.vol);
        changes["pricer notifies"] = [pricer] { pricer->update(); };
        changes["pricer"] = [=] { coupon->setPricer(newPricer()); };
        changes["fixing"] = newFixing(coupon->index(), fixingDate, 0.05);
        return cashFlow(coupon, held, changes);
    }

    ext::shared_ptr<IborCoupon> iborCoupon(const Market& m, const Date& from = start, const Date& to = end) {
        return ext::make_shared<IborCoupon>(to, nominal, from, to, 2, ext::make_shared<Euribor6M>(m.curve));
    }

    ext::shared_ptr<OvernightIndexedCoupon> overnightCoupon(const Market& m) {
        const Date from(17, September, 2015), to(17, December, 2015);
        return ext::make_shared<OvernightIndexedCoupon>(to, nominal, from, to, ext::make_shared<Sofr>(m.curve));
    }

    ext::shared_ptr<CmsCoupon> cmsCoupon(const Market& m) {
        return ext::make_shared<CmsCoupon>(end, nominal, start, end, 2,
                                           ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, m.curve));
    }

    ext::shared_ptr<YoYInflationCoupon> yoyCoupon(const ext::shared_ptr<YoYInflationIndex>& index, const Date& to) {
        return ext::make_shared<YoYInflationCoupon>(to, nominal, to - 1 * Years, to, 0, index, 3 * Months, CPI::Flat,
                                                    Actual365Fixed());
    }

    Handle<YoYOptionletVolatilitySurface> yoyVol() {
        return Handle<YoYOptionletVolatilitySurface>(ext::make_shared<ConstantYoYOptionletVolatility>(
            0.1, 0, TARGET(), ModifiedFollowing, Actual365Fixed(), 3 * Months, Monthly, false));
    }

    const Date yearEnd(16, March, 2015);
    const Date cpiFixing(1, December, 2014), cpiBase(1, December, 2013);

    std::vector<std::pair<std::string, Make>> cashFlows() {
        const auto ibor = [](const Market& m) {
            return [m] { return ext::make_shared<BlackIborCouponPricer>(m.optionletVol()); };
        };
        const auto overnight = [](const Market& m) {
            return [m] { return ext::make_shared<BlackCompoundingOvernightIndexedCouponPricer>(m.optionletVol()); };
        };
        const auto ukrpi = [] {
            const auto index = ext::make_shared<UKRPI>();
            index->addFixing(cpiBase, 250.0, true);
            return index;
        };
        const auto yoy = [=](bool capped, bool wrapped) {
            const auto zero = ukrpi();
            const auto index = ext::make_shared<YoYInflationIndex>(zero);
            const auto underlying = yoyCoupon(index, yearEnd);
            const auto newPricer = [] {
                return ext::make_shared<BlackYoYInflationCouponPricer>(yoyVol(), Handle<YieldTermStructure>());
            };
            Changes changes{{"fixing", newFixing(zero, cpiFixing, 255.0)}};
            const auto finish = [&](const auto& coupon, const ext::shared_ptr<LazyObject>& held) {
                const auto pricer = newPricer();
                coupon->setPricer(pricer);
                changes["pricer notifies"] = [pricer] { pricer->update(); };
                // On its own, a capped coupon keeps its swaplet rate for ever. So it never gives itself to a second
                // pricer, which then reads a null pointer.
                if (!capped || wrapped)
                    changes["pricer"] = [=] { coupon->setPricer(newPricer()); };
                return cashFlow(coupon, held, changes);
            };
            if (!capped)
                return finish(underlying, nullptr);
            if (wrapped)
                return finish(ext::make_shared<CappedFlooredYoYInflationCoupon>(underlying, 0.03), underlying);
            return finish(ext::make_shared<CappedFlooredYoYInflationCoupon>(
                              yearEnd, nominal, yearEnd - 1 * Years, yearEnd, 0, index, 3 * Months, CPI::Flat,
                              Actual365Fixed(), 1.0, 0.0, 0.03),
                          nullptr);
        };
        const auto equity = [](bool withPricer) {
            const Market m;
            const auto spot = ext::make_shared<SimpleQuote>(100.0);
            const auto index = ext::make_shared<EquityIndex>("eqIndex", TARGET(), EURCurrency(), m.curve,
                                                             Handle<YieldTermStructure>(), Handle<Quote>(spot));
            const Changes changes{{"fixing", newFixing(index, today, 100.0)},
                                  {"curve", bump(m.rate)},
                                  {"spot", bump(spot)}};
            const auto flow = ext::make_shared<EquityCashFlow>(nominal, index, today, end, end);
            struct Pricer : public EquityCashFlowPricer {
                Real price() const override { return index_->fixing(fixingDate_) / index_->fixing(baseDate_); }
                void initialize(const EquityCashFlow& f) override {
                    index_ = ext::dynamic_pointer_cast<EquityIndex>(f.index());
                    baseDate_ = f.baseDate();
                    fixingDate_ = f.fixingDate();
                }
            };
            Changes all = changes;
            if (withPricer) {
                const auto pricer = ext::make_shared<Pricer>();
                flow->setPricer(pricer);
                all["pricer notifies"] = [pricer] { pricer->update(); };
                all["pricer"] = [flow] { flow->setPricer(ext::make_shared<Pricer>()); };
                all["no pricer"] = [flow] { flow->setPricer(nullptr); };
            }
            return cashFlow(flow, nullptr, all);
        };

        return {
            {"simple cash flow",
             [] { return cashFlow(ext::make_shared<SimpleCashFlow>(nominal, end), nullptr, {}); }},
            {"fixed dividend", [] { return cashFlow(ext::make_shared<FixedDividend>(nominal, end), nullptr, {}); }},
            {"fixed-rate coupon",
             [] {
                 return cashFlow(
                     ext::make_shared<FixedRateCoupon>(end, nominal, 0.03, Actual365Fixed(), start, end), nullptr, {});
             }},
            {"Ibor coupon",
             [=] {
                 const Market m;
                 const auto coupon = iborCoupon(m);
                 return floating(coupon, nullptr, m, ibor(m), {{"no pricer", [coupon] { coupon->setPricer(nullptr); }}});
             }},
            {"capped Ibor coupon",
             [=] {
                 const Market m;
                 const auto coupon = iborCoupon(m);
                 const auto capped = ext::make_shared<CappedFlooredCoupon>(coupon, 0.035, 0.02);
                 return floating(capped, coupon, m, ibor(m),
                                 {{"held coupon", [coupon] { coupon->update(); }},
                                  {"pricer of the held coupon", [=] { coupon->setPricer(ibor(m)()); }}});
             }},
            {"digital Ibor coupon",
             [=] {
                 const Market m;
                 const auto coupon = iborCoupon(m);
                 const auto digital =
                     ext::make_shared<DigitalIborCoupon>(coupon, 0.035, Position::Long, false, 0.01, 0.02);
                 return floating(digital, coupon, m, ibor(m), {{"held coupon", [coupon] { coupon->update(); }}});
             }},
            {"stripped capped Ibor coupon",
             [=] {
                 const Market m;
                 const auto capped = ext::make_shared<CappedFlooredCoupon>(iborCoupon(m), 0.035, 0.02);
                 const auto stripped = ext::make_shared<StrippedCappedFlooredCoupon>(capped);
                 return floating(stripped, capped, m, ibor(m), {{"held coupon", [capped] { capped->update(); }}});
             }},
            {"overnight coupon",
             [=] {
                 const Market m;
                 return floating(overnightCoupon(m), nullptr, m, overnight(m));
             }},
            {"capped overnight coupon",
             [=] {
                 const Market m;
                 const auto coupon = overnightCoupon(m);
                 const auto capped = ext::make_shared<CappedFlooredOvernightIndexedCoupon>(coupon, 0.035, 0.02);
                 return floating(capped, coupon, m, overnight(m), {{"held coupon", [coupon] { coupon->update(); }}});
             }},
            {"naked cap on an overnight coupon",
             [=] {
                 const Market m;
                 const auto coupon = overnightCoupon(m);
                 const auto capped =
                     ext::make_shared<CappedFlooredOvernightIndexedCoupon>(coupon, 0.035, Null<Real>(), true);
                 return floating(capped, coupon, m, overnight(m), {{"held coupon", [coupon] { coupon->update(); }}});
             }},
            {"forwarding capped overnight coupon",
             [=] {
                 const Market m;
                 const auto coupon = overnightCoupon(m);
                 const auto capped = ext::make_shared<CappedFlooredOvernightIndexedCoupon>(coupon, 0.035, 0.02);
                 capped->alwaysForwardNotifications();
                 return floating(capped, coupon, m, overnight(m), {{"held coupon", [coupon] { coupon->update(); }}});
             }},
            {"CMS coupon",
             [=] {
                 const Market m;
                 const auto reversion = ext::make_shared<SimpleQuote>(0.02);
                 return floating(cmsCoupon(m), nullptr, m,
                                 [=] {
                                     return ext::make_shared<AnalyticHaganPricer>(
                                         m.swaptionVol(), GFunctionFactory::ParallelShifts, Handle<Quote>(reversion));
                                 },
                                 {{"mean reversion", bump(reversion)}});
             }},
            {"CMS coupon with a linear pricer",
             [=] {
                 const Market m;
                 const auto reversion = ext::make_shared<SimpleQuote>(0.02);
                 return floating(cmsCoupon(m), nullptr, m,
                                 [=] {
                                     return ext::make_shared<LinearTsrPricer>(m.swaptionVol(), Handle<Quote>(reversion),
                                                                              m.discount);
                                 },
                                 {{"mean reversion", bump(reversion)}, {"discount", bump(m.discountRate)}});
             }},
            {"multiple resets coupon",
             [=] {
                 const Market m;
                 const Schedule resets({start, Date(21, December, 2015), end});
                 const auto coupon = ext::make_shared<MultipleResetsCoupon>(end, nominal, resets, 2,
                                                                            ext::make_shared<Euribor3M>(m.curve));
                 return floating(coupon, nullptr, m, [] { return ext::make_shared<CompoundingMultipleResetsPricer>(); });
             }},
            {"year-on-year coupon", [=] { return yoy(false, false); }},
            {"capped year-on-year coupon around another", [=] { return yoy(true, true); }},
            {"capped year-on-year coupon on its own", [=] { return yoy(true, false); }},
            {"CPI coupon",
             [=] {
                 const auto index = ukrpi();
                 const auto coupon =
                     ext::make_shared<CPICoupon>(250.0, yearEnd, nominal, yearEnd - 1 * Years, yearEnd, index,
                                                 3 * Months, CPI::Flat, Actual365Fixed(), 0.02);
                 const auto pricer = ext::make_shared<CPICouponPricer>();
                 coupon->setPricer(pricer);
                 return cashFlow(coupon, nullptr,
                                 {{"fixing", newFixing(index, cpiFixing, 255.0)},
                                  {"pricer notifies", [pricer] { pricer->update(); }},
                                  {"pricer", [coupon] { coupon->setPricer(ext::make_shared<CPICouponPricer>()); }}});
             }},
            {"CPI cash flow",
             [=] {
                 const auto index = ukrpi();
                 const auto flow = ext::make_shared<CPICashFlow>(nominal, index, Date(), 250.0, yearEnd, 3 * Months,
                                                                 CPI::Flat, yearEnd);
                 return cashFlow(flow, nullptr, {{"fixing", newFixing(index, cpiFixing, 255.0)}});
             }},
            {"zero inflation cash flow",
             [=] {
                 const auto index = ukrpi();
                 const auto flow = ext::make_shared<ZeroInflationCashFlow>(nominal, index, CPI::Flat,
                                                                           yearEnd - 1 * Years, yearEnd, 3 * Months,
                                                                           yearEnd);
                 return cashFlow(flow, nullptr, {{"fixing", newFixing(index, cpiFixing, 255.0)}});
             }},
            {"equity cash flow", [=] { return equity(false); }},
            {"equity cash flow with a pricer", [=] { return equity(true); }},
        };
    }

    template <class T>
    Subject instrument(const ext::shared_ptr<T>& object,
                       const ext::shared_ptr<LazyObject>& held,
                       const Market& m,
                       Changes changes = {}) {
        changes["deep update"] = [object] { object->deepUpdate(); };
        changes["update"] = [object] { object->update(); };
        changes["evaluation date"] = nextDay();
        changes["curve"] = bump(m.rate);
        changes["discount"] = bump(m.discountRate);
        return {object, held, [object] { return object->NPV(); }, changes};
    }

    std::vector<std::pair<std::string, Make>> instruments() {
        const auto makeSwap = [](const Market& m) {
            ext::shared_ptr<VanillaSwap> swap =
                MakeVanillaSwap(2 * Years, ext::make_shared<Euribor6M>(m.curve), 0.03, 1 * Years);
            swap->setPricingEngine(ext::make_shared<DiscountingSwapEngine>(m.discount));
            return swap;
        };
        const auto firstFloating = [](const Swap& swap) { return swap.leg(1).front(); };
        const auto schedule = [] {
            return Schedule(start, Date(21, September, 2017), 6 * Months, TARGET(), ModifiedFollowing, ModifiedFollowing,
                            DateGeneration::Backward, false);
        };
        const auto floater = [=](const Market& m) {
            auto bond = ext::make_shared<FloatingRateBond>(2, nominal, schedule(), ext::make_shared<Euribor6M>(m.curve),
                                                           Actual360());
            bond->setPricingEngine(ext::make_shared<DiscountingBondEngine>(m.discount));
            return bond;
        };
        return {
            {"swap",
             [=] {
                 const Market m;
                 const auto swap = makeSwap(m);
                 return instrument(swap, firstFloating(*swap), m);
             }},
            {"swaption",
             [=] {
                 const Market m;
                 const auto swap = makeSwap(m);
                 const auto swaption =
                     ext::make_shared<Swaption>(swap, ext::make_shared<EuropeanExercise>(Date(16, September, 2016)));
                 swaption->setPricingEngine(ext::make_shared<BlackSwaptionEngine>(m.discount, Handle<Quote>(m.vol)));
                 return instrument(swaption, swap, m,
                                   {{"volatility", bump(m.vol)},
                                    {"deep update of the swap", [swap] { swap->deepUpdate(); }}});
             }},
            {"cap",
             [=] {
                 const Market m;
                 const Leg leg = IborLeg(schedule(), ext::make_shared<Euribor6M>(m.curve)).withNotionals(nominal);
                 const auto cap = ext::make_shared<Cap>(leg, std::vector<Rate>{0.03});
                 cap->setPricingEngine(ext::make_shared<BlackCapFloorEngine>(m.discount, Handle<Quote>(m.vol)));
                 return instrument(cap, leg.front(), m, {{"volatility", bump(m.vol)}});
             }},
            {"floating-rate bond",
             [=] {
                 const Market m;
                 const auto bond = floater(m);
                 return instrument(bond, bond->cashflows().front(), m);
             }},
            {"fixed-rate bond",
             [=] {
                 const Market m;
                 const auto bond = ext::make_shared<FixedRateBond>(2, nominal, schedule(), std::vector<Rate>{0.03},
                                                                   Actual360());
                 bond->setPricingEngine(ext::make_shared<DiscountingBondEngine>(m.discount));
                 return instrument(bond, bond->cashflows().front(), m);
             }},
            {"composite",
             [=] {
                 const Market m;
                 const auto swap = makeSwap(m);
                 const auto composite = ext::make_shared<CompositeInstrument>();
                 composite->add(swap);
                 composite->subtract(floater(m), 0.5);
                 return instrument(composite, swap, m);
             }},
        };
    }
}

int main() {
    ReferenceWriter out("cashflows/lazy_cash_flows", QL_VERSION, "lazy_cash_flows_probe");
    const auto reset = [](bool fixed) {
        Settings::instance().evaluationDate() = fixed ? fixingDate + 1 : today;
        const Market m;
        ext::make_shared<Euribor6M>(m.curve)->addFixing(fixingDate, 0.05, true);
        ext::make_shared<Sofr>(m.curve)->addFixing(fixingDate, 0.05, true);
        ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, m.curve)->addFixing(fixingDate, 0.05, true);
    };
    const auto run = [&](const std::vector<std::pair<std::string, Make>>& makers) {
        for (const auto& [name, make] : makers) {
            reset(false);
            std::vector<std::string> names;
            for (const auto& c : make().changes)
                names.push_back(c.first);
            for (const auto& change : names) {
                // a new fixing only matters once it is in the past
                reset(change == "fixing");
                const Subject s = make();
                out.addCase(name + ": " + change, json::object(), steps(s, s.changes.at(change)));
            }
        }
    };
    run(cashFlows());
    run(instruments());

    // a calculation that fails, and what follows
    for (const std::string& name :
         {"Ibor coupon", "capped Ibor coupon", "digital Ibor coupon", "overnight coupon", "capped overnight coupon"}) {
        reset(false);
        for (const auto& [n, make] : cashFlows()) {
            if (n != name)
                continue;
            // the pricer is removed or the curve has no value: both let the calculation fail
            const Subject s = make();
            Watch watch(s);
            json seen;
            seen["first value"] = valueOf(s);
            const auto coupon = ext::dynamic_pointer_cast<FloatingRateCoupon>(s.object);
            const auto index = ext::dynamic_pointer_cast<IborIndex>(coupon->index());
            const auto curve = ext::dynamic_pointer_cast<FlatForward>(index->forwardingTermStructure().currentLink());
            Settings::instance().evaluationDate() = fixingDate + 2;
            index->clearFixings();
            seen["fixing gone"] = watch.take();
            seen["value without fixing"] = valueOf(s);
            index->addFixing(fixingDate, 0.05);
            seen["fixing back"] = watch.take();
            index->addFixing(fixingDate, 0.05);
            seen["fixing repeated"] = watch.take();
            if (name.find("overnight") != std::string::npos)
                index->addFixing(fixingDate + 1, 0.05);
            watch.take();
            seen["value with fixing"] = valueOf(s);
            out.addCase("failed: " + name, json::object(), seen);
            index->clearFixings();
        }
    }

    // One pricer for two coupons: a kept rate does not ask it, so it stays with the coupon that asked last.
    {
        reset(false);
        const Market m;
        const auto first = iborCoupon(m), second = iborCoupon(m, end, Date(21, September, 2016));
        const auto pricer = ext::make_shared<BlackIborCouponPricer>(m.optionletVol());
        const auto digital = ext::make_shared<DigitalIborCoupon>(first, 0.03, Position::Long, false, 0.01, 0.03);
        digital->setPricer(pricer);
        const auto capped = ext::make_shared<CappedFlooredCoupon>(first, 0.03);
        second->setPricer(pricer);
        json seen;
        seen["call"] = digital->callOptionRate();
        seen["put"] = digital->putOptionRate();
        seen["digital"] = digital->rate();
        seen["capped"] = capped->rate();
        seen["second"] = second->rate();
        seen["call after another coupon"] = digital->callOptionRate();
        seen["put after another coupon"] = digital->putOptionRate();
        seen["digital after another coupon"] = digital->rate();
        seen["capped after another coupon"] = capped->rate();
        capped->update();
        digital->update();
        seen["capped updated after another coupon"] = capped->rate();
        seen["digital updated after another coupon"] = digital->rate();
        capped->deepUpdate();
        seen["capped deeply updated"] = capped->rate();
        second->update();
        second->rate();
        digital->deepUpdate();
        seen["digital deeply updated"] = digital->rate();
        out.addCase("one pricer for two Ibor coupons", json::object(), seen);
    }
    {
        reset(false);
        const auto zero = ext::make_shared<UKRPI>();
        zero->addFixing(Date(1, December, 2012), 240.0, true);
        zero->addFixing(cpiBase, 250.0, true);
        zero->addFixing(cpiFixing, 265.0, true);
        const auto index = ext::make_shared<YoYInflationIndex>(zero);
        const auto pricer = ext::make_shared<BlackYoYInflationCouponPricer>(yoyVol(), Handle<YieldTermStructure>());
        const auto capped = [&](const Date& to) {
            const auto coupon = ext::make_shared<CappedFlooredYoYInflationCoupon>(yoyCoupon(index, to), 0.03);
            coupon->setPricer(pricer);
            return coupon;
        };
        const auto first = capped(yearEnd - 1 * Years), second = capped(yearEnd);
        json seen;
        seen["first"] = first->rate();
        seen["second"] = second->rate();
        seen["first again"] = first->rate();
        seen["second again"] = second->rate();
        first->update();
        seen["first updated"] = first->rate();
        first->deepUpdate();
        seen["first deeply updated"] = first->rate();
        out.addCase("one pricer for two capped year-on-year coupons", json::object(), seen);
    }

    // rates and amounts that are not kept, and the volatilities that a capped overnight coupon keeps
    {
        reset(false);
        const Market m;
        const auto coupon = overnightCoupon(m);
        const auto capped = ext::make_shared<CappedFlooredOvernightIndexedCoupon>(coupon, 0.035, 0.02);
        const auto pricer = ext::make_shared<BlackCompoundingOvernightIndexedCouponPricer>(m.optionletVol());
        capped->setPricer(pricer);
        json seen;
        seen["calculated by the caplet volatility"] = json::array({capped->isCalculated(), false});
        seen["caplet volatility"] = capped->effectiveCapletVolatility();
        seen["floorlet volatility"] = capped->effectiveFloorletVolatility();
        seen["calculated by the caplet volatility"][1] = capped->isCalculated();
        // the pricer goes on to another coupon
        const auto other = ext::make_shared<CappedFlooredOvernightIndexedCoupon>(overnightCoupon(m), 0.01, 0.005);
        other->setPricer(pricer);
        other->rate();
        seen["caplet volatility after another coupon"] = capped->effectiveCapletVolatility();
        coupon->accruedAmount(Date(1, October, 2015));
        out.addCase("volatilities of a capped overnight coupon", json::object(), seen);
    }
    {
        reset(false);
        json seen;
        const Date d(1, December, 2015);
        const auto calculated = [&](const std::string& name, const LazyObject& object, const std::function<void()>& f) {
            f();
            seen[name] = object.isCalculated();
        };
        const Market m;
        const FixedRateCoupon fixed(end, nominal, 0.03, Actual365Fixed(), start, end);
        calculated("accrued amount of a fixed-rate coupon", fixed, [&] { fixed.accruedAmount(d); });
        calculated("rate of a fixed-rate coupon", fixed, [&] { fixed.rate(); });
        calculated("amount of a fixed-rate coupon", fixed, [&] { fixed.amount(); });
        const auto ibor = iborCoupon(m);
        ibor->setPricer(ext::make_shared<BlackIborCouponPricer>());
        calculated("fixing of an Ibor coupon", *ibor, [&] { ibor->indexFixing(); });
        calculated("accrued amount of an Ibor coupon", *ibor, [&] { ibor->accruedAmount(d); });
        const auto adjusted = iborCoupon(m);
        adjusted->setPricer(ext::make_shared<BlackIborCouponPricer>());
        calculated("adjusted fixing of an Ibor coupon", *adjusted, [&] { adjusted->adjustedFixing(); });
        const auto overnight = overnightCoupon(m);
        calculated("accrued amount of an overnight coupon", *overnight, [&] { overnight->accruedAmount(d); });
        calculated("amount of an overnight coupon", *overnight, [&] { overnight->amount(); });
        const SimpleCashFlow simple(nominal, end);
        calculated("amount of a simple cash flow", simple, [&] { simple.amount(); });
        out.addCase("calculated", json::object(), seen);
    }
    out.write();
    return 0;
}
