// migration-harness/cpp/probes/instruments/instrument_details_probe.cpp
// What instruments listen to, which results they keep, and a few messages that no other probe has.

#include <ql/version.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/yoyinflationcoupon.hpp>
#include <ql/currencies/america.hpp>
#include <ql/currencies/asia.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/credit/cdsoption.hpp>
#include <ql/experimental/swaptions/irregularswap.hpp>
#include <ql/experimental/swaptions/irregularswaption.hpp>
#include <ql/indexes/bmaindex.hpp>
#include <ql/indexes/equityindex.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/instruments/assetswap.hpp>
#include <ql/instruments/bmaswap.hpp>
#include <ql/instruments/bondforward.hpp>
#include <ql/instruments/bonds/amortizingfixedratebond.hpp>
#include <ql/instruments/bonds/fixedratebond.hpp>
#include <ql/instruments/bonds/floatingratebond.hpp>
#include <ql/instruments/bonds/zerocouponbond.hpp>
#include <ql/instruments/capfloor.hpp>
#include <ql/instruments/claim.hpp>
#include <ql/instruments/compositeinstrument.hpp>
#include <ql/instruments/constnotionalcrosscurrencybasisswap.hpp>
#include <ql/instruments/constnotionalcrosscurrencyfixedvsfloatingswap.hpp>
#include <ql/instruments/constnotionalcrosscurrencyswap.hpp>
#include <ql/instruments/cpiswap.hpp>
#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/instruments/equitytotalreturnswap.hpp>
#include <ql/instruments/floatfloatswap.hpp>
#include <ql/instruments/forwardrateagreement.hpp>
#include <ql/instruments/inflationcapfloor.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/instruments/multiassetoption.hpp>
#include <ql/instruments/multipleresetsswap.hpp>
#include <ql/instruments/nonstandardswap.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/instruments/overnightindexfuture.hpp>
#include <ql/instruments/payoffs.hpp>
#include <ql/instruments/stock.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/instruments/yearonyearinflationswap.hpp>
#include <ql/instruments/zerocouponinflationswap.hpp>
#include <ql/instruments/zerocouponswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include <string>
#include <vector>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    //! how often it was told of a change
    struct Listener : Observer {
        int heard = 0;
        void update() override { ++heard; }
    };

    //! a value that the test chooses, and an end that the test chooses
    struct Component : Instrument {
        Real value;
        bool over = false;
        explicit Component(Real v) : value(v) {}
        bool isExpired() const override { return over; }
        void performCalculations() const override { NPV_ = value; }
        void setOver(bool b) { over = b; update(); }
    };

    //! an engine for swaps in several currencies that knows the value only
    struct ValueOnly : ConstNotionalCrossCurrencySwap::engine {
        void calculate() const override { results_.value = 7.0; }
    };

    json number(Real x) { return x == Null<Real>() ? json("null") : json(x); }

    json attempt(const std::function<json()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return json{{"error", e.what()}};
        }
    }

    std::vector<std::pair<std::string, Leg>> legs(const Swap& s) {
        std::vector<std::pair<std::string, Leg>> result;
        for (Size i = 0; i < s.numberOfLegs(); ++i)
            result.emplace_back("leg " + std::to_string(i), s.leg(i));
        return result;
    }

}

int main() {
    ReferenceWriter out("instruments/instrument_details", QL_VERSION, "instrument_details_probe");
    const Date today(16, September, 2015), start(18, September, 2015), end(18, September, 2017);
    Settings::instance().evaluationDate() = today;

    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto schedule = [&](const Period& tenor) {
        return Schedule(start, end, tenor, TARGET(), ModifiedFollowing, ModifiedFollowing, DateGeneration::Backward,
                        false);
    };
    const Schedule annual = schedule(1 * Years), semiannual = schedule(6 * Months), quarterly = schedule(3 * Months);
    const Thirty360 thirty360(Thirty360::BondBasis);
    const auto euribor = ext::make_shared<Euribor6M>(curve);
    const auto euribor3m = ext::make_shared<Euribor3M>(curve);
    const auto sofr = ext::make_shared<Sofr>(curve);
    const auto ukrpi = ext::make_shared<UKRPI>();

    // messages
    const auto message = [&](const std::string& name, const std::function<void()>& f) {
        out.addCase("message/" + name, json::object(), attempt([&]() -> json { f(); return "no error"; }));
    };
    const auto inCurrency = [&](const Currency& c) {
        return ext::make_shared<IborIndex>("Index", 6 * Months, 2, c, TARGET(), ModifiedFollowing, false, Actual360(),
                                           curve);
    };
    for (const auto& [name, currency] :
         std::vector<std::pair<std::string, Currency>>{{"PLN", PLNCurrency()}, {"THB", THBCurrency()}, {"none", {}}}) {
        message("make vanilla swap/tenor/" + name, [&] {
            const ext::shared_ptr<VanillaSwap> s = MakeVanillaSwap(5 * Years, inCurrency(currency), 0.03);
        });
        message("make vanilla swap/day counter/" + name, [&] {
            const ext::shared_ptr<VanillaSwap> s =
                MakeVanillaSwap(5 * Years, inCurrency(currency), 0.03).withFixedLegTenor(1 * Years);
        });
    }
    const auto cds = ext::make_shared<CreditDefaultSwap>(Protection::Buyer, 100.0, 0.01, quarterly, Following,
                                                         Actual360());
    const CdsOption option(cds, ext::make_shared<EuropeanExercise>(start));
    const Instrument& cdsOption = option;
    message("cds option/arguments", [&] { CreditDefaultSwap::arguments a; cdsOption.setupArguments(&a); });
    message("cds option/results", [&] { Instrument::results r; cdsOption.fetchResults(&r); });
    const MultiAssetOption basket(ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0),
                                  ext::make_shared<EuropeanExercise>(end));
    const Instrument& multiAsset = basket;
    message("multi-asset option/results", [&] { Instrument::results r; r.reset(); multiAsset.fetchResults(&r); });
    message("multi-asset option/results with greeks", [&] {
        MultiAssetOption::results r;
        r.reset();
        multiAsset.fetchResults(&r);
    });
    for (const TimeUnit units : {Hours, Minutes, Seconds})
        message("sinking notionals/" + std::to_string(Integer(units)),
                [&] { sinkingNotionals(Period(48, units), Monthly, 0.05, 100.0); });

    // an exercise until one date has no order to check, not even if that date is missing
    for (const auto& [name, last] : std::vector<std::pair<std::string, Date>>{{"a date", today}, {"no date", Date()}})
        out.addCase("american exercise/" + name, json::object(), attempt([&, d = last]() -> json {
            const AmericanExercise exercise(d);
            return {exercise.date(0).serialNumber(), exercise.lastDate().serialNumber()};
        }));

    // values and other results of a stock and of a composite
    const auto addResults = [&](const std::string& name, const Instrument& instrument) {
        out.addCase(name, json::object(),
                    json{{"NPV", attempt([&] { return json(instrument.NPV()); })},
                         {"errorEstimate", attempt([&] { return json(instrument.errorEstimate()); })},
                         {"valuationDate", attempt([&] { return json(instrument.valuationDate().serialNumber()); })},
                         {"additionalResults", attempt([&] { return json(instrument.additionalResults().size()); })}});
    };
    addResults("stock", Stock(Handle<Quote>(ext::make_shared<SimpleQuote>(10.0))));
    addResults("stock without quote", Stock(Handle<Quote>()));
    {
        const std::vector<std::pair<Real, Real>> parts = {{1.0e16, 1.0}, {1.0, 1.0}, {1.0, 1.0}, {1.0e16, -1.0}, {0.1, 3.0}};
        CompositeInstrument composite;
        std::vector<ext::shared_ptr<Component>> components;
        for (const auto& [value, multiplier] : parts) {
            components.push_back(ext::make_shared<Component>(value));
            composite.add(components.back(), multiplier);
        }
        addResults("composite/alive", composite);
        for (const auto& c : components)
            c->setOver(true);
        addResults("composite/expired", composite);
        for (const auto& c : components)
            c->setOver(false);
        addResults("composite/alive again", composite);
    }

    // results in the currency of the leg
    {
        const Leg first = FixedRateLeg(annual).withNotionals(100.0).withCouponRates(0.02, thirty360);
        const Leg second = FixedRateLeg(annual).withNotionals(110.0).withCouponRates(0.03, thirty360);
        ConstNotionalCrossCurrencySwap swap(first, EURCurrency(), second, USDCurrency());
        const auto results = [&](const std::string& name) {
            json values = json::object();
            for (Size i = 0; i < 3; ++i) {
                const std::string leg = " " + std::to_string(i);
                values["NPV" + leg] = attempt([&] { return number(swap.inCcyLegNPV(i)); });
                values["BPS" + leg] = attempt([&] { return number(swap.inCcyLegBPS(i)); });
                values["discount" + leg] = attempt([&] { return number(swap.npvDateDiscounts(i)); });
            }
            out.addCase("in the currency of the leg/" + name, json::object(), values);
        };
        results("no engine");
        swap.setPricingEngine(ext::make_shared<ValueOnly>());
        results("engine without them");
        Settings::instance().evaluationDate() = end + 10;
        results("expired");
        Settings::instance().evaluationDate() = today;
    }

    // what an instrument listens to
    const auto listens = [&](const std::string& name, const ext::shared_ptr<Instrument>& instrument,
                             const std::vector<std::pair<std::string, ext::shared_ptr<Observable>>>& others,
                             const std::vector<std::pair<std::string, Leg>>& flows) {
        Listener listener;
        instrument->alwaysForwardNotifications();
        listener.registerWith(instrument);
        const auto heard = [&](const std::function<void()>& change) {
            listener.heard = 0;
            change();
            return listener.heard;
        };
        json result = json::object();
        result["evaluation date"] = heard([&] { Settings::instance().evaluationDate() = today + 1; });
        Settings::instance().evaluationDate() = today;
        for (const auto& [what, subject] : others)
            result[what] = heard([&, s = subject] { s->notifyObservers(); });
        for (const auto& [what, leg] : flows) {
            json one = json::array();
            for (const auto& cf : leg)
                one.push_back(heard([&] { cf->notifyObservers(); }));
            result[what] = one;
        }
        out.addCase("listens/" + name, json::object(), result);
    };
    const auto swapListens = [&](const std::string& name, const ext::shared_ptr<Swap>& swap,
                                 const std::vector<std::pair<std::string, ext::shared_ptr<Observable>>>& others) {
        listens(name, swap, others, legs(*swap));
    };

    const Leg fixedLeg = FixedRateLeg(annual).withNotionals(100.0).withCouponRates(0.02, thirty360);
    const Leg floatingLeg = IborLeg(semiannual, euribor).withNotionals(100.0).withPaymentDayCounter(Actual360());
    const auto vanilla = ext::make_shared<VanillaSwap>(Swap::Payer, 100.0, annual, 0.025, thirty360, semiannual,
                                                       euribor, 0.0, Actual360());
    const auto bond = ext::make_shared<FixedRateBond>(2, 100.0, annual, std::vector<Rate>{0.04}, thirty360);

    swapListens("Swap of two legs", ext::make_shared<Swap>(fixedLeg, floatingLeg), {{"index", euribor}});
    swapListens("Swap of many legs",
                ext::make_shared<Swap>(std::vector<Leg>{fixedLeg, floatingLeg}, std::vector<bool>{true, false}),
                {{"index", euribor}});
    swapListens("VanillaSwap", vanilla, {{"index", euribor}});
    swapListens("OvernightIndexedSwap",
                ext::make_shared<OvernightIndexedSwap>(Swap::Payer, 100.0, annual, 0.025, Actual360(), sofr),
                {{"index", sofr}});
    swapListens("MultipleResetsSwap",
                ext::make_shared<MultipleResetsSwap>(Swap::Payer, 100.0, annual, 0.025, thirty360, quarterly, euribor3m,
                                                     2),
                {{"index", euribor3m}});
    swapListens("ZeroCouponSwap, payment",
                ext::make_shared<ZeroCouponSwap>(Swap::Payer, 100.0, start, end, 5.0, euribor, TARGET()),
                {{"index", euribor}});
    swapListens("ZeroCouponSwap, rate",
                ext::make_shared<ZeroCouponSwap>(Swap::Payer, 100.0, start, end, 0.02, Actual365Fixed(), euribor,
                                                 TARGET()),
                {{"index", euribor}});
    {
        const auto libor = ext::make_shared<USDLibor>(3 * Months, curve);
        const auto bma = ext::make_shared<BMAIndex>(curve);
        swapListens("BMASwap",
                    ext::make_shared<BMASwap>(Swap::Payer, 100.0, quarterly, 0.75, 0.001, libor, Actual360(), quarterly,
                                              bma, Actual360()),
                    {{"index", libor}, {"other index", bma}});
    }
    swapListens("FloatFloatSwap",
                ext::make_shared<FloatFloatSwap>(Swap::Payer, 100.0, 100.0, semiannual, euribor, Actual360(), quarterly,
                                                 euribor3m, Actual360()),
                {{"index", euribor}, {"other index", euribor3m}});
    swapListens("NonstandardSwap", ext::make_shared<NonstandardSwap>(*vanilla), {{"index", euribor}});
    swapListens("IrregularSwap", ext::make_shared<IrregularSwap>(Swap::Payer, fixedLeg, floatingLeg),
                {{"index", euribor}});
    swapListens("AssetSwap",
                ext::make_shared<AssetSwap>(true, bond, 98.5, euribor, 0.001, Schedule(), Actual360(), true),
                {{"index", euribor}, {"bond", bond}});
    swapListens("CPISwap",
                ext::make_shared<CPISwap>(CPISwap::Payer, 100.0, true, 0.001, Actual360(), semiannual,
                                          ModifiedFollowing, 2, euribor, 0.01, 290.0, Actual365Fixed(), annual,
                                          ModifiedFollowing, 3 * Months, ukrpi),
                {{"index", euribor}, {"other index", ukrpi}});
    {
        const auto yoy = ext::make_shared<YoYInflationIndex>(ukrpi);
        swapListens("YearOnYearInflationSwap",
                    ext::make_shared<YearOnYearInflationSwap>(Swap::Payer, 100.0, annual, 0.025, Actual365Fixed(),
                                                              annual, yoy, 3 * Months, CPI::Flat, 0.001,
                                                              Actual365Fixed(), UnitedKingdom()),
                    {{"index", yoy}});
        const Leg yoyLeg = yoyInflationLeg(annual, UnitedKingdom(), yoy, 3 * Months, CPI::Flat)
                               .withNotionals(100.0)
                               .withPaymentDayCounter(Actual365Fixed());
        listens("YoYInflationCap",
                ext::make_shared<YoYInflationCap>(yoyLeg, std::vector<Rate>{0.03}), {{"index", yoy}},
                {{"leg 0", yoyLeg}});
    }
    swapListens("ZeroCouponInflationSwap",
                ext::make_shared<ZeroCouponInflationSwap>(Swap::Payer, 100.0, start, end, UnitedKingdom(),
                                                          ModifiedFollowing, Actual365Fixed(), 0.03, ukrpi, 3 * Months,
                                                          CPI::Flat),
                {{"index", ukrpi}});
    {
        const auto equity = ext::make_shared<EquityIndex>("equity", TARGET(), EURCurrency(), curve);
        swapListens("EquityTotalReturnSwap",
                    ext::make_shared<EquityTotalReturnSwap>(Swap::Payer, 100.0, semiannual, equity, euribor,
                                                            Actual360(), 0.001),
                    {{"index", euribor}, {"other index", equity}});
    }
    swapListens("ConstNotionalCrossCurrencySwap of two legs",
                ext::make_shared<ConstNotionalCrossCurrencySwap>(fixedLeg, USDCurrency(), floatingLeg, EURCurrency()),
                {{"index", euribor}});
    swapListens("ConstNotionalCrossCurrencySwap of many legs",
                ext::make_shared<ConstNotionalCrossCurrencySwap>(
                    std::vector<Leg>{fixedLeg, floatingLeg}, std::vector<bool>{true, false},
                    std::vector<Currency>{USDCurrency(), EURCurrency()}),
                {{"index", euribor}});
    swapListens("ConstNotionalCrossCurrencyFixedVsFloatingSwap",
                ext::make_shared<ConstNotionalCrossCurrencyFixedVsFloatingSwap>(
                    Swap::Payer, 100.0, USDCurrency(), annual, 0.02, thirty360, Following, 0, TARGET(), 90.0,
                    EURCurrency(), semiannual, euribor, 0.001, Following, 0, TARGET()),
                {{"index", euribor}});
    swapListens("ConstNotionalCrossCurrencyBasisSwap",
                ext::make_shared<ConstNotionalCrossCurrencyBasisSwap>(100.0, USDCurrency(), quarterly, sofr, 0.0, 1.0,
                                                                      90.0, EURCurrency(), semiannual, euribor, 0.001,
                                                                      1.0),
                {{"index", sofr}, {"other index", euribor}});

    listens("FixedRateBond", bond, {}, {{"leg 0", bond->cashflows()}});
    {
        const auto floater = ext::make_shared<FloatingRateBond>(2, 100.0, semiannual, euribor, Actual360());
        listens("FloatingRateBond", floater, {{"index", euribor}}, {{"leg 0", floater->cashflows()}});
        const auto zero = ext::make_shared<ZeroCouponBond>(2, TARGET(), 100.0, end);
        listens("ZeroCouponBond", zero, {}, {{"leg 0", zero->cashflows()}});
    }
    listens("BondForward",
            ext::make_shared<BondForward>(start, start + 6 * Months, Position::Long, 100.0, 2, Actual365Fixed(),
                                          TARGET(), Following, bond, curve, curve),
            {{"bond", bond}, {"curve", *curve}}, {});
    listens("CapFloor", ext::make_shared<Cap>(floatingLeg, std::vector<Rate>{0.03}), {{"index", euribor}},
            {{"leg 0", floatingLeg}});
    listens("Swaption", ext::make_shared<Swaption>(vanilla, ext::make_shared<EuropeanExercise>(start)),
            {{"swap", vanilla}, {"index", euribor}}, legs(*vanilla));
    {
        const auto irregular = ext::make_shared<IrregularSwap>(Swap::Payer, fixedLeg, floatingLeg);
        listens("IrregularSwaption",
                ext::make_shared<IrregularSwaption>(irregular, ext::make_shared<EuropeanExercise>(start)),
                {{"swap", irregular}, {"index", euribor}}, {});
    }
    {
        const auto claim = ext::make_shared<FaceValueClaim>();
        const auto swap = ext::make_shared<CreditDefaultSwap>(Protection::Buyer, 100.0, 0.01, quarterly, Following,
                                                              Actual360(), true, true, Date(), claim);
        listens("CreditDefaultSwap", swap, {{"claim", claim}}, {{"leg 0", swap->coupons()}});
        listens("CdsOption", ext::make_shared<CdsOption>(swap, ext::make_shared<EuropeanExercise>(start)),
                {{"swap", swap}}, {{"leg 0", swap->coupons()}});
    }
    listens("ForwardRateAgreement",
            ext::make_shared<ForwardRateAgreement>(euribor, start, Position::Long, 0.03, 100.0, curve),
            {{"index", euribor}, {"curve", *curve}}, {});
    {
        const auto adjustment = ext::make_shared<SimpleQuote>(0.0);
        listens("OvernightIndexFuture",
                ext::make_shared<OvernightIndexFuture>(sofr, start, end, Handle<Quote>(adjustment)),
                {{"index", sofr}, {"quote", adjustment}}, {});
        const auto price = ext::make_shared<SimpleQuote>(10.0);
        listens("Stock", ext::make_shared<Stock>(Handle<Quote>(price)), {{"quote", price}}, {});
    }
    {
        const auto composite = ext::make_shared<CompositeInstrument>();
        composite->add(bond);
        listens("CompositeInstrument", composite, {{"bond", bond}}, {{"leg 0", bond->cashflows()}});
    }
    out.write();
    return 0;
}
