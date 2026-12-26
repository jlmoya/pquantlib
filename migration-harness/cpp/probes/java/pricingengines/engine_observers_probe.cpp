// migration-harness/cpp/probes/pricingengines/engine_observers_probe.cpp
// Which of its inputs reach an engine or an instrument: every input notifies once, and the probe notes who hears it.

#include <ql/version.hpp>
#include <ql/cashflows/conundrumpricer.hpp>
#include <ql/currencies/america.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/callablebonds/blackcallablebondengine.hpp>
#include <ql/experimental/callablebonds/treecallablebondengine.hpp>
#include <ql/experimental/catbonds/catrisk.hpp>
#include <ql/experimental/catbonds/montecarlocatbondengine.hpp>
#include <ql/experimental/credit/basket.hpp>
#include <ql/experimental/credit/nthtodefault.hpp>
#include <ql/experimental/finitedifferences/fdornsteinuhlenbeckvanillaengine.hpp>
#include <ql/experimental/inflation/cpicapfloorengines.hpp>
#include <ql/experimental/inflation/cpicapfloortermpricesurface.hpp>
#include <ql/experimental/swaptions/haganirregularswaptionengine.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/instruments/bondforward.hpp>
#include <ql/instruments/bonds/zerocouponbond.hpp>
#include <ql/instruments/compositeinstrument.hpp>
#include <ql/instruments/europeanoption.hpp>
#include <ql/instruments/forwardrateagreement.hpp>
#include <ql/instruments/fxforward.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/instruments/stock.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/varianceswap.hpp>
#include <ql/math/interpolations/bilinearinterpolation.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/models/shortrate/twofactormodels/g2.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/pricingengines/bond/riskybondengine.hpp>
#include <ql/pricingengines/capfloor/analyticcapfloorengine.hpp>
#include <ql/pricingengines/capfloor/bacheliercapfloorengine.hpp>
#include <ql/pricingengines/capfloor/blackcapfloorengine.hpp>
#include <ql/pricingengines/capfloor/gaussian1dcapfloorengine.hpp>
#include <ql/pricingengines/capfloor/treecapfloorengine.hpp>
#include <ql/pricingengines/credit/integralcdsengine.hpp>
#include <ql/pricingengines/credit/isdacdsengine.hpp>
#include <ql/pricingengines/credit/midpointcdsengine.hpp>
#include <ql/pricingengines/forward/discountingfxforwardengine.hpp>
#include <ql/pricingengines/forward/mcvarianceswapengine.hpp>
#include <ql/pricingengines/forward/replicatingvarianceswapengine.hpp>
#include <ql/pricingengines/futures/discountingperpetualfuturesengine.hpp>
#include <ql/pricingengines/inflation/inflationcapfloorengines.hpp>
#include <ql/pricingengines/swap/cvaswapengine.hpp>
#include <ql/pricingengines/swap/discountingconstnotionalcrosscurrencyswapengine.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/pricingengines/swap/treeswapengine.hpp>
#include <ql/pricingengines/swaption/blackswaptionengine.hpp>
#include <ql/pricingengines/swaption/fdg2swaptionengine.hpp>
#include <ql/pricingengines/swaption/fdhullwhiteswaptionengine.hpp>
#include <ql/pricingengines/swaption/g2swaptionengine.hpp>
#include <ql/pricingengines/swaption/gaussian1dfloatfloatswaptionengine.hpp>
#include <ql/pricingengines/swaption/gaussian1djamshidianswaptionengine.hpp>
#include <ql/pricingengines/swaption/gaussian1dnonstandardswaptionengine.hpp>
#include <ql/pricingengines/swaption/gaussian1dswaptionengine.hpp>
#include <ql/pricingengines/swaption/jamshidianswaptionengine.hpp>
#include <ql/pricingengines/swaption/treeswaptionengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/ornsteinuhlenbeckprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/volatility/inflation/yoyinflationoptionletvolatilitystructure.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct Ear : Observer {
        bool heard = false;
        void update() override { heard = true; }
    };

    using Subjects = std::vector<std::pair<std::string, ext::shared_ptr<Observable>>>;

    //! what the listener forwards of the notifications of its subjects
    json heard(const ext::shared_ptr<Observable>& listener, const Subjects& subjects) {
        const auto ear = ext::make_shared<Ear>();
        ear->registerWith(listener);
        json result = json::object();
        for (const auto& [name, subject] : subjects) {
            ear->heard = false;
            subject->notifyObservers();
            result[name] = ear->heard;
        }
        return result;
    }

}

int main() {
    ReferenceWriter out("pricingengines/engine_observers", QL_VERSION, "engine_observers_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Calendar cal = TARGET();

    const auto engine = [&](const std::string& name, const ext::shared_ptr<PricingEngine>& e, const Subjects& s) {
        out.addCase(name, json::object(), heard(e, s));
    };
    const auto instrument = [&](const std::string& name, const ext::shared_ptr<Instrument>& i, Subjects s) {
        i->alwaysForwardNotifications();
        s.emplace_back("evaluation date", Settings::instance().evaluationDate());
        out.addCase(name, json::object(), heard(i, s));
    };
    const auto flat = [&] { return ext::make_shared<FlatForward>(today, 0.03, dc); };
    const auto quote = [](Real value) { return ext::make_shared<SimpleQuote>(value); };
    const auto handle = [](const ext::shared_ptr<YieldTermStructure>& c) { return Handle<YieldTermStructure>(c); };
    const auto of = [](const ext::shared_ptr<Quote>& q) { return Handle<Quote>(q); };

    const auto curve = flat(), foreign = flat(), own = flat();
    const auto vol = quote(0.2), oas = quote(0.001), fx = quote(1.1);
    const auto hazard = ext::make_shared<FlatHazardRate>(today, 0.01, dc);
    const auto ownHazard = ext::make_shared<FlatHazardRate>(today, 0.02, dc);
    const Handle<DefaultProbabilityTermStructure> defaults(hazard), ownDefaults(ownHazard);
    const auto hullWhite = ext::make_shared<HullWhite>(handle(own), 0.05, 0.01);
    const auto gsr = ext::make_shared<Gsr>(handle(own), std::vector<Date>{}, std::vector<Real>{0.01}, 0.05);
    const auto swaptionVol = ext::make_shared<ConstantSwaptionVolatility>(today, cal, Following, 0.2, dc);
    const auto optionletVol = ext::make_shared<ConstantOptionletVolatility>(today, cal, Following, 0.2, dc);
    const auto normalVol = ext::make_shared<ConstantOptionletVolatility>(today, cal, Following, 0.01, dc, Normal);
    const auto yoyVol = ext::make_shared<ConstantYoYOptionletVolatility>(
        0.01, 0, cal, Following, dc, 3 * Months, Monthly, false);
    const auto yoyIndex = ext::make_shared<YoYInflationIndex>(ext::make_shared<EUHICP>());

    const Subjects modelAndCurve = {{"model", hullWhite}, {"curve", curve}};
    engine("AnalyticCapFloorEngine", ext::make_shared<AnalyticCapFloorEngine>(hullWhite, handle(curve)), modelAndCurve);
    engine("TreeCapFloorEngine", ext::make_shared<TreeCapFloorEngine>(hullWhite, 10, handle(curve)), modelAndCurve);
    engine("BlackCapFloorEngine", ext::make_shared<BlackCapFloorEngine>(handle(curve), of(vol)),
           {{"curve", curve}, {"volatility", vol}});
    engine("BlackCapFloorEngine structure",
           ext::make_shared<BlackCapFloorEngine>(handle(curve), Handle<OptionletVolatilityStructure>(optionletVol)),
           {{"curve", curve}, {"volatility", optionletVol}});
    engine("BachelierCapFloorEngine", ext::make_shared<BachelierCapFloorEngine>(handle(curve), of(vol)),
           {{"curve", curve}, {"volatility", vol}});
    engine("BachelierCapFloorEngine structure",
           ext::make_shared<BachelierCapFloorEngine>(handle(curve), Handle<OptionletVolatilityStructure>(normalVol)),
           {{"curve", curve}, {"volatility", normalVol}});
    engine("YoYInflationBlackCapFloorEngine",
           ext::make_shared<YoYInflationBlackCapFloorEngine>(
               yoyIndex, Handle<YoYOptionletVolatilitySurface>(yoyVol), handle(curve)),
           {{"index", yoyIndex}, {"volatility", yoyVol}, {"curve", curve}});

    engine("DiscountingSwapEngine", ext::make_shared<DiscountingSwapEngine>(handle(curve)), {{"curve", curve}});
    engine("TreeVanillaSwapEngine", ext::make_shared<TreeVanillaSwapEngine>(hullWhite, 10, handle(curve)),
           modelAndCurve);
    engine("CounterpartyAdjSwapEngine quote",
           ext::make_shared<CounterpartyAdjSwapEngine>(handle(curve), of(vol), defaults, 0.4, ownDefaults, 0.4),
           {{"curve", curve}, {"volatility", vol}, {"counterparty", hazard}, {"investor", ownHazard}});
    const auto inner = ext::make_shared<BlackSwaptionEngine>(handle(foreign), 0.2);
    engine("CounterpartyAdjSwapEngine engine",
           ext::make_shared<CounterpartyAdjSwapEngine>(handle(curve), Handle<PricingEngine>(inner), defaults, 0.4,
                                                       ownDefaults, 0.4),
           {{"curve", curve}, {"engine", inner}, {"counterparty", hazard}, {"investor", ownHazard}});
    engine("DiscountingConstNotionalCrossCurrencySwapEngine",
           ext::make_shared<DiscountingConstNotionalCrossCurrencySwapEngine>(
               EURCurrency(), handle(curve), USDCurrency(), handle(foreign), of(fx)),
           {{"domestic", curve}, {"foreign", foreign}, {"spot", fx}});
    engine("DiscountingFxForwardEngine",
           ext::make_shared<DiscountingFxForwardEngine>(handle(curve), handle(foreign), of(fx)),
           {{"source", curve}, {"target", foreign}, {"spot", fx}});
    engine("DiscountingPerpetualFuturesEngine",
           ext::make_shared<DiscountingPerpetualFuturesEngine>(
               handle(curve), handle(foreign), of(fx), std::vector<Time>{0.0, 1.0}, std::vector<Rate>{0.01, 0.01},
               std::vector<Spread>{0.0, 0.0}),
           {{"domestic", curve}, {"foreign", foreign}, {"spot", fx}});

    engine("TreeSwaptionEngine", ext::make_shared<TreeSwaptionEngine>(hullWhite, 10, handle(curve)), modelAndCurve);
    engine("JamshidianSwaptionEngine", ext::make_shared<JamshidianSwaptionEngine>(hullWhite, handle(curve)),
           modelAndCurve);
    engine("BlackSwaptionEngine", ext::make_shared<BlackSwaptionEngine>(handle(curve), of(vol)),
           {{"curve", curve}, {"volatility", vol}});
    engine("BlackSwaptionEngine structure",
           ext::make_shared<BlackSwaptionEngine>(handle(curve), Handle<SwaptionVolatilityStructure>(swaptionVol)),
           {{"curve", curve}, {"volatility", swaptionVol}});
    engine("BachelierSwaptionEngine", ext::make_shared<BachelierSwaptionEngine>(handle(curve), of(vol)),
           {{"curve", curve}, {"volatility", vol}});
    engine("HaganIrregularSwaptionEngine",
           ext::make_shared<HaganIrregularSwaptionEngine>(Handle<SwaptionVolatilityStructure>(swaptionVol),
                                                          handle(curve)),
           {{"curve", curve}, {"volatility", swaptionVol}});
    engine("Gaussian1dSwaptionEngine",
           ext::make_shared<Gaussian1dSwaptionEngine>(gsr, 64, 7.0, true, false, handle(curve)),
           {{"model", gsr}, {"curve", curve}});
    engine("Gaussian1dNonstandardSwaptionEngine",
           ext::make_shared<Gaussian1dNonstandardSwaptionEngine>(gsr, 64, 7.0, true, false, of(oas), handle(curve)),
           {{"model", gsr}, {"spread", oas}, {"curve", curve}});
    engine("Gaussian1dFloatFloatSwaptionEngine",
           ext::make_shared<Gaussian1dFloatFloatSwaptionEngine>(gsr, 64, 7.0, true, false, of(oas), handle(curve)),
           {{"model", gsr}, {"spread", oas}, {"curve", curve}});

    const auto g2 = ext::make_shared<G2>(handle(own));
    engine("Gaussian1dCapFloorEngine",
           ext::make_shared<Gaussian1dCapFloorEngine>(gsr, 64, 7.0, true, false, handle(curve)),
           {{"model", gsr}, {"curve", curve}});
    engine("Gaussian1dJamshidianSwaptionEngine", ext::make_shared<Gaussian1dJamshidianSwaptionEngine>(gsr),
           {{"model", gsr}});
    engine("G2SwaptionEngine", ext::make_shared<G2SwaptionEngine>(g2, 6.0, 16), {{"model", g2}});
    engine("FdG2SwaptionEngine", ext::make_shared<FdG2SwaptionEngine>(g2), {{"model", g2}});
    engine("FdHullWhiteSwaptionEngine", ext::make_shared<FdHullWhiteSwaptionEngine>(hullWhite),
           {{"model", hullWhite}});

    engine("DiscountingBondEngine", ext::make_shared<DiscountingBondEngine>(handle(curve)), {{"curve", curve}});
    engine("RiskyBondEngine", ext::make_shared<RiskyBondEngine>(defaults, 0.4, handle(curve)),
           {{"curve", curve}, {"defaults", hazard}});
    engine("BlackCallableFixedRateBondEngine",
           ext::make_shared<BlackCallableFixedRateBondEngine>(of(vol), handle(curve)),
           {{"curve", curve}, {"volatility", vol}});
    engine("TreeCallableFixedRateBondEngine",
           ext::make_shared<TreeCallableFixedRateBondEngine>(hullWhite, 10, handle(curve)), modelAndCurve);
    engine("MonteCarloCatBondEngine",
           ext::make_shared<MonteCarloCatBondEngine>(ext::make_shared<BetaRisk>(100.0, 100.0, 10.0, 15.0),
                                                     handle(curve)),
           {{"curve", curve}});
    engine("MidPointCdsEngine", ext::make_shared<MidPointCdsEngine>(defaults, 0.4, handle(curve)),
           {{"curve", curve}, {"defaults", hazard}});
    engine("IntegralCdsEngine", ext::make_shared<IntegralCdsEngine>(1 * Months, defaults, 0.4, handle(curve)),
           {{"curve", curve}, {"defaults", hazard}});
    engine("IsdaCdsEngine", ext::make_shared<IsdaCdsEngine>(defaults, 0.4, handle(curve)),
           {{"curve", curve}, {"defaults", hazard}});

    const auto spot = quote(100.0);
    const auto process = ext::make_shared<BlackScholesProcess>(
        of(spot), handle(curve), Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, cal, 0.2, dc)));
    engine("ReplicatingVarianceSwapEngine",
           ext::make_shared<ReplicatingVarianceSwapEngine>(process, 5.0, std::vector<Real>{100.0, 105.0},
                                                           std::vector<Real>{95.0, 100.0}),
           {{"process", process}, {"spot", spot}});
    engine("MCVarianceSwapEngine", MakeMCVarianceSwapEngine<PseudoRandom>(process).withStepsPerYear(10).withSamples(10),
           {{"process", process}, {"spot", spot}});
    const auto reverting = ext::make_shared<OrnsteinUhlenbeckProcess>(1.0, 0.2, 3.0, 3.0);
    engine("FdOrnsteinUhlenbeckVanillaEngine", ext::make_shared<FdOrnsteinUhlenbeckVanillaEngine>(reverting, curve),
           {{"process", reverting}, {"curve", curve}});
    const auto zeroInflation = ext::make_shared<ZeroInflationCurve>(
        today, std::vector<Date>{Date(1, June, 2015), today + 5000}, std::vector<Rate>{0.02, 0.02}, Monthly, dc);
    const auto hicp = ext::make_shared<EUHICP>(Handle<ZeroInflationTermStructure>(zeroInflation));
    hicp->addFixing(Date(1, June, 2015), 100.0);
    const auto prices = ext::make_shared<InterpolatedCPICapFloorTermPriceSurface<Bilinear>>(
        1.0, 0.02, 3 * Months, cal, ModifiedFollowing, dc, hicp, CPI::Flat, handle(curve),
        std::vector<Rate>{0.02, 0.03}, std::vector<Rate>{0.01, 0.02}, std::vector<Period>{1 * Years, 3 * Years},
        Matrix(2, 2, 10.0), Matrix(2, 2, 10.0));
    engine("InterpolatingCPICapFloorEngine",
           ext::make_shared<InterpolatingCPICapFloorEngine>(Handle<CPICapFloorTermPriceSurface>(prices)),
           {{"prices", prices}});

    // coupon pricers
    const auto reversion = quote(0.03);
    const Subjects pricer = {{"mean reversion", reversion}, {"volatility", swaptionVol}};
    const Handle<SwaptionVolatilityStructure> smile(swaptionVol);
    out.addCase("NumericHaganPricer", json::object(),
                heard(ext::make_shared<NumericHaganPricer>(smile, GFunctionFactory::Standard, of(reversion)), pricer));
    out.addCase("AnalyticHaganPricer", json::object(),
                heard(ext::make_shared<AnalyticHaganPricer>(smile, GFunctionFactory::Standard, of(reversion)), pricer));

    // instruments
    const Date later = today + 365;
    const auto bond = ext::make_shared<ZeroCouponBond>(2, cal, 100.0, today + 1000);
    const auto stock = ext::make_shared<Stock>(of(fx));
    const auto composite = ext::make_shared<CompositeInstrument>();
    composite->add(stock);
    const auto euribor = ext::make_shared<Euribor6M>(handle(own));
    instrument("Stock", stock, {{"quote", fx}});
    instrument("CompositeInstrument", composite, {{"quote", fx}});
    instrument("ZeroCouponBond", bond, {});
    instrument("EuropeanOption",
               ext::make_shared<EuropeanOption>(ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0),
                                                ext::make_shared<EuropeanExercise>(later)),
               {});
    instrument("VarianceSwap", ext::make_shared<VarianceSwap>(Position::Long, 0.04, 100.0, today, later), {});
    instrument("BondForward",
               ext::make_shared<BondForward>(today, today + 300, Position::Long, 95.0, 2, dc, cal, Following, bond,
                                             handle(curve), handle(foreign)),
               {{"curve", curve}, {"income", foreign}, {"bond", bond}});
    instrument("ForwardRateAgreement",
               ext::make_shared<ForwardRateAgreement>(euribor, cal.advance(today, 6 * Months), Position::Long, 0.03,
                                                      100.0, handle(curve)),
               {{"curve", curve}, {"index", euribor}});
    instrument("FxForward",
               ext::make_shared<FxForward>(100.0, EURCurrency(), 110.0, USDCurrency(), later, true), {});

    const std::vector<std::string> names = {"a", "b", "c"};
    const auto pool = ext::make_shared<Pool>();
    const NorthAmericaCorpDefaultKey key(EURCurrency(), SeniorSec, Period(), 1.0);
    for (const std::string& name : names)
        pool->add(name, Issuer({{key, defaults}}), key);
    const auto basket = ext::make_shared<Basket>(today, names, std::vector<Real>(3, 100.0), pool);
    const Schedule premiums = MakeSchedule().from(today + 1).to(today + 366).withTenor(3 * Months).withCalendar(cal);
    instrument("NthToDefault",
               ext::make_shared<NthToDefault>(basket, 2, Protection::Buyer, premiums, 0.0, 0.01, dc, 100.0, true),
               {{"basket", basket}});

    // whether an instrument keeps its results, although its engine gives the swap below it another engine
    const ext::shared_ptr<VanillaSwap> swap = MakeVanillaSwap(5 * Years, euribor, 0.03, 1 * Years);
    const auto swaption = ext::make_shared<Swaption>(swap, ext::make_shared<EuropeanExercise>(swap->startDate()));
    swaption->setPricingEngine(ext::make_shared<BlackSwaptionEngine>(handle(curve), of(vol)));
    swaption->NPV();
    json kept = json::array({swaption->isCalculated()});
    vol->setValue(0.21);
    kept.push_back(swaption->isCalculated());
    swaption->NPV();
    kept.push_back(swaption->isCalculated());
    curve->notifyObservers();
    kept.push_back(swaption->isCalculated());
    out.addCase("swaption keeps its results", json::object(), kept);

    out.write();
    return 0;
}
