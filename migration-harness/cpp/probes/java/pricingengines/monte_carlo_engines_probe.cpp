// migration-harness/cpp/probes/java/pricingengines/monte_carlo_engines_probe.cpp
// Values and error estimates of the Monte Carlo engines with a fixed seed and few samples.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/barrieroption.hpp>
#include <ql/instruments/basketoption.hpp>
#include <ql/instruments/cliquetoption.hpp>
#include <ql/instruments/lookbackoption.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/instruments/varianceswap.hpp>
#include <ql/pricingengines/barrier/mcbarrierengine.hpp>
#include <ql/pricingengines/basket/mcamericanbasketengine.hpp>
#include <ql/pricingengines/basket/mceuropeanbasketengine.hpp>
#include <ql/pricingengines/cliquet/mcperformanceengine.hpp>
#include <ql/pricingengines/forward/mcvarianceswapengine.hpp>
#include <ql/pricingengines/lookback/mclookbackengine.hpp>
#include <ql/pricingengines/vanilla/mcamericanengine.hpp>
#include <ql/pricingengines/vanilla/mcdigitalengine.hpp>
#include <ql/pricingengines/vanilla/mceuropeanengine.hpp>
#include <ql/pricingengines/vanilla/mceuropeangjrgarchengine.hpp>
#include <ql/pricingengines/vanilla/mchestonhullwhiteengine.hpp>
#include <ql/processes/hullwhiteprocess.hpp>
#include <ql/processes/hybridhestonhullwhiteprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/pricingengines/monte/carlo/engines", QL_VERSION, "monte_carlo_engines_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.05, dc));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.02, dc));
    const auto process = [&](Real spot, Volatility vol) {
        return ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(spot)), q, r,
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), vol, dc)));
    };
    const auto bs = process(100.0, 0.25), other = process(95.0, 0.3);
    const auto european = ext::make_shared<EuropeanExercise>(today + 365);
    const auto american = ext::make_shared<AmericanExercise>(today, today + 365);
    const auto put = ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0);
    const auto call = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
    const auto add = [&](const std::string& name, Instrument& instrument, const ext::shared_ptr<PricingEngine>& engine) {
        instrument.setPricingEngine(engine);
        out.addCase(name, json::object(), json::array({instrument.NPV(), instrument.errorEstimate()}));
    };

    const auto addEarly = [&](const std::string& name, Instrument& instrument,
                              const ext::shared_ptr<PricingEngine>& engine) {
        instrument.setPricingEngine(engine);
        out.addCase(name, json::object(), json::array({instrument.NPV(), instrument.errorEstimate(),
                                                       instrument.result<Real>("exerciseProbability")}));
    };

    const auto bermudan =
        ext::make_shared<BermudanExercise>(std::vector<Date>{today + 100, today + 230, today + 365});
    VanillaOption vanilla(put, european), early(put, american), some(put, bermudan);
    for (const bool a : {false, true}) {
        const std::string suffix = a ? " antithetic" : "";
        add("european" + suffix, vanilla, MakeMCEuropeanEngine<PseudoRandom>(bs).withSteps(4).withAntitheticVariate(a)
                                              .withSamples(500).withSeed(42));
        add("european bridge" + suffix, vanilla, MakeMCEuropeanEngine<PseudoRandom>(bs).withStepsPerYear(5)
                                                     .withBrownianBridge().withAntitheticVariate(a).withSamples(500)
                                                     .withSeed(42));
        VanillaOption digital(ext::make_shared<CashOrNothingPayoff>(Option::Put, 95.0, 15.0), american);
        add("digital" + suffix, digital, MakeMCDigitalEngine<PseudoRandom>(bs).withSteps(6).withAntitheticVariate(a)
                                             .withSamples(500).withSeed(42));
        BarrierOption barrier(Barrier::DownOut, 85.0, 1.0, call, european);
        add("barrier" + suffix, barrier, MakeMCBarrierEngine<PseudoRandom>(bs).withSteps(6).withAntitheticVariate(a)
                                             .withSamples(500).withSeed(42));
        add("barrier biased" + suffix, barrier, MakeMCBarrierEngine<PseudoRandom>(bs).withSteps(6).withBias()
                                                    .withAntitheticVariate(a).withSamples(500).withSeed(42));
        for (const bool control : {false, true})
            addEarly(std::string("american") + (control ? " control" : "") + suffix, early,
                MakeMCAmericanEngine<PseudoRandom>(bs).withSteps(8).withAntitheticVariate(a)
                    .withControlVariate(control).withSamples(500).withCalibrationSamples(300).withSeed(42));
        addEarly("american digital control" + suffix, digital,
                 MakeMCAmericanEngine<PseudoRandom>(bs).withSteps(8).withAntitheticVariate(a).withControlVariate()
                     .withSamples(500).withCalibrationSamples(300).withSeed(42));
        addEarly("bermudan" + suffix, some, MakeMCAmericanEngine<PseudoRandom>(bs).withStepsPerYear(7)
                                                .withAntitheticVariate(a).withAntitheticVariateCalibration(!a)
                                                .withSeedCalibration(7).withPolynomialOrder(3)
                                                .withBasisSystem(LsmBasisSystem::Laguerre).withSamples(500).withSeed(42));
        CliquetOption cliquet(ext::make_shared<PercentageStrikePayoff>(Option::Call, 1.05), european,
                              {today + 90, today + 180});
        add("performance" + suffix, cliquet, MakeMCPerformanceEngine<PseudoRandom>(bs).withAntitheticVariate(a)
                                                 .withSamples(500).withSeed(42));
        VarianceSwap swap(Position::Long, 0.04, 1000.0, today, today + 365);
        add("variance swap" + suffix, swap, MakeMCVarianceSwapEngine<PseudoRandom>(bs).withSteps(20)
                                                .withAntitheticVariate(a).withSamples(500).withSeed(42));

        ContinuousFixedLookbackOption fixed(98.0, call, european);
        add("lookback fixed" + suffix, fixed,
            MakeMCLookbackEngine<ContinuousFixedLookbackOption, PseudoRandom>(bs).withSteps(10)
                .withAntitheticVariate(a).withSamples(500).withSeed(42));
        ContinuousFloatingLookbackOption floating(98.0, ext::make_shared<FloatingTypePayoff>(Option::Call), european);
        add("lookback floating" + suffix, floating,
            MakeMCLookbackEngine<ContinuousFloatingLookbackOption, PseudoRandom>(bs).withSteps(10)
                .withAntitheticVariate(a).withSamples(500).withSeed(42));
        ContinuousPartialFixedLookbackOption partialFixed(today + 150, call, european);
        add("lookback partial fixed" + suffix, partialFixed,
            MakeMCLookbackEngine<ContinuousPartialFixedLookbackOption, PseudoRandom>(bs).withSteps(10)
                .withAntitheticVariate(a).withSamples(500).withSeed(42));
        ContinuousPartialFloatingLookbackOption partialFloating(98.0, 1.0, today + 150,
                                                                ext::make_shared<FloatingTypePayoff>(Option::Call),
                                                                european);
        add("lookback partial floating" + suffix, partialFloating,
            MakeMCLookbackEngine<ContinuousPartialFloatingLookbackOption, PseudoRandom>(bs).withSteps(10)
                .withAntitheticVariate(a).withSamples(500).withSeed(42));

        Matrix rho(2, 2, 1.0);
        rho[0][1] = rho[1][0] = 0.4;
        const auto both = ext::make_shared<StochasticProcessArray>(
            std::vector<ext::shared_ptr<StochasticProcess1D>>{bs, other}, rho);
        BasketOption basket(ext::make_shared<MaxBasketPayoff>(call), european),
            earlyBasket(ext::make_shared<MaxBasketPayoff>(call), american),
            someBasket(ext::make_shared<MaxBasketPayoff>(call), bermudan);
        add("basket" + suffix, basket, MakeMCEuropeanBasketEngine<PseudoRandom>(both).withSteps(3)
                                           .withAntitheticVariate(a).withSamples(500).withSeed(42));
        basket.setPricingEngine(MakeMCEuropeanBasketEngine<PseudoRandom>(both).withSteps(3).withBrownianBridge()
                                    .withAntitheticVariate(a).withSamples(500).withSeed(42));
        try {
            basket.NPV();
            out.addCase("basket bridge" + suffix, json::object(), "no exception");
        } catch (const std::exception& e) {
            out.addCase("basket bridge" + suffix, json::object(), e.what());
        }
        addEarly("american basket" + suffix, earlyBasket,
                 MakeMCAmericanBasketEngine<PseudoRandom>(both).withSteps(5).withAntitheticVariate(a).withSamples(500)
                     .withCalibrationSamples(300).withSeed(42));
        addEarly("bermudan basket" + suffix, someBasket,
                 MakeMCAmericanBasketEngine<PseudoRandom>(both).withStepsPerYear(7).withAntitheticVariate(a)
                     .withSamples(500).withCalibrationSamples(300).withSeed(42));

        const auto garch = ext::make_shared<GJRGARCHProcess>(
            r, q, Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), 0.0001, 2.0e-6, 0.024, 0.93, 0.059, 0.1, 365.0);
        add("gjr-garch" + suffix, vanilla, MakeMCEuropeanGJRGARCHEngine<PseudoRandom>(garch).withStepsPerYear(20)
                                               .withAntitheticVariate(a).withSamples(500).withSeed(42));
        const auto heston = ext::make_shared<HestonProcess>(
            r, q, Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), 0.06, 1.5, 0.05, 0.4, -0.6);
        const auto hullWhite = ext::make_shared<HullWhiteForwardProcess>(r, 0.05, 0.01);
        hullWhite->setForwardMeasureTime(dc.yearFraction(today, today + 365));
        const auto hybrid = ext::make_shared<HybridHestonHullWhiteProcess>(heston, hullWhite, 0.2);
        for (const bool control : {false, true})
            add(std::string("heston hull-white") + (control ? " control" : "") + suffix, vanilla,
                MakeMCHestonHullWhiteEngine<PseudoRandom>(hybrid).withSteps(6).withAntitheticVariate(a)
                    .withControlVariate(control).withSamples(500).withSeed(42));
    }
    out.write();
    return 0;
}
