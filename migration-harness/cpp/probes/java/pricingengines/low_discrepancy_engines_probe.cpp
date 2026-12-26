// migration-harness/cpp/probes/java/pricingengines/low_discrepancy_engines_probe.cpp
// The Monte Carlo engines with Sobol numbers. The two engines for payoffs of a whole path also with pseudo-random numbers.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/barrieroption/mcdoublebarrierengine.hpp>
#include <ql/experimental/mcbasket/mcamericanpathengine.hpp>
#include <ql/experimental/mcbasket/mcpathbasketengine.hpp>
#include <ql/instruments/barrieroption.hpp>
#include <ql/instruments/basketoption.hpp>
#include <ql/instruments/cliquetoption.hpp>
#include <ql/instruments/doublebarrieroption.hpp>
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
#include <ql/termstructures/volatility/equityfx/fixedlocalvolsurface.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json result(Instrument& option) {
        json r = {{"NPV", option.NPV()}};
        try {
            r["error"] = option.errorEstimate();
        } catch (const std::exception& e) {
            r["error"] = e.what();
        }
        return r;
    }

    template <class Builder>
    json refusal(const Builder& builder) {
        try {
            Builder(builder).withAbsoluteTolerance(0.01);
            return "no exception";
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    //! Pays 1 when the first asset is above 100, and the average at the end; can be exercised into the best asset.
    class PathPayments : public PathPayoff {
      public:
        std::string name() const override { return "payments"; }
        std::string description() const override { return "payments"; }
        void value(const Matrix& path,
                   const std::vector<Handle<YieldTermStructure> >&,
                   Array& payments,
                   Array& exercises,
                   std::vector<Array>& states) const override {
            Real sum = 0.0;
            for (Size i = 0; i < path.columns(); ++i) {
                sum += path[0][i] + path[1][i];
                payments[i] = path[0][i] > 100.0 ? 1.0 : 0.0;
                if (!exercises.empty())
                    exercises[i] = std::max(std::max(path[0][i], path[1][i]) - 105.0, 0.0);
                if (!states.empty())
                    states[i] = Array{path[0][i] / 100.0, path[1][i] / 100.0};
            }
            payments[path.columns() - 1] += std::max(sum / (2.0 * Real(path.columns())) - 100.0, 0.0);
        }
        Size basisSystemDimension() const override { return 2; }
    };

    class PathOption : public PathMultiAssetOption {
      public:
        explicit PathOption(std::vector<Date> dates) : dates_(std::move(dates)) {}
        ext::shared_ptr<PathPayoff> pathPayoff() const override { return ext::make_shared<PathPayments>(); }
        std::vector<Date> fixingDates() const override { return dates_; }

      private:
        std::vector<Date> dates_;
    };
}

int main() {
    ReferenceWriter out("java/pricingengines/low/discrepancy/engines", QL_VERSION, "low_discrepancy_engines_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual360();
    const auto process = [&](Real spot, Rate q, Rate r, Volatility vol) {
        return ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(spot)),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, q, dc)),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, dc)),
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), vol, dc)));
    };
    const auto european = ext::make_shared<EuropeanExercise>(today + 360);
    const auto bs = process(100.0, 0.02, 0.05, 0.2);
    for (const bool biased : {false, true})
        for (const bool antithetic : {false, true})
            for (const auto& type : {std::make_pair(Barrier::DownOut, 90.0), std::make_pair(Barrier::UpIn, 115.0)}) {
                BarrierOption option(type.first, type.second, 1.0,
                                     ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0), european);
                option.setPricingEngine(MakeMCBarrierEngine<LowDiscrepancy>(bs)
                                            .withSteps(6)
                                            .withBrownianBridge()
                                            .withAntitheticVariate(antithetic)
                                            .withBias(biased)
                                            .withSamples(1023)
                                            .withSeed(5));
                out.addCase(std::string("barrier ") + (type.first == Barrier::UpIn ? "up-in" : "down-out") +
                                (biased ? " biased" : "") + (antithetic ? " antithetic" : ""),
                            json::object(), result(option));
            }
    for (const bool bridge : {false, true}) {
        VanillaOption option(ext::make_shared<CashOrNothingPayoff>(Option::Put, 100.0, 15.0),
                             ext::make_shared<AmericanExercise>(today, today + 180));
        option.setPricingEngine(MakeMCDigitalEngine<LowDiscrepancy>(process(105.0, 0.2, 0.1, 0.2))
                                    .withStepsPerYear(24)
                                    .withBrownianBridge(bridge)
                                    .withSamples(1023)
                                    .withSeed(1));
        out.addCase(std::string("digital") + (bridge ? " with bridge" : ""), json::object(), result(option));
    }
    out.addCase("barrier tolerance", json::object(), refusal(MakeMCBarrierEngine<LowDiscrepancy>(bs)));
    out.addCase("digital tolerance", json::object(), refusal(MakeMCDigitalEngine<LowDiscrepancy>(bs)));

    const auto addEngine = [&](const std::string& name, Instrument& instrument,
                               const ext::shared_ptr<PricingEngine>& engine) {
        instrument.setPricingEngine(engine);
        out.addCase(name, json::object(), result(instrument));
    };
    const auto addEarly = [&](const std::string& name, Instrument& instrument,
                              const ext::shared_ptr<PricingEngine>& engine) {
        instrument.setPricingEngine(engine);
        json r = result(instrument);
        r["exerciseProbability"] = instrument.result<Real>("exerciseProbability");
        out.addCase(name, json::object(), r);
    };
    const auto american = ext::make_shared<AmericanExercise>(today, today + 360);
    const auto bermudan =
        ext::make_shared<BermudanExercise>(std::vector<Date>{today + 100, today + 230, today + 360});
    const auto put = ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0);
    const auto call = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.05, dc));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.02, dc));
    const auto other = process(95.0, 0.02, 0.05, 0.3);
    Matrix rho(2, 2, 1.0);
    rho[0][1] = rho[1][0] = 0.4;
    const auto both = ext::make_shared<StochasticProcessArray>(
        std::vector<ext::shared_ptr<StochasticProcess1D> >{bs, other}, rho);
    const auto garch = ext::make_shared<GJRGARCHProcess>(
        r, q, Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), 0.0001, 2.0e-6, 0.024, 0.93, 0.059, 0.1, 365.0);
    const auto heston = ext::make_shared<HestonProcess>(
        r, q, Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), 0.06, 1.5, 0.05, 0.4, -0.6);
    const auto hullWhite = ext::make_shared<HullWhiteForwardProcess>(r, 0.05, 0.01);
    hullWhite->setForwardMeasureTime(dc.yearFraction(today, today + 360));
    const auto hybrid = ext::make_shared<HybridHestonHullWhiteProcess>(heston, hullWhite, 0.2);

    // The realized variance depends on the path when the volatility has a smile. The local volatility is given: the one
    // of a Black surface has second differences that move the NPV by 1e-6 for the last digit of the spot.
    const auto vols = ext::make_shared<Matrix>(Matrix{{0.24, 0.23, 0.22}, {0.21, 0.2, 0.2}, {0.2, 0.19, 0.2}});
    const auto smile = ext::make_shared<GeneralizedBlackScholesProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), q, r, bs->blackVolatility(),
        Handle<LocalVolTermStructure>(ext::make_shared<FixedLocalVolSurface>(
            today, std::vector<Time>{0.25, 1.0, 2.0}, std::vector<Real>{60.0, 100.0, 160.0}, vols, dc)));

    VanillaOption vanilla(put, european), early(put, american), some(put, bermudan);
    BasketOption basket(ext::make_shared<MaxBasketPayoff>(call), european),
        earlyBasket(ext::make_shared<MaxBasketPayoff>(call), american),
        someBasket(ext::make_shared<MaxBasketPayoff>(call), bermudan);
    CliquetOption cliquet(ext::make_shared<PercentageStrikePayoff>(Option::Call, 1.05), european,
                          {today + 90, today + 180});
    VarianceSwap swap(Position::Long, 0.05, 1000.0, today, today + 360);
    ContinuousFixedLookbackOption fixed(98.0, call, european);
    ContinuousFloatingLookbackOption floating(98.0, ext::make_shared<FloatingTypePayoff>(Option::Call), european);
    ContinuousPartialFixedLookbackOption partialFixed(today + 150, call, european);
    ContinuousPartialFloatingLookbackOption partialFloating(98.0, 1.0, today + 150,
                                                            ext::make_shared<FloatingTypePayoff>(Option::Call),
                                                            european);
    PathOption path({today + 90, today + 180, today + 270, today + 360});
    for (const bool a : {false, true}) {
        const std::string suffix = a ? " antithetic" : "";
        addEngine("european" + suffix, vanilla, MakeMCEuropeanEngine<LowDiscrepancy>(bs).withSteps(4)
                                                    .withBrownianBridge().withAntitheticVariate(a).withSamples(1023)
                                                    .withSeed(42));
        for (const bool control : {false, true})
            addEarly(std::string("american") + (control ? " control" : "") + suffix, early,
                     MakeMCAmericanEngine<LowDiscrepancy>(bs).withSteps(8).withAntitheticVariate(a)
                         .withControlVariate(control).withSamples(1023).withCalibrationSamples(511).withSeed(42));
        addEarly("american pseudo-random calibration" + suffix, early,
                 MakeMCAmericanEngine<LowDiscrepancy, Statistics, PseudoRandom>(bs).withSteps(8)
                     .withAntitheticVariate(a).withSamples(1023).withCalibrationSamples(511).withSeed(42)
                     .withSeedCalibration(7));
        addEarly("american pseudo-random pricing" + suffix, early,
                 MakeMCAmericanEngine<PseudoRandom, Statistics, LowDiscrepancy>(bs).withSteps(8)
                     .withAntitheticVariate(a).withSamples(1023).withCalibrationSamples(511).withSeed(42));
        addEarly("bermudan" + suffix, some, MakeMCAmericanEngine<LowDiscrepancy>(bs).withStepsPerYear(7)
                                                .withAntitheticVariate(a).withAntitheticVariateCalibration(!a)
                                                .withSamples(1023).withSeed(42));
        addEngine("basket" + suffix, basket, MakeMCEuropeanBasketEngine<LowDiscrepancy>(both).withSteps(3)
                                                 .withAntitheticVariate(a).withSamples(1023).withSeed(42));
        addEarly("american basket" + suffix, earlyBasket,
                 MakeMCAmericanBasketEngine<LowDiscrepancy>(both).withSteps(5).withAntitheticVariate(a)
                     .withSamples(1023).withCalibrationSamples(511).withSeed(42));
        addEarly("bermudan basket" + suffix, someBasket,
                 MakeMCAmericanBasketEngine<LowDiscrepancy>(both).withStepsPerYear(7).withAntitheticVariate(a)
                     .withSamples(1023).withCalibrationSamples(511).withSeed(42));
        addEngine("gjr-garch" + suffix, vanilla, MakeMCEuropeanGJRGARCHEngine<LowDiscrepancy>(garch)
                                                     .withStepsPerYear(20).withAntitheticVariate(a).withSamples(1023)
                                                     .withSeed(42));
        for (const bool control : {false, true})
            addEngine(std::string("heston hull-white") + (control ? " control" : "") + suffix, vanilla,
                      MakeMCHestonHullWhiteEngine<LowDiscrepancy>(hybrid).withSteps(6).withAntitheticVariate(a)
                          .withControlVariate(control).withSamples(1023).withSeed(42));
        addEngine("variance swap" + suffix, swap, MakeMCVarianceSwapEngine<LowDiscrepancy>(smile).withSteps(20)
                                                      .withAntitheticVariate(a).withSamples(1023).withSeed(42));
        addEngine("performance" + suffix, cliquet, MakeMCPerformanceEngine<LowDiscrepancy>(bs)
                                                       .withAntitheticVariate(a).withSamples(1023).withSeed(42));
        addEngine("lookback fixed" + suffix, fixed,
                  MakeMCLookbackEngine<ContinuousFixedLookbackOption, LowDiscrepancy>(bs).withSteps(10)
                      .withBrownianBridge().withAntitheticVariate(a).withSamples(1023).withSeed(42));
        addEngine("lookback floating" + suffix, floating,
                  MakeMCLookbackEngine<ContinuousFloatingLookbackOption, LowDiscrepancy>(bs).withSteps(10)
                      .withAntitheticVariate(a).withSamples(1023).withSeed(42));
        addEngine("lookback partial fixed" + suffix, partialFixed,
                  MakeMCLookbackEngine<ContinuousPartialFixedLookbackOption, LowDiscrepancy>(bs).withSteps(10)
                      .withAntitheticVariate(a).withSamples(1023).withSeed(42));
        addEngine("lookback partial floating" + suffix, partialFloating,
                  MakeMCLookbackEngine<ContinuousPartialFloatingLookbackOption, LowDiscrepancy>(bs).withSteps(10)
                      .withAntitheticVariate(a).withSamples(1023).withSeed(42));
        for (const auto type : {DoubleBarrier::KnockOut, DoubleBarrier::KnockIn}) {
            DoubleBarrierOption doubleBarrier(type, 80.0, 125.0, 1.0, call, european);
            addEngine(std::string("double barrier ") + (type == DoubleBarrier::KnockIn ? "in" : "out") + suffix,
                      doubleBarrier,
                      MakeMCDoubleBarrierEngine<LowDiscrepancy>(bs).withSteps(12).withBrownianBridge()
                          .withAntitheticVariate(a).withSamples(1023).withSeed(42));
        }
        addEngine("path basket" + suffix, path, MakeMCPathBasketEngine<LowDiscrepancy>(both).withSteps(4)
                                                    .withAntitheticVariate(a).withSamples(1023).withSeed(42));
        addEngine("path basket pseudo-random" + suffix, path,
                  MakeMCPathBasketEngine<PseudoRandom>(both).withStepsPerYear(6).withAntitheticVariate(a)
                      .withSamples(500).withSeed(42));
        addEngine("american path" + suffix, path,
                  MakeMCAmericanPathEngine<LowDiscrepancy>(both).withSteps(4).withAntitheticVariate(a)
                      .withSamples(1023).withCalibrationSamples(511).withSeed(42));
        addEngine("american path pseudo-random" + suffix, path,
                  MakeMCAmericanPathEngine<PseudoRandom>(both).withStepsPerYear(6).withAntitheticVariate(a)
                      .withSamples(500).withCalibrationSamples(300).withSeed(42));
    }
    out.addCase("refusals", json::object(),
                {{"european", refusal(MakeMCEuropeanEngine<LowDiscrepancy>(bs))},
                 {"american", refusal(MakeMCAmericanEngine<LowDiscrepancy>(bs))},
                 {"american pseudo-random calibration",
                  refusal(MakeMCAmericanEngine<LowDiscrepancy, Statistics, PseudoRandom>(bs))},
                 {"american pseudo-random pricing",
                  refusal(MakeMCAmericanEngine<PseudoRandom, Statistics, LowDiscrepancy>(bs))},
                 {"basket", refusal(MakeMCEuropeanBasketEngine<LowDiscrepancy>(both))},
                 {"american basket", refusal(MakeMCAmericanBasketEngine<LowDiscrepancy>(both))},
                 {"gjr-garch", refusal(MakeMCEuropeanGJRGARCHEngine<LowDiscrepancy>(garch))},
                 {"heston hull-white", refusal(MakeMCHestonHullWhiteEngine<LowDiscrepancy>(hybrid))},
                 {"variance swap", refusal(MakeMCVarianceSwapEngine<LowDiscrepancy>(bs))},
                 {"performance", refusal(MakeMCPerformanceEngine<LowDiscrepancy>(bs))},
                 {"lookback", refusal(MakeMCLookbackEngine<ContinuousFixedLookbackOption, LowDiscrepancy>(bs))},
                 {"double barrier", refusal(MakeMCDoubleBarrierEngine<LowDiscrepancy>(bs))},
                 {"path basket", refusal(MakeMCPathBasketEngine<LowDiscrepancy>(both))},
                 {"american path", refusal(MakeMCAmericanPathEngine<LowDiscrepancy>(both))}});
    out.write();
    return 0;
}
