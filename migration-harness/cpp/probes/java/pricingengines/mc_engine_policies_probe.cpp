// migration-harness/cpp/probes/java/pricingengines/mc_engine_policies_probe.cpp
// Monte Carlo engines with either kind of random numbers: values, error estimates, what they refuse, and the additional
// results of early-exercise engines and of the geometric Asian engines for the Heston model.

#include <ql/version.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/experimental/asian/analytic_cont_geom_av_price_heston.hpp>
#include <ql/experimental/asian/analytic_discr_geom_av_price_heston.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/asianoption.hpp>
#include <ql/instruments/basketoption.hpp>
#include <ql/instruments/capfloor.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/pricingengines/basket/mcamericanbasketengine.hpp>
#include <ql/pricingengines/basket/mceuropeanbasketengine.hpp>
#include <ql/pricingengines/capfloor/mchullwhiteengine.hpp>
#include <ql/pricingengines/vanilla/mcamericanengine.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/processes/stochasticprocessarray.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json attempt(const std::function<json()>& f) {
        try {
            return f();
        } catch (std::exception& e) {
            return json{{"error", e.what()}};
        }
    }
}

int main() {
    ReferenceWriter out("java/pricingengines/mc/engine/policies", QL_VERSION, "mc_engine_policies_probe");

    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;
    const auto flat = [&](Rate r) { return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, dc)); };
    const auto process = [&](Real spot, Rate q, Rate r, Volatility v) {
        return ext::make_shared<GeneralizedBlackScholesProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(spot)), flat(q), flat(r),
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, TARGET(), v, dc)));
    };

    const auto run = [&](const std::string& name, const std::function<ext::shared_ptr<PricingEngine>()>& engine,
                         Instrument& instrument) {
        out.addCase(name, json::object(), json{
            {"value", attempt([&]() -> json { instrument.setPricingEngine(engine()); return instrument.NPV(); })},
            {"error estimate", attempt([&]() -> json { return instrument.errorEstimate(); })},
            {"exercise probability", attempt([&]() -> json {
                return instrument.result<Real>("exerciseProbability"); })}});
    };

    const Date expiry = today + 365;
    const auto european = ext::make_shared<EuropeanExercise>(expiry);
    const auto american = ext::make_shared<AmericanExercise>(today, expiry);

    // baskets
    {
        Matrix correlation(2, 2, 1.0);
        correlation[0][1] = correlation[1][0] = 0.4;
        const std::vector<ext::shared_ptr<StochasticProcess1D>> assets = {process(100.0, 0.02, 0.05, 0.25),
                                                                         process(95.0, 0.01, 0.05, 0.30)};
        const auto processes = ext::make_shared<StochasticProcessArray>(assets, correlation);
        const auto payoff =
            ext::make_shared<MaxBasketPayoff>(ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0));
        BasketOption euro(payoff, european), amer(payoff, american);
        run("european basket/pseudo", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCEuropeanBasketEngine<PseudoRandom>(processes).withSteps(2).withSamples(255).withSeed(42)); }, euro);
        run("european basket/low discrepancy", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCEuropeanBasketEngine<LowDiscrepancy>(processes).withSteps(2).withSamples(255).withSeed(42)); }, euro);
        run("european basket/one sample", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCEuropeanBasketEngine<PseudoRandom>(processes).withSteps(2).withSamples(1).withSeed(42)); }, euro);
        run("european basket/tolerance", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCEuropeanBasketEngine<LowDiscrepancy>(processes).withSteps(2).withAbsoluteTolerance(0.1)); }, euro);
        run("american basket/pseudo", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCAmericanBasketEngine<PseudoRandom>(processes).withSteps(5).withSamples(255).withSeed(42)
                .withCalibrationSamples(512)); }, amer);
        run("american basket/low discrepancy", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCAmericanBasketEngine<LowDiscrepancy>(processes).withSteps(5).withSamples(255).withSeed(42)
                .withCalibrationSamples(512)); }, amer);
        run("american basket/one sample", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCAmericanBasketEngine<PseudoRandom>(processes).withSteps(5).withSamples(1).withSeed(42)
                .withCalibrationSamples(512)); }, amer);
        run("american basket/tolerance", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCAmericanBasketEngine<LowDiscrepancy>(processes).withSteps(5).withAbsoluteTolerance(0.1)); }, amer);
    }

    // caps
    {
        const auto curve = flat(0.03);
        const auto model = ext::make_shared<HullWhite>(curve, 0.05, 0.01);
        const auto euribor = ext::make_shared<Euribor6M>(curve);
        const Schedule schedule(Date(18, September, 2015), Date(18, September, 2018), 6 * Months, TARGET(),
                                ModifiedFollowing, ModifiedFollowing, DateGeneration::Forward, false);
        euribor->addFixing(today, 0.03);
        Cap cap(IborLeg(schedule, euribor).withNotionals(100.0), {0.03});
        run("cap/pseudo", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCHullWhiteCapFloorEngine<PseudoRandom>(model).withSamples(255).withSeed(42)); }, cap);
        run("cap/low discrepancy", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCHullWhiteCapFloorEngine<LowDiscrepancy>(model).withSamples(255).withSeed(42).withBrownianBridge());
        }, cap);
        run("cap/tolerance", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCHullWhiteCapFloorEngine<LowDiscrepancy>(model).withAbsoluteTolerance(0.1)); }, cap);
    }

    // one asset, with a control variate for a payoff that is not plain
    {
        const auto bs = process(100.0, 0.02, 0.05, 0.25);
        VanillaOption plain(ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0), american);
        VanillaOption digital(ext::make_shared<CashOrNothingPayoff>(Option::Put, 105.0, 10.0), american);
        run("american/pseudo", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCAmericanEngine<PseudoRandom>(bs).withSteps(5).withSamples(255).withSeed(42)
                .withCalibrationSamples(512)); }, plain);
        run("american/low discrepancy", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCAmericanEngine<LowDiscrepancy>(bs).withSteps(5).withSamples(255).withSeed(42)
                .withCalibrationSamples(512)); }, plain);
        run("american/digital with control variate", [&] { return ext::shared_ptr<PricingEngine>(
            MakeMCAmericanEngine<PseudoRandom>(bs).withSteps(5).withSamples(255).withSeed(42)
                .withCalibrationSamples(512).withControlVariate()); }, digital);
    }

    // geometric averages for the Heston model
    {
        const auto heston = ext::make_shared<HestonProcess>(
            flat(0.05), flat(0.02), Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), 0.09, 1.15, 0.0348, 0.39,
            -0.64);
        const auto payoff = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
        const std::vector<Date> fixings = {today + 60, today + 200, expiry};
        DiscreteAveragingAsianOption discrete(Average::Geometric, 98.0 * 101.0, 2, fixings, payoff, european);
        discrete.setPricingEngine(
            ext::make_shared<AnalyticDiscreteGeometricAveragePriceAsianHestonEngine>(heston, 90.0));
        json d = json::object();
        for (const char* k : {"dcf", "s0", "strike", "expiryTime", "term1", "term2", "xiRightLimit", "adjustedStrike",
                              "prefactor"})
            d[k] = discrete.result<Real>(k);
        for (const char* k : {"fixingTimes", "tauK"})
            d[k] = discrete.result<std::vector<Time>>(k);
        d["kStar"] = discrete.result<Size>("kStar");
        d["names"] = json::array();
        for (const auto& r : discrete.additionalResults())
            d["names"].push_back(r.first);
        out.addCase("heston/discrete", json::object(), d);

        ContinuousAveragingAsianOption continuous(Average::Geometric, payoff, european);
        continuous.setPricingEngine(
            ext::make_shared<AnalyticContinuousGeometricAveragePriceAsianHestonEngine>(heston, 40, 90.0));
        json c = json::object();
        for (const char* k : {"dcf", "qf", "s0", "strike", "expiryTime", "term1", "term2", "xiRightLimit", "a1", "a2",
                              "a3", "a4", "a5"})
            c[k] = continuous.result<Real>(k);
        c["summationCutoff"] = continuous.result<Size>("summationCutoff");
        c["exercise"] = continuous.result<Date>("exercise").serialNumber();
        c["names"] = json::array();
        for (const auto& r : continuous.additionalResults())
            c["names"].push_back(r.first);
        out.addCase("heston/continuous", json::object(), c);
    }
    out.write();
    return 0;
}
