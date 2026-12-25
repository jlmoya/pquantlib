// migration-harness/cpp/probes/instruments/option_messages_probe.cpp
// The errors of options and of their payoffs, and the plain values next to them.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/asianoption.hpp>
#include <ql/instruments/barrieroption.hpp>
#include <ql/instruments/basketoption.hpp>
#include <ql/instruments/cliquetoption.hpp>
#include <ql/instruments/complexchooseroption.hpp>
#include <ql/instruments/compoundoption.hpp>
#include <ql/instruments/doublebarrieroption.hpp>
#include <ql/instruments/europeanoption.hpp>
#include <ql/instruments/forwardvanillaoption.hpp>
#include <ql/instruments/holderextensibleoption.hpp>
#include <ql/instruments/lookbackoption.hpp>
#include <ql/instruments/margrabeoption.hpp>
#include <ql/instruments/simplechooseroption.hpp>
#include <ql/instruments/softbarrieroption.hpp>
#include <ql/instruments/twoassetbarrieroption.hpp>
#include <ql/instruments/twoassetcorrelationoption.hpp>
#include <ql/instruments/varianceswap.hpp>
#include <ql/instruments/writerextensibleoption.hpp>
#include <ql/settings.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct BareArguments : PricingEngine::arguments {
        void validate() const override {}
    };
    struct BareResults : PricingEngine::results {
        void reset() override {}
    };
    struct GreekResults : Instrument::results, Greeks {
        void reset() override {
            Instrument::results::reset();
            Greeks::reset();
        }
    };

    //! an engine that calculates nothing
    template <class A, class R>
    struct Idle : GenericEngine<A, R> {
        void calculate() const override {}
    };

    //! an instrument that says nothing about its arguments
    struct Plain : Instrument {
        bool isExpired() const override { return false; }
    };

}

int main() {
    ReferenceWriter out("instruments/option_messages", QL_VERSION, "option_messages_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase(name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    const Date expiry = today + 365;
    const auto call = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
    const auto european = ext::make_shared<EuropeanExercise>(expiry);
    const auto fill = [&](Option::arguments& a) {
        a.payoff = call;
        a.exercise = european;
    };

    // arguments of the barrier options
    {
        BarrierOption::arguments a;
        refused("barrier: nothing", [&] { a.validate(); });
        fill(a);
        refused("barrier: no type", [&] { a.validate(); });
        a.barrierType = Barrier::DownIn;
        refused("barrier: no barrier", [&] { a.validate(); });
        a.barrier = -90.0;
        refused("barrier: no rebate", [&] { a.validate(); });
        a.rebate = -3.0;
        refused("barrier: negative barrier and rebate", [&] { a.validate(); });
        a.barrier = 0.0;
        refused("barrier: no height", [&] { a.validate(); });
    }
    {
        TwoAssetBarrierOption::arguments a;
        fill(a);
        refused("two asset barrier: no type", [&] { a.validate(); });
        a.barrierType = Barrier::UpOut;
        refused("two asset barrier: no barrier", [&] { a.validate(); });
        a.barrier = -90.0;
        refused("two asset barrier: negative barrier", [&] { a.validate(); });
    }
    {
        TwoAssetCorrelationOption::arguments a;
        fill(a);
        refused("two asset correlation: no strike", [&] { a.validate(); });
    }

    // arguments of the other options
    {
        DiscreteAveragingAsianOption::arguments a;
        fill(a);
        refused("discrete Asian: no type", [&] { a.validate(); });
    }
    {
        ContinuousAveragingAsianOption::arguments a;
        fill(a);
        refused("continuous Asian: no type", [&] { a.validate(); });
    }
    {
        CliquetOption::arguments a;
        fill(a);
        refused("cliquet: other payoff", [&] { a.validate(); });
        a.payoff = ext::make_shared<PercentageStrikePayoff>(Option::Call, -1.5);
        refused("cliquet: negative moneyness", [&] { a.validate(); });
    }
    const auto extensible = [&](Real premium, const Date& second) {
        HolderExtensibleOption::arguments a;
        fill(a);
        a.premium = premium;
        a.secondExpiryDate = second;
        a.secondStrike = 105.0;
        a.validate();
    };
    refused("holder extensible: negative premium", [&] { extensible(-1.0, expiry + 30); });
    refused("holder extensible: free", [&] { extensible(0.0, expiry + 30); });
    refused("holder extensible: no date", [&] { extensible(1.0, Date()); });
    refused("holder extensible: early date", [&] { extensible(1.0, expiry - 1); });
    refused("holder extensible: same date", [&] { extensible(1.0, expiry); });
    {
        ForwardOptionArguments<OneAssetOption::arguments> a;
        fill(a);
        a.moneyness = 1.1;
        a.resetDate = today - 1;
        refused("forward option: reset in the past", [&] { a.validate(); });
        a.resetDate = today;
        refused("forward option: reset today", [&] { a.validate(); });
    }

    // an engine for something else
    const auto idle = ext::make_shared<Idle<BareArguments, OneAssetOption::results>>();
    const auto one = ext::make_shared<Idle<OneAssetOption::arguments, OneAssetOption::results>>();
    const auto many = ext::make_shared<Idle<MultiAssetOption::arguments, MultiAssetOption::results>>();
    const auto priced = [&](const std::string& name, const ext::shared_ptr<Instrument>& i,
                            const ext::shared_ptr<PricingEngine>& e) {
        i->setPricingEngine(e);
        refused(name, [&] { i->NPV(); });
    };
    const auto floating = ext::make_shared<FloatingTypePayoff>(Option::Call);
    const auto fraction = ext::make_shared<PercentageStrikePayoff>(Option::Call, 1.1);
    const std::vector<Date> fixings = {today + 100, today + 200};
    const auto vanilla = ext::make_shared<EuropeanOption>(call, european);
    priced("engine: plain instrument", ext::make_shared<Plain>(), idle);
    priced("engine: option", vanilla, idle);
    priced("engine: barrier",
           ext::make_shared<BarrierOption>(Barrier::DownIn, 90.0, 0.0, call, european), one);
    priced("engine: double barrier",
           ext::make_shared<DoubleBarrierOption>(DoubleBarrier::KnockIn, 90.0, 110.0, 0.0, call, european), one);
    priced("engine: two asset barrier",
           ext::make_shared<TwoAssetBarrierOption>(Barrier::DownIn, 90.0, call, european), one);
    priced("engine: two asset correlation",
           ext::make_shared<TwoAssetCorrelationOption>(Option::Call, 90.0, 95.0, european), many);
    priced("engine: basket",
           ext::make_shared<BasketOption>(ext::make_shared<MinBasketPayoff>(call), european), idle);
    priced("engine: discrete Asian",
           ext::make_shared<DiscreteAveragingAsianOption>(Average::Geometric, 1.0, 0, fixings, call, european), one);
    priced("engine: continuous Asian",
           ext::make_shared<ContinuousAveragingAsianOption>(Average::Geometric, call, european), one);
    priced("engine: cliquet", ext::make_shared<CliquetOption>(fraction, european, fixings), one);
    priced("engine: floating lookback",
           ext::make_shared<ContinuousFloatingLookbackOption>(100.0, floating, european), one);
    priced("engine: fixed lookback",
           ext::make_shared<ContinuousFixedLookbackOption>(100.0, call, european), one);
    priced("engine: partial floating lookback",
           ext::make_shared<ContinuousPartialFloatingLookbackOption>(100.0, 1.0, today + 100, floating, european),
           ext::make_shared<Idle<ContinuousFloatingLookbackOption::arguments, OneAssetOption::results>>());
    priced("engine: partial fixed lookback",
           ext::make_shared<ContinuousPartialFixedLookbackOption>(today + 100, call, european),
           ext::make_shared<Idle<ContinuousFixedLookbackOption::arguments, OneAssetOption::results>>());
    priced("engine: variance swap",
           ext::make_shared<VarianceSwap>(Position::Long, 0.04, 100.0, today, expiry), one);

    // an engine that does not give what is asked for
    using Arguments = OneAssetOption::arguments;
    priced("results: none", vanilla, ext::make_shared<Idle<Arguments, BareResults>>());
    priced("results: no greeks", vanilla, ext::make_shared<Idle<Arguments, Instrument::results>>());
    priced("results: no more greeks", vanilla, ext::make_shared<Idle<Arguments, GreekResults>>());
    priced("results: no value", vanilla, one);
    refused("results: no cash probability", [&] { vanilla->itmCashProbability(); });
    refused("results: no forward delta", [&] { vanilla->deltaForward(); });
    refused("results: no theta per day", [&] { vanilla->thetaPerDay(); });
    refused("results: no strike sensitivity", [&] { vanilla->strikeSensitivity(); });
    refused("results: no elasticity", [&] { vanilla->elasticity(); });
    refused("results: unknown tag", [&] { vanilla->result<Real>("vega bucket"); });

    // payoffs
    refused("payoff: null", [] { NullPayoff()(100.0); });
    refused("payoff: floating", [&] { (*floating)(100.0); });
    refused("payoff: spread of three", [&] { SpreadBasketPayoff(call).accumulate({1.0, 2.0, 3.0}); });
    refused("payoff: superfund strike", [] { SuperFundPayoff(-1.5, 2.0); });
    refused("payoff: superfund strikes", [] { SuperFundPayoff(1.5, 1.25); });
    refused("payoff: supershare strikes", [] { SuperSharePayoff(1.5, 1.25, 10.0); });
    out.addCase("average of longer prices", json::object(),
                AverageBasketPayoff(call, Array({0.1, 0.2})).accumulate({110.0, 120.0, 130.0}));
    const Array uneven = {0.1, 0.2, 0.3, 0.15, 0.25};
    const Array prices = {101.1, 99.3, 87.7, 143.9, 0.3};
    out.addCase("average of five", json::object(), AverageBasketPayoff(call, uneven).accumulate(prices));
    out.addCase("equal average of five", json::object(), AverageBasketPayoff(call, 5).accumulate(prices));

    // the past fixings of a discrete Asian option
    const auto averaged = [&](Average::Type type, const std::vector<Real>& past) {
        const std::vector<Date> dates = {today + 50, today - 20, today - 40, today, today + 10};
        const DiscreteAveragingAsianOption option(type, dates, call, european, past);
        DiscreteAveragingAsianOption::arguments a;
        option.setupArguments(&a);
        json j = {{"accumulator", a.runningAccumulator}, {"past", a.pastFixings}, {"dates", json::array()}};
        for (const Date& d : a.fixingDates)
            j["dates"].push_back(d.serialNumber());
        return j;
    };
    out.addCase("past fixings: arithmetic", json::object(), averaged(Average::Arithmetic, {101.1, 99.3, 87.7}));
    out.addCase("past fixings: geometric", json::object(), averaged(Average::Geometric, {101.1, 99.3, 87.7}));
    refused("past fixings: too few", [&] { averaged(Average::Geometric, {101.1}); });

    // exercise
    refused("exercise: American", [&] { AmericanExercise(expiry, today); });
    refused("exercise: Bermudan", [&] { BermudanExercise(std::vector<Date>{}); });
    refused("exercise: empty", [&] { Exercise(Exercise::European).lastDate(); });

    out.write();
    return 0;
}
