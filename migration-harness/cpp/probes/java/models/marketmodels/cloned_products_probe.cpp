// migration-harness/cpp/probes/java/models/marketmodels/cloned_products_probe.cpp
// Products of market models that are copied in the middle of a path: the copy goes on where the product is.

#include <ql/version.hpp>
#include <ql/instruments/payoffs.hpp>
#include <ql/models/marketmodels/callability/nothingexercisevalue.hpp>
#include <ql/models/marketmodels/callability/swapratetrigger.hpp>
#include <ql/models/marketmodels/curvestates/lmmcurvestate.hpp>
#include <ql/models/marketmodels/products/multiproductcomposite.hpp>
#include <ql/models/marketmodels/products/multistep/callspecifiedmultiproduct.hpp>
#include <ql/models/marketmodels/products/multistep/cashrebate.hpp>
#include <ql/models/marketmodels/products/multistep/exerciseadapter.hpp>
#include <ql/models/marketmodels/products/multistep/multistepcoinitialswaps.hpp>
#include <ql/models/marketmodels/products/multistep/multistepcoterminalswaps.hpp>
#include <ql/models/marketmodels/products/multistep/multistepcoterminalswaptions.hpp>
#include <ql/models/marketmodels/products/multistep/multistepforwards.hpp>
#include <ql/models/marketmodels/products/multistep/multistepinversefloater.hpp>
#include <ql/models/marketmodels/products/multistep/multistepoptionlets.hpp>
#include <ql/models/marketmodels/products/multistep/multisteppathwisewrapper.hpp>
#include <ql/models/marketmodels/products/multistep/multistepperiodcapletswaptions.hpp>
#include <ql/models/marketmodels/products/multistep/multistepratchet.hpp>
#include <ql/models/marketmodels/products/multistep/multistepswap.hpp>
#include <ql/models/marketmodels/products/multistep/multistepswaption.hpp>
#include <ql/models/marketmodels/products/multistep/multisteptarn.hpp>
#include <ql/models/marketmodels/products/pathwise/pathwiseproductcallspecified.hpp>
#include <ql/models/marketmodels/products/pathwise/pathwiseproductcaplet.hpp>
#include <ql/models/marketmodels/products/pathwise/pathwiseproductcashrebate.hpp>
#include <ql/models/marketmodels/products/pathwise/pathwiseproductinversefloater.hpp>
#include <ql/models/marketmodels/products/pathwise/pathwiseproductswap.hpp>
#include <ql/models/marketmodels/products/pathwise/pathwiseproductswaption.hpp>
#include <ql/models/marketmodels/products/singleproductcomposite.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const std::vector<Time> times = {1.0, 2.0, 3.0, 4.0, 5.0}, payments = {2.0, 3.0, 4.0, 5.0};
    const std::vector<Real> ones(4, 1.0), strikes = {0.03, 0.035, 0.04, 0.045};

    LMMCurveState state(Size step, Size first) {
        static const std::vector<std::vector<Rate>> rates = {
            {0.040, 0.042, 0.044, 0.046}, {0.040, 0.055, 0.050, 0.048}, {0.040, 0.055, 0.031, 0.036}, {0.040, 0.055, 0.031, 0.061}};
        LMMCurveState s(times);
        s.setOnForwardRates(rates[step], first);
        return s;
    }

    json amount(Real a) { return a; }
    json amount(const std::vector<Real>& a) { return a; }

    void reserve(Real&) {}
    void reserve(std::vector<Real>& a) { a.resize(payments.size() + 1); }

    template <class Product>
    json step(Product& p, Size i, bool& done) {
        std::vector<Size> numbers(p.numberOfProducts());
        std::vector<std::vector<typename Product::CashFlow>> flows(
            p.numberOfProducts(), std::vector<typename Product::CashFlow>(p.maxNumberOfCashFlowsPerProductPerStep()));
        for (auto& row : flows)
            for (auto& flow : row)
                reserve(flow.amount);
        // the pathwise products need the rates of the past too
        done = p.nextTimeStep(state(i, std::is_same<decltype(flows[0][0].amount), Real>::value ? i : 0), numbers, flows);
        json result = json::array();
        for (Size j = 0; j < numbers.size(); ++j) {
            json row = json::array();
            for (Size k = 0; k < numbers[j]; ++k)
                row.push_back({flows[j][k].timeIndex, amount(flows[j][k].amount)});
            result.push_back(row);
        }
        return result;
    }

    template <class Product>
    json rest(Product& p, Size i, bool done) {
        json steps = json::array();
        for (; i < payments.size() && !done; ++i)
            steps.push_back(step(p, i, done));
        return steps;
    }

    // the copy is made after the given number of steps and goes on before the product does
    template <class Product>
    json copied(Product& p, Size steps) {
        json first = json::array();
        bool done = false;
        p.reset();
        for (Size i = 0; i < steps && !done; ++i)
            first.push_back(step(p, i, done));
        const auto copy = p.clone();
        const json ofCopy = rest(*copy, steps, done), ofProduct = rest(p, steps, done);
        copy->reset();
        return {{"before", first}, {"copy", ofCopy}, {"product", ofProduct}, {"copy after a reset", rest(*copy, 0, false)}};
    }

    std::vector<ext::shared_ptr<StrikedTypePayoff>> calls(Size n) {
        std::vector<ext::shared_ptr<StrikedTypePayoff>> payoffs;
        for (Size i = 0; i < n; ++i)
            payoffs.push_back(ext::make_shared<PlainVanillaPayoff>(Option::Call, strikes[i]));
        return payoffs;
    }
}

int main() {
    ReferenceWriter out("models/marketmodels", QL_VERSION, "cloned_products_probe");
    const auto add = [&](const std::string& name, auto product) {
        out.addCase(name, json::object(), {{"after 1", copied(product, 1)}, {"after 2", copied(product, 2)}});
    };

    const MultiStepForwards forwards(times, ones, payments, strikes);
    const MultiStepSwap swap(times, ones, ones, payments, 0.04);
    const MultiStepRatchet ratchet(times, ones, payments, 1.0, 1.0, 0.001, -0.001, 0.02);
    const MarketModelPathwiseSwap pathwiseSwap(times, ones, strikes);
    add("forwards", forwards);
    add("swap", swap);
    add("ratchet", ratchet);
    add("optionlets", MultiStepOptionlets(times, ones, payments, std::vector<ext::shared_ptr<Payoff>>(4, ext::make_shared<PlainVanillaPayoff>(Option::Call, 0.04))));
    add("TARN", MultiStepTarn(times, ones, ones, payments, payments, 0.05, std::vector<Real>(4, 0.07), ones, std::vector<Real>(4, 0.0)));
    add("inverse floater", MultiStepInverseFloater(times, ones, ones, std::vector<Real>(4, 0.07), ones, std::vector<Real>(4, 0.001), payments));
    add("coterminal swaps", MultiStepCoterminalSwaps(times, ones, ones, payments, 0.04));
    add("coinitial swaps", MultiStepCoinitialSwaps(times, ones, ones, payments, 0.04));
    add("coterminal swaptions", MultiStepCoterminalSwaptions(times, payments, calls(4)));
    {
        ext::shared_ptr<StrikedTypePayoff> call = calls(1)[0];
        add("swaption", MultiStepSwaption(times, 2, 4, call));
    }
    add("caplets and swaptions of two periods", MultiStepPeriodCapletSwaptions(times, {3.0, 5.0}, {3.0, 5.0}, calls(2), calls(2), 2, 0));

    const EvolutionDescription evolution(times, {1.0, 2.0, 3.0, 4.0});
    Matrix amounts(2, 4);
    for (Size i = 0; i < 2; ++i)
        for (Size j = 0; j < 4; ++j)
            amounts[i][j] = 0.01 * Real(i + 1) + 0.001 * Real(j);
    add("rebate", MarketModelCashRebate(evolution, payments, amounts, 2));
    add("exercise value", ExerciseAdapter(NothingExerciseValue(times)));

    // exercise at the second time for the first strategy, at once for the second one, never for the third one
    const SwapRateTrigger second(times, {0.045, 0.045, 0.045}, {1.0, 2.0, 3.0}), atOnce(times, {0.04, 0.04, 0.04}, {1.0, 2.0, 3.0}),
        never(times, {0.1, 0.1, 0.1}, {1.0, 2.0, 3.0});
    const Clone<MarketModelMultiProduct> rebate{MarketModelCashRebate(EvolutionDescription(times, {1.0, 2.0, 3.0}), {1.0, 2.0, 3.0}, Matrix(1, 3, 0.01), 1)};
    const CallSpecifiedMultiProduct called(swap, second);
    add("callable, called at the second time", called);
    add("callable, called at once", CallSpecifiedMultiProduct(swap, atOnce));
    add("callable, not called", CallSpecifiedMultiProduct(swap, never));
    add("callable with a rebate", CallSpecifiedMultiProduct(swap, second, rebate));
    {
        CallSpecifiedMultiProduct disabled(swap, second);
        disabled.disableCallability();
        add("callable, but disabled", disabled);
    }

    MultiProductComposite several;
    several.add(ratchet, 2.0);
    several.subtract(forwards);
    several.finalize();
    add("several products", several);
    SingleProductComposite one;
    one.add(ratchet, 2.0);
    one.subtract(forwards);
    one.finalize();
    add("several products as one", one);

    MultiProductComposite nested;
    nested.add(called);
    nested.add(several);
    nested.finalize();
    add("a callable and several products", nested);

    // each product has its own copy of the strategy
    MultiProductComposite shared;
    {
        const SwapRateTrigger strategy(times, {0.045, 0.045, 0.02}, {1.0, 2.0, 3.0});
        CallSpecifiedMultiProduct a(swap, strategy), b(ratchet, strategy);
        json steps = json::array();
        bool done = false;
        a.reset();
        b.reset();
        for (Size i = 0; i < 3; ++i) {
            const json ofA = step(a, i, done), ofB = step(b, i, done);
            steps.push_back({ofA, ofB});
        }
        out.addCase("two products on one strategy", json::object(), steps);
    }

    add("pathwise swap", pathwiseSwap);
    add("pathwise caplets", MarketModelPathwiseMultiCaplet(times, ones, payments, strikes));
    add("pathwise deflated caplets", MarketModelPathwiseMultiDeflatedCaplet(times, ones, payments, strikes));
    add("pathwise deflated cap", MarketModelPathwiseMultiDeflatedCap(times, ones, payments, 0.035, {{0, 2}, {1, 4}}));
    add("pathwise rebate", MarketModelPathwiseCashRebate(evolution, payments, amounts, 2));
    add("pathwise inverse floater", MarketModelPathwiseInverseFloater(times, ones, ones, std::vector<Real>(4, 0.07), ones, std::vector<Real>(4, 0.001), payments));
    add("pathwise swaptions", MarketModelPathwiseCoterminalSwaptionsDeflated(times, strikes));
    add("pathwise callable, called at the second time", CallSpecifiedPathwiseMultiProduct(pathwiseSwap, second));
    add("pathwise callable, not called", CallSpecifiedPathwiseMultiProduct(pathwiseSwap, never));
    add("pathwise swap in a wrapper", MultiProductPathwiseWrapper(pathwiseSwap));

    out.write();
    return 0;
}
