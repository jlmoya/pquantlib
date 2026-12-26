// migration-harness/cpp/probes/experimental/varianceoption/empty_dividend_probe.cpp
// Heston processes without a dividend curve, and the engine for variance options that wants none.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/varianceoption/integralhestonvarianceoptionengine.hpp>
#include <ql/experimental/varianceoption/varianceoption.hpp>
#include <ql/instruments/europeanoption.hpp>
#include <ql/models/equity/batesmodel.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/pricingengines/vanilla/analytichestonengine.hpp>
#include <ql/processes/batesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    json outcome(const std::function<Real()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }

}

int main() {
    ReferenceWriter out("experimental/varianceoption/empty_dividend", QL_VERSION, "empty_dividend_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto flat = [](const Date& d, Rate r) {
        return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(d, r, Actual360()));
    };
    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(1.0));

    struct Curve {
        std::string name;
        Handle<YieldTermStructure> rate, dividend;
    };
    for (const Curve& c : std::vector<Curve>{{"no dividend curve", flat(today, 0.02), {}},
                                             {"no dividend curve, rates from another date", flat(today - 90, 0.02), {}},
                                             {"dividends of zero", flat(today, 0.02), flat(today, 0.0)},
                                             {"dividends", flat(today, 0.02), flat(today, 0.03)}}) {
        const auto value = [&](Option::Type type, Real strike, Real v0) {
            VarianceOption option(ext::make_shared<PlainVanillaPayoff>(type, strike), 100.0, today, today + 360);
            option.setPricingEngine(ext::make_shared<IntegralHestonVarianceOptionEngine>(
                ext::make_shared<HestonProcess>(c.rate, c.dividend, s0, v0, 2.0, 0.01, 0.1, -0.5)));
            return option.NPV();
        };
        out.addCase("engine, " + c.name, json::object(),
                    {outcome([&] { return value(Option::Call, 0.05, 2.0); }), outcome([&] { return value(Option::Put, 0.7, 1.5); })});
    }

    const auto process = ext::make_shared<HestonProcess>(flat(today, 0.02), Handle<YieldTermStructure>(), s0, 0.04, 2.0, 0.05, 0.3, -0.5);
    const auto bates = ext::make_shared<BatesProcess>(flat(today, 0.02), Handle<YieldTermStructure>(), s0, 0.04, 2.0, 0.05, 0.3, -0.5,
                                                      0.1, -0.05, 0.1);
    const auto model = ext::make_shared<HestonModel>(process);
    const auto batesModel = ext::make_shared<BatesModel>(bates);
    EuropeanOption option(ext::make_shared<PlainVanillaPayoff>(Option::Call, 1.0), ext::make_shared<EuropeanExercise>(today + 360));
    option.setPricingEngine(ext::make_shared<AnalyticHestonEngine>(model));
    const Array x = process->initialValues(), dw = {0.1, 0.2};
    out.addCase("process", json::object(),
                {{"drift", outcome([&] { return process->drift(0.0, x)[0]; })},
                 {"evolve", outcome([&] { return process->evolve(0.0, x, 0.1, dw)[0]; })},
                 {"pdf", outcome([&] { return process->pdf(0.1, 0.04, 1.0, 1e-3); })},
                 {"diffusion", outcome([&] { return process->diffusion(0.0, x)[0][0]; })},
                 {"time", outcome([&] { return process->time(today + 90); })},
                 {"Bates evolve", outcome([&] { return bates->evolve(0.0, x, 0.1, {0.1, 0.2, 0.3, 0.4})[0]; })}});
    out.addCase("model", json::object(),
                {{"theta", model->theta()},
                 {"v0", model->process()->v0()},
                 {"empty", model->process()->dividendYield().empty()},
                 {"Bates lambda", batesModel->lambda()},
                 {"Bates empty", batesModel->process()->dividendYield().empty()},
                 {"option", outcome([&] { return option.NPV(); })}});
    out.write();
    return 0;
}
