// migration-harness/cpp/probes/pricingengines/vanilla/binomial_vanilla_engine_probe.cpp
// Every result of BinomialVanillaEngine for each tree and exercise type, with odd, even and the fewest possible steps.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/lattices/extendedbinomialtree.hpp>
#include <ql/instruments/payoffs.hpp>
#include <ql/pricingengines/vanilla/binomialengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <string>
#include <vector>
#include "option_results.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(15, June, 2026);
    const int days = 400;

    ext::shared_ptr<GeneralizedBlackScholesProcess> process(Real spot, Rate q, Rate r, Volatility vol) {
        // sloped curves: theta takes the short rates, the tree those of the exercise date
        const std::vector<Date> dates{today, today + 5 * Years};
        return ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(spot)),
            Handle<YieldTermStructure>(
                ext::make_shared<ZeroCurve>(dates, std::vector<Rate>{q, q + 0.01}, Actual365Fixed())),
            Handle<YieldTermStructure>(
                ext::make_shared<ZeroCurve>(dates, std::vector<Rate>{r, r + 0.02}, Actual360())),
            Handle<BlackVolTermStructure>(
                ext::make_shared<BlackConstantVol>(today, NullCalendar(), vol, Actual365Fixed())));
    }

    ext::shared_ptr<Exercise> exercise(const std::string& type) {
        if (type == "european")
            return ext::make_shared<EuropeanExercise>(today + days);
        if (type == "american")
            return ext::make_shared<AmericanExercise>(today, today + days);
        return ext::make_shared<BermudanExercise>(std::vector<Date>{today + 100, today + 250, today + days});
    }

    struct Market {
        std::string name;
        Real spot;
        Rate q, r;
        Volatility vol;
    };

    template <class T> void add(ReferenceWriter& out, const std::string& tree) {
        for (const Market& m : {Market{"low", 90.0, 0.01, 0.05, 0.30}, Market{"high", 112.0, 0.06, 0.02, 0.18}})
            for (const std::string type : {"european", "american", "bermudan"})
                for (auto call : {true, false})
                    for (Size steps : {2, 41, 50}) {
                        VanillaOption option(
                            ext::make_shared<PlainVanillaPayoff>(call ? Option::Call : Option::Put, 100.0),
                            exercise(type));
                        option.setPricingEngine(
                            ext::make_shared<BinomialVanillaEngine<T>>(process(m.spot, m.q, m.r, m.vol), steps));
                        out.addCase(tree + "/" + m.name + "/" + type + (call ? "/call" : "/put") + "/n" +
                                        std::to_string(steps),
                                    json{{"tree", tree}, {"spot", m.spot}, {"q", m.q}, {"r", m.r}, {"vol", m.vol},
                                         {"exercise", type}, {"call", call}, {"steps", steps}},
                                    optionResults(option));
                    }
    }

}

int main() {
    ReferenceWriter out("pricingengines/vanilla/binomial_vanilla_engine", QL_VERSION, "binomial_vanilla_engine_probe");
    Settings::instance().evaluationDate() = today;

    add<JarrowRudd>(out, "JarrowRudd");
    add<CoxRossRubinstein>(out, "CoxRossRubinstein");
    add<AdditiveEQPBinomialTree>(out, "AdditiveEQPBinomialTree");
    add<Trigeorgis>(out, "Trigeorgis");
    add<Tian>(out, "Tian");
    add<LeisenReimer>(out, "LeisenReimer");
    add<Joshi4>(out, "Joshi4");
    add<ExtendedJarrowRudd>(out, "ExtendedJarrowRudd");
    add<ExtendedCoxRossRubinstein>(out, "ExtendedCoxRossRubinstein");
    add<ExtendedAdditiveEQPBinomialTree>(out, "ExtendedAdditiveEQPBinomialTree");
    add<ExtendedTrigeorgis>(out, "ExtendedTrigeorgis");
    add<ExtendedTian>(out, "ExtendedTian");
    add<ExtendedLeisenReimer>(out, "ExtendedLeisenReimer");
    add<ExtendedJoshi4>(out, "ExtendedJoshi4");

    // what the engine refuses
    const auto message = [](const auto& f) -> json {
        try {
            f();
        } catch (const Error&) {
            return json{{"throws", true}};
        }
        return json{{"throws", false}};
    };
    for (Size steps : {0, 1, 2})
        out.addCase("steps/" + std::to_string(steps), json{{"steps", steps}}, message([&] {
                        BinomialVanillaEngine<CoxRossRubinstein> engine(process(90.0, 0.01, 0.05, 0.30), steps);
                    }));
    for (bool plain : {false, true})
        out.addCase(plain ? "payoff/plain" : "payoff/digital", json{{"plain", plain}}, message([&] {
                        ext::shared_ptr<StrikedTypePayoff> payoff;
                        if (plain)
                            payoff = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
                        else
                            payoff = ext::make_shared<CashOrNothingPayoff>(Option::Call, 100.0, 10.0);
                        VanillaOption option(payoff, exercise("european"));
                        option.setPricingEngine(ext::make_shared<BinomialVanillaEngine<CoxRossRubinstein>>(
                            process(90.0, 0.01, 0.05, 0.30), 10));
                        option.NPV();
                    }));
    out.write();
    return 0;
}
