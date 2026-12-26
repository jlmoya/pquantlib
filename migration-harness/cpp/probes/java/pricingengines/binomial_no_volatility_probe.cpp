// migration-harness/cpp/probes/pricingengines/binomial_no_volatility_probe.cpp
// Binomial engines without volatility, where nodes of a tree can coincide.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/lattices/extendedbinomialtree.hpp>
#include <ql/instruments/barrieroption.hpp>
#include <ql/instruments/payoffs.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/pricingengines/barrier/binomialbarrierengine.hpp>
#include <ql/pricingengines/barrier/discretizedbarrieroption.hpp>
#include <ql/pricingengines/vanilla/binomialengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015);

    ext::shared_ptr<GeneralizedBlackScholesProcess> process(Rate q, Rate r) {
        return ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, q, Actual365Fixed())),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, Actual365Fixed())),
            Handle<BlackVolTermStructure>(
                ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.0, Actual365Fixed())));
    }

    json results(OneAssetOption& option, const ext::shared_ptr<PricingEngine>& engine) {
        try {
            option.setPricingEngine(engine);
            json all = {option.NPV()};
            for (const auto greek : {&OneAssetOption::delta, &OneAssetOption::gamma, &OneAssetOption::theta}) {
                try {
                    all.push_back((option.*greek)());
                } catch (const std::exception& e) {
                    all.push_back(e.what());
                }
            }
            return all;
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    template <class T>
    void tree(ReferenceWriter& out, const std::string& name) {
        for (const auto& [market, q, r] : {std::tuple<std::string, Rate, Rate>{"no drift", 0.03, 0.03}, {"drift", 0.01, 0.04}}) {
            for (Real strike : {90.0, 100.0}) {
                const auto payoff = ext::make_shared<PlainVanillaPayoff>(Option::Call, strike);
                const auto exercise = ext::make_shared<AmericanExercise>(today, today + 365);
                const json inputs = {{"tree", name}, {"q", q}, {"r", r}, {"strike", strike}};
                const std::string end = name + ", " + market + ", " + std::to_string(int(strike));
                VanillaOption vanilla(payoff, exercise);
                out.addCase("vanilla, " + end, inputs, results(vanilla, ext::make_shared<BinomialVanillaEngine<T>>(process(q, r), 11)));
                BarrierOption barrier(Barrier::DownOut, 80.0, 1.0, payoff, exercise);
                out.addCase("barrier, " + end, inputs,
                            results(barrier, ext::make_shared<BinomialBarrierEngine<T, DiscretizedBarrierOption>>(process(q, r), 11)));
                out.addCase("Derman-Kani, " + end, inputs,
                            results(barrier, ext::make_shared<BinomialBarrierEngine<T, DiscretizedDermanKaniBarrierOption>>(process(q, r), 11)));
            }
        }
    }

}

int main() {
    ReferenceWriter out("pricingengines/binomial_no_volatility", QL_VERSION, "binomial_no_volatility_probe");
    Settings::instance().evaluationDate() = today;
    tree<JarrowRudd>(out, "JarrowRudd");
    tree<CoxRossRubinstein>(out, "CoxRossRubinstein");
    tree<AdditiveEQPBinomialTree>(out, "AdditiveEQPBinomialTree");
    tree<Trigeorgis>(out, "Trigeorgis");
    tree<Tian>(out, "Tian");
    tree<LeisenReimer>(out, "LeisenReimer");
    tree<Joshi4>(out, "Joshi4");
    out.write();
    return 0;
}
