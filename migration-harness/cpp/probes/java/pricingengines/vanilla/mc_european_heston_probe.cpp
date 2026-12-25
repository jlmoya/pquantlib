// Reference values for MCEuropeanHestonEngine: a few paths with every discretization of HestonProcess, driven by
// pseudo-random and by low-discrepancy numbers. The seed fixes the paths, so that both sides must agree to all digits.
// BroadieKayaExactSchemeLobatto is left out: its upper limit of integration comes from a fourth difference with a step
// of 0.01, which rounding changes by several percent, so that its values are only defined up to its accuracy of 1e-4.

#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/pricingengines/vanilla/mceuropeanhestonengine.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

int main() {
    ReferenceWriter out("pricingengines/vanilla/mc_european_heston", QL_VERSION, "mc_european_heston_probe");
    const Date today(15, January, 2026);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0));
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.05, dc));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.02, dc));

    const std::vector<std::pair<std::string, HestonProcess::Discretization>> schemes = {
        {"PartialTruncation", HestonProcess::PartialTruncation},
        {"FullTruncation", HestonProcess::FullTruncation},
        {"Reflection", HestonProcess::Reflection},
        {"NonCentralChiSquareVariance", HestonProcess::NonCentralChiSquareVariance},
        {"QuadraticExponential", HestonProcess::QuadraticExponential},
        {"QuadraticExponentialMartingale", HestonProcess::QuadraticExponentialMartingale},
        {"BroadieKayaExactSchemeLaguerre", HestonProcess::BroadieKayaExactSchemeLaguerre},
        {"BroadieKayaExactSchemeTrapezoidal", HestonProcess::BroadieKayaExactSchemeTrapezoidal}};

    for (const auto& scheme : schemes) {
        const bool exact = scheme.first.substr(0, 7) == "Broadie";
        const Size steps = exact ? 1 : 4, samples = exact ? 31 : 127;
        const auto process =
            ext::make_shared<HestonProcess>(r, q, s0, 0.04, 1.2, 0.06, 0.5, -0.6, scheme.second);
        for (const bool lowDiscrepancy : {false, true}) {
            VanillaOption option(ext::make_shared<PlainVanillaPayoff>(Option::Call, 95.0),
                                 ext::make_shared<EuropeanExercise>(today + 365));
            json expected;
            if (lowDiscrepancy) {
                option.setPricingEngine(MakeMCEuropeanHestonEngine<LowDiscrepancy>(process)
                                            .withSteps(steps).withSamples(samples));
                expected["npv"] = option.NPV();
            } else {
                option.setPricingEngine(MakeMCEuropeanHestonEngine<PseudoRandom>(process)
                                            .withSteps(steps).withAntitheticVariate().withSamples(samples).withSeed(1234));
                expected["npv"] = option.NPV();
                expected["error"] = option.errorEstimate();
            }
            out.addCase(scheme.first + (lowDiscrepancy ? "/low_discrepancy" : "/pseudo_random"),
                        json{{"scheme", scheme.first}, {"low_discrepancy", lowDiscrepancy}, {"steps", steps},
                             {"samples", samples}}, expected);
        }
    }
    out.write();
}
