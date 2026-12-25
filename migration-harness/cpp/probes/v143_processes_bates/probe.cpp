// migration-harness/cpp/probes/v143_processes_bates/probe.cpp
//
// BatesProcess: one step of evolve and a Monte Carlo price.
//
// evolve takes two more normal draws than the Heston process. The first gives the number of jumps through
// the inverse Poisson distribution, the second their size. The default scheme is FullTruncation, not that
// of HestonProcess. The draws below give no jump, some jumps, and with 9 a probability that rounds to 1.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/processes/bates.json.

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/pricingengines/vanilla/mceuropeanhestonengine.hpp>
#include <ql/processes/batesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

const Date kToday(15, January, 2026);

Handle<YieldTermStructure> curve(Rate r0, Rate r1, Rate r2) {
    const std::vector<Date> dates = {kToday, kToday + 365, kToday + 1095};
    const std::vector<Rate> rates = {r0, r1, r2};
    return Handle<YieldTermStructure>(ext::make_shared<ZeroCurve>(dates, rates, Actual365Fixed()));
}

} // namespace

int main() {
    std::cout << std::setprecision(17);
    Settings::instance().evaluationDate() = kToday;
    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0));
    const Handle<YieldTermStructure> r = curve(0.02, 0.04, 0.05), q = curve(0.01, 0.02, 0.01);

    const auto make = [&](const std::string& scheme) {
        if (scheme == "default")
            return ext::make_shared<BatesProcess>(r, q, s0, 0.04, 1.2, 0.05, 0.3, -0.6, 0.8, -0.1, 0.15);
        return ext::make_shared<BatesProcess>(r, q, s0, 0.04, 1.2, 0.05, 0.3, -0.6, 0.8, -0.1, 0.15,
                                              scheme == "QuadraticExponentialMartingale"
                                                  ? HestonProcess::QuadraticExponentialMartingale
                                                  : HestonProcess::BroadieKayaExactSchemeTrapezoidal);
    };

    std::cout << "{\n  \"cases\": [\n";
    bool first = true;
    for (const std::string scheme :
         {"default", "QuadraticExponentialMartingale", "BroadieKayaExactSchemeTrapezoidal"}) {
        const auto process = make(scheme);
        const Size n = process->factors();
        std::cout << (first ? "" : ",\n") << "    {\"scheme\": \"" << scheme << "\", \"factors\": " << n
                  << ", \"steps\": [";
        first = false;
        bool firstStep = true;
        for (const Real jumpDraw : {-9.0, 0.5, 1.8, 3.5, 9.0}) {
            Array dw(n, 0.4);
            dw[0] = 0.3;
            dw[1] = -0.8;
            dw[n - 2] = jumpDraw;
            dw[n - 1] = -0.7;
            const Array y = process->evolve(0.3, {95.0, 0.04}, 0.25, dw);
            std::cout << (firstStep ? "" : ", ") << "{\"dw\": [";
            for (Size i = 0; i < n; ++i)
                std::cout << (i == 0 ? "" : ", ") << dw[i];
            std::cout << "], \"x\": [" << y[0] << ", " << y[1] << "]}";
            firstStep = false;
        }
        VanillaOption option(ext::make_shared<PlainVanillaPayoff>(Option::Call, 95.0),
                             ext::make_shared<EuropeanExercise>(kToday + 365));
        const bool exact = n == 5;
        option.setPricingEngine(MakeMCEuropeanHestonEngine<PseudoRandom>(process)
                                    .withSteps(exact ? 1 : 4)
                                    .withAntitheticVariate()
                                    .withSamples(exact ? 31 : 127)
                                    .withSeed(1234));
        const Real npv = option.NPV();
        std::cout << "],\n     \"npv\": " << npv << ", \"error\": " << option.errorEstimate() << "}";
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
