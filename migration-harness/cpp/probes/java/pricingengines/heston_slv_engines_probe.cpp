// migration-harness/cpp/probes/java/pricingengines/heston_slv_engines_probe.cpp
// The Monte Carlo engines whose process may be a HestonSLVProcess: a European and a discrete geometric average-price Asian option.

#include "../common.hpp"
#include <ql/exercise.hpp>
#include <ql/instruments/asianoption.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/pricingengines/asian/mc_discr_geom_av_price_heston.hpp>
#include <ql/pricingengines/vanilla/mceuropeanhestonengine.hpp>
#include <ql/processes/hestonslvprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/fixedlocalvolsurface.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>

using namespace QuantLib;

int main() {
    jqml_harness::ReferenceWriter out("pricingengines/heston/slv/engines", QL_VERSION, "heston_slv_engines_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Handle<YieldTermStructure> rTS(ext::make_shared<FlatForward>(today, 0.05, dc));
    const Handle<YieldTermStructure> qTS(ext::make_shared<FlatForward>(today, 0.02, dc));
    const Handle<Quote> spot(ext::make_shared<SimpleQuote>(100.0));

    const std::vector<Time> times{0.0, 0.5, 1.0};
    const std::vector<Real> strikes{60.0, 90.0, 110.0, 160.0};
    const auto vols = ext::make_shared<Matrix>(strikes.size(), times.size());
    for (Size i = 0; i < strikes.size(); ++i)
        for (Size j = 0; j < times.size(); ++j)
            (*vols)[i][j] = 1.3 - 0.15*Real(i) + 0.05*Real(j);
    const auto leverage = ext::make_shared<FixedLocalVolSurface>(today, times, strikes, vols, dc);

    const auto payoff = ext::make_shared<PlainVanillaPayoff>(Option::Call, 105.0);
    const auto exercise = ext::make_shared<EuropeanExercise>(today + 360);

    for (const Real sigma : {0.3, 1.2})
        for (const Real mixing : {1.0, 0.6}) {
            const auto process = ext::make_shared<HestonSLVProcess>(
                ext::make_shared<HestonProcess>(rTS, qTS, spot, 0.06, 1.5, 0.05, sigma, -0.6), leverage, mixing);
            const jqml_harness::json inputs{{"sigma", sigma}, {"mixing", mixing}};
            const std::string name = "sigma " + std::to_string(sigma) + ", mixing " + std::to_string(mixing);

            VanillaOption european(payoff, exercise);
            european.setPricingEngine(MakeMCEuropeanHestonEngine<PseudoRandom, Statistics, HestonSLVProcess>(process)
                .withSteps(12).withAntitheticVariate().withSamples(300).withSeed(42));
            out.addCase("European, " + name, inputs, {european.NPV(), european.errorEstimate()});

            DiscreteAveragingAsianOption asian(Average::Geometric, 1.0, 0,
                                               {today + 90, today + 180, today + 270, today + 360}, payoff, exercise);
            asian.setPricingEngine(MakeMCDiscreteGeometricAPHestonEngine<PseudoRandom, Statistics, HestonSLVProcess>(process)
                .withSteps(12).withSamples(300).withSeed(42));
            out.addCase("Asian, " + name, inputs, {asian.NPV(), asian.errorEstimate()});
        }
    out.write();
    return 0;
}
