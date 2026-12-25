// migration-harness/cpp/probes/errors/reported_failures_probe.cpp
// Inputs that QuantLib refuses with an error. Each case records the message, so that a port that only logs the problem
// and carries on can be told apart from one that reports it.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/finitedifferences/fdmdupire1dop.hpp>
#include <ql/experimental/finitedifferences/fdmzabrop.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/math/integrals/gausslobattointegral.hpp>
#include <ql/methods/finitedifferences/meshers/fdmmeshercomposite.hpp>
#include <ql/methods/finitedifferences/meshers/uniform1dmesher.hpp>
#include <ql/models/marketmodels/evolutiondescription.hpp>
#include <ql/models/marketmodels/products/pathwise/pathwiseproductcashrebate.hpp>
#include <ql/pricingengines/blackformula.hpp>
#include <ql/pricingengines/vanilla/analytichestonengine.hpp>
#include <ql/pricingengines/vanilla/bjerksundstenslandengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolsurface.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/volatility/equityfx/blackvolsurfacedelta.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper1.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("errors/reported_failures", QL_VERSION, "reported_failures_probe");
    const Date today(15, January, 2026);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Calendar target = TARGET();
    const auto flat = [&](Rate r) { return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, dc)); };

    const auto fails = [&](const std::string& name, const std::string& phrase, const std::function<void()>& f) {
        std::string message;
        try {
            f();
        } catch (const Error& e) {
            message = e.what();
        }
        QL_REQUIRE(message.find(phrase) != std::string::npos, name << ": unexpected message '" << message << "'");
        out.addCase("fails/" + name, json{{"phrase", phrase}}, json{{"message", message}});
    };

    // the exercise region of these options has two boundaries, which the approximation cannot handle
    const auto american = [&](Option::Type type, Rate r, Rate q) {
        const auto process = ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), flat(q), flat(r),
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.20, dc)));
        VanillaOption option(ext::make_shared<PlainVanillaPayoff>(type, 100.0),
                             ext::make_shared<AmericanExercise>(today, today + 365));
        option.setPricingEngine(ext::make_shared<BjerksundStenslandApproximationEngine>(process));
        option.NPV();
    };
    fails("bjerksund_stensland/call", "double-boundary case r<q<0 for a call given",
          [&] { american(Option::Call, -0.05, -0.02); });
    fails("bjerksund_stensland/put", "double-boundary case r<q<0 for a call given",
          [&] { american(Option::Put, -0.02, -0.05); });

    fails("gauss_lobatto/odd_function", "can not calculate absolute accuracy from relative accuracy",
          [] { GaussLobattoIntegral(1000, 1e-10, 1e-6)([](Real x) { return x; }, -1.0, 1.0); });

    const auto axis = [] { return ext::make_shared<Uniform1dMesher>(0.1, 1.0, 5); };
    const FdmDupire1dOp dupire(ext::make_shared<FdmMesherComposite>(axis()), Array(5, 0.2));
    fails("fdm_dupire/apply_direction", "direction too large", [&] { dupire.apply_direction(1, Array(5, 1.0)); });
    fails("fdm_dupire/solve_splitting", "direction too large",
          [&] { dupire.solve_splitting(1, Array(5, 1.0), 0.1); });
    const FdmZabrOp zabr(ext::make_shared<FdmMesherComposite>(axis(), axis()), 0.7, 0.3, -0.2, 1.0);
    fails("fdm_zabr/apply_direction", "direction too large", [&] { zabr.apply_direction(2, Array(25, 1.0)); });
    fails("fdm_zabr/solve_splitting", "direction too large", [&] { zabr.solve_splitting(2, Array(25, 1.0), 0.1); });

    const EvolutionDescription evolution(std::vector<Time>{0.5, 1.0, 1.5});
    const MarketModelPathwiseCashRebate rebate(evolution, std::vector<Time>{0.5, 1.0}, Matrix(1, 2, 1.0), 1);
    fails("pathwise_cash_rebate/suggested_numeraires", "not implemented", [&] { rebate.suggestedNumeraires(); });

    // deltas beyond 1 do not exist, and the 50-delta convention needs forward deltas
    const auto deltaSurface = [&](Real putDelta, Real callDelta, DeltaVolQuote::AtmType atmType) {
        const BlackVolatilitySurfaceDelta surface(today, {today + 365, today + 730}, {putDelta}, {callDelta}, true,
                                                  Matrix(2, 3, 0.10), dc, target,
                                                  Handle<Quote>(ext::make_shared<SimpleQuote>(1.1)), flat(0.02),
                                                  flat(0.01), DeltaVolQuote::Spot, atmType);
        surface.blackVol(today + 365, 1.1);
    };
    fails("delta_surface/put", "Error during calculating put strike at delta",
          [&] { deltaSurface(-1.5, 0.25, DeltaVolQuote::AtmDeltaNeutral); });
    fails("delta_surface/atm", "Error during calculating atm strike",
          [&] { deltaSurface(-0.25, 0.25, DeltaVolQuote::AtmPutCall50); });
    fails("delta_surface/call", "Error during calculating call strike at delta",
          [&] { deltaSurface(-0.25, 1.5, DeltaVolQuote::AtmDeltaNeutral); });

    // the implied volatility search is allowed too few steps
    const std::vector<Rate> strikes{0.02, 0.03, 0.05};
    const std::vector<Period> tenors{1 * Years, 2 * Years, 3 * Years};
    Matrix termVols(3, 3);
    for (Size i = 0; i < 3; ++i)
        for (Size j = 0; j < 3; ++j)
            termVols[i][j] = 0.30 - 0.03 * Real(i) - 2.0 * strikes[j];
    const auto stripper = [&](Natural maxIter, bool dontThrow) {
        const auto surface = ext::make_shared<CapFloorTermVolSurface>(today, target, Following, tenors, strikes,
                                                                      termVols, dc);
        return ext::make_shared<OptionletStripper1>(surface, ext::make_shared<Euribor6M>(flat(0.035)), Null<Rate>(),
                                                    1.0e-6, maxIter, Handle<YieldTermStructure>(), ShiftedLognormal,
                                                    0.0, dontThrow);
    };
    fails("optionlet_stripper/too_few_iterations", "could not bootstrap optionlet",
          [&] { stripper(3, false)->optionletVolatilities(0); });
    for (Natural maxIter : {3, 5, 100}) {
        json vols = json::array();
        const auto s = stripper(maxIter, true);
        for (Size i = 0; i < s->optionletMaturities(); ++i)
            vols.push_back(s->optionletVolatilities(i));
        out.addCase("optionlet_stripper/dont_throw/" + std::to_string(maxIter), json{{"max_iter", maxIter}},
                    json{{"volatilities", vols}});
    }

    // a negative forward is fine when the displacement makes it positive
    for (Rate strike : {-0.004, 0.0, 0.01}) {
        const Real price = blackFormula(Option::Call, strike, -0.002, 0.25, 0.97, 0.03);
        out.addCase("implied_std_dev/negative_forward/k" + std::to_string(int(strike * 1000)),
                    json{{"strike", strike}, {"forward", -0.002}, {"discount", 0.97}, {"displacement", 0.03}},
                    json{{"price", price},
                         {"std_dev", blackFormulaImpliedStdDev(Option::Call, strike, -0.002, price, 0.97, 0.03,
                                                               Null<Real>(), 1.0e-12)}});
    }

    // without variance the second bound does not exist, and the first one is used
    for (Real v0 : {0.0, 1e-20, 0.04}) {
        const Real limit = AnalyticHestonEngine::Integration::andersenPiterbargIntegrationLimit(0.5, 1e-8, v0, 1.0);
        out.addCase("heston_limit/v0_" + std::string(v0 == 0.0 ? "0" : v0 < 0.01 ? "tiny" : "0.04"),
                    json{{"c_inf", 0.5}, {"epsilon", 1e-8}, {"v0", v0}, {"t", 1.0}}, json{{"limit", limit}});
    }
    out.write();
    return 0;
}
