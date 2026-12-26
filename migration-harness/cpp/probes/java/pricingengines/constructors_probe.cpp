// migration-harness/cpp/probes/java/pricingengines/constructors_probe.cpp
// What the shorter constructors give: engines without a curve, calculators from an option type and a strike,
// a Heston helper with a number as spot, an adaptive integral without a limit.

#include <ql/experimental/catbonds/montecarlocatbondengine.hpp>
#include <ql/instruments/payoffs.hpp>
#include <ql/math/integrals/kronrodintegral.hpp>
#include <ql/models/equity/hestonmodelhelper.hpp>
#include <ql/pricingengines/blackscholescalculator.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include <cmath>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    std::string message(const std::function<void()>& f) {
        try {
            f();
        } catch (const std::exception& e) {
            return e.what();
        }
        return "none";
    }

    json sensitivities(const BlackScholesCalculator& c) {
        return {{"value", c.value()},
                {"delta", {c.delta(), c.delta(95.0)}},
                {"elasticity", {c.elasticity(), c.elasticity(95.0)}},
                {"gamma", {c.gamma(), c.gamma(95.0)}},
                {"theta", {c.theta(1.5), c.theta(95.0, 1.5)}},
                {"theta per day", {c.thetaPerDay(1.5), c.thetaPerDay(95.0, 1.5)}},
                {"vega", c.vega(1.5)},
                {"strike sensitivity", c.strikeSensitivity()}};
    }
}

int main() {
    ReferenceWriter out("pricingengines/constructors", QL_VERSION, "constructors_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;

    for (Option::Type type : {Option::Call, Option::Put})
        for (Real strike : {90.0, 110.0}) {
            const json inputs = {{"type", int(type)}, {"strike", strike}};
            out.addCase("Black-Scholes, type and strike", inputs,
                        sensitivities(BlackScholesCalculator(type, strike, 100.0, 0.98, 0.25, 0.95)));
            out.addCase("Black-Scholes, payoff", inputs,
                        sensitivities(BlackScholesCalculator(ext::make_shared<AssetOrNothingPayoff>(type, strike), 100.0, 0.98, 0.25, 0.95)));
        }
    out.addCase("Black-Scholes, refused", json::object(),
                {message([] { BlackScholesCalculator(Option::Call, 100.0, -1.5, 0.98, 0.25, 0.95); }),
                 message([] { BlackScholesCalculator(Option::Call, 100.0, 100.0, 0.0, 0.25, 0.95); }),
                 message([] { BlackScholesCalculator(Option::Call, -100.0, 100.0, 0.98, 0.25, 0.95); })});

    const auto events = ext::make_shared<std::vector<std::pair<Date, Real>>>();
    const auto noRisk = ext::make_shared<EventSet>(events, Date(1, January, 2000), Date(31, December, 2010));
    out.addCase("no curve", json::object(),
                {{"DiscountingBondEngine", message([] { DiscountingBondEngine().calculate(); })},
                 {"DiscountingSwapEngine", message([] { DiscountingSwapEngine().calculate(); })},
                 {"MonteCarloCatBondEngine", message([&] { MonteCarloCatBondEngine(noRisk).calculate(); })}});

    const Handle<YieldTermStructure> rates(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const Handle<YieldTermStructure> dividends(ext::make_shared<FlatForward>(today, 0.01, Actual365Fixed()));
    const Handle<Quote> vol(ext::make_shared<SimpleQuote>(0.22));
    for (Real strike : {80.0, 120.0}) {
        const HestonModelHelper helper(18 * Months, TARGET(), 100.0, strike, vol, rates, dividends,
                                       BlackCalibrationHelper::PriceError);
        out.addCase("Heston helper", {{"strike", strike}},
                    {{"maturity", helper.maturity()}, {"market value", helper.marketValue()}, {"black price", helper.blackPrice(0.3)}});
    }

    out.addCase("adaptive integral", {{"tolerance", 1e-10}},
                GaussKronrodAdaptive(1e-10)([](Real x) { return std::exp(-x * x) * std::cos(3.0 * x); }, -2.0, 5.0));
    out.write();
    return 0;
}
