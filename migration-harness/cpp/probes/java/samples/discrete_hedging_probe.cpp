// migration-harness/cpp/probes/java/samples/discrete_hedging_probe.cpp
// The numbers of Examples/DiscreteHedging with a fixed seed. ReplicationPathPricer is copied from the example.

#include <ql/version.hpp>
#include <ql/methods/montecarlo/montecarlomodel.hpp>
#include <ql/pricingengines/blackcalculator.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

class ReplicationPathPricer : public PathPricer<Path> {
  public:
    // real constructor
    ReplicationPathPricer(Option::Type type,
                          Real strike,
                          Rate r,
                          Time maturity,
                          Volatility sigma)
    : type_(type), strike_(strike),
      r_(r), maturity_(maturity), sigma_(sigma) {
        QL_REQUIRE(strike_ > 0.0, "strike must be positive");
        QL_REQUIRE(r_ >= 0.0,
                   "risk free rate (r) must be positive or zero");
        QL_REQUIRE(maturity_ > 0.0, "maturity must be positive");
        QL_REQUIRE(sigma_ >= 0.0,
                   "volatility (sigma) must be positive or zero");

    }
    // The value() method encapsulates the pricing code
    Real operator()(const Path& path) const override;

  private:
    Option::Type type_;
    Real strike_;
    Rate r_;
    Time maturity_;
    Volatility sigma_;
};

Real ReplicationPathPricer::operator()(const Path& path) const {

    Size n = path.length()-1;
    QL_REQUIRE(n>0, "the path cannot be empty");

    // discrete hedging interval
    Time dt = maturity_/n;

    // For simplicity, we assume the stock pays no dividends.
    Rate stockDividendYield = 0.0;

    // let's start
    Time t = 0;

    // stock value at t=0
    Real stock = path.front();

    // money account at t=0
    Real money_account = 0.0;

    /************************/
    /*** the initial deal ***/
    /************************/
    // option fair price (Black-Scholes) at t=0
    DiscountFactor rDiscount = std::exp(-r_*maturity_);
    DiscountFactor qDiscount = std::exp(-stockDividendYield*maturity_);
    Real forward = stock*qDiscount/rDiscount;
    Real stdDev = std::sqrt(sigma_*sigma_*maturity_);
    auto payoff = ext::make_shared<PlainVanillaPayoff>(type_,strike_);
    BlackCalculator black(payoff,forward,stdDev,rDiscount);
    // sell the option, cash in its premium
    money_account += black.value();
    // compute delta
    Real delta = black.delta(stock);
    // delta-hedge the option buying stock
    Real stockAmount = delta;
    money_account -= stockAmount*stock;

    /**********************************/
    /*** hedging during option life ***/
    /**********************************/
    for (Size step = 0; step < n-1; step++){

        // time flows
        t += dt;

        // accruing on the money account
        money_account *= std::exp( r_*dt );

        // stock growth:
        stock = path[step+1];

        // recalculate option value at the current stock value,
        // and the current time to maturity
        rDiscount = std::exp(-r_*(maturity_-t));
        qDiscount = std::exp(-stockDividendYield*(maturity_-t));
        forward = stock*qDiscount/rDiscount;
        stdDev = std::sqrt(sigma_*sigma_*(maturity_-t));
        BlackCalculator black(payoff,forward,stdDev,rDiscount);

        // recalculate delta
        delta = black.delta(stock);

        // re-hedging
        money_account -= (delta - stockAmount)*stock;
        stockAmount = delta;
    }

    /*************************/
    /*** option expiration ***/
    /*************************/
    // last accrual on my money account
    money_account *= std::exp( r_*dt );
    // last stock growth
    stock = path[n];

    // the hedger delivers the option payoff to the option holder
    Real optionPayoff = PlainVanillaPayoff(type_, strike_)(stock);
    money_account -= optionPayoff;

    // and unwinds the hedge selling his stock position
    money_account += stockAmount*stock;

    // final Profit&Loss
    return money_account;
}

namespace {
    json refused(Real strike, Rate r, Time maturity, Volatility sigma) {
        try {
            ReplicationPathPricer pricer(Option::Call, strike, r, maturity, sigma);
            return "accepted";
        } catch (const Error& e) {
            return std::string(e.what());
        }
    }
}

int main() {
    ReferenceWriter out("java/samples/discrete/hedging", QL_VERSION, "discrete_hedging_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Time maturity = 1.0 / 12.0;
    const Real strike = 100, s0 = 100;
    const Volatility sigma = 0.20;
    const Rate r = 0.05;

    const DiscountFactor discount = std::exp(-r * maturity);
    const BlackCalculator black(ext::make_shared<PlainVanillaPayoff>(Option::Call, strike), s0 * 1.0 / discount,
                                std::sqrt(sigma * sigma * maturity), discount);
    const Real vega = black.vega(maturity);
    out.addCase("option", {}, {{"value", black.value()}, {"vega", vega}});

    typedef SingleVariate<PseudoRandom>::path_generator_type generator_type;
    const DayCounter dc = Actual365Fixed();
    const auto process = ext::make_shared<BlackScholesMertonProcess>(
        makeQuoteHandle(s0), Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.0, dc)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, dc)),
        Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, TARGET(), sigma, dc)));
    for (const Size steps : {Size(21), Size(84)}) {
        MonteCarloModel<SingleVariate, PseudoRandom> simulation(
            ext::make_shared<generator_type>(process, maturity, steps,
                                             PseudoRandom::make_sequence_generator(steps, 42), false),
            ext::make_shared<ReplicationPathPricer>(Option::Call, strike, r, maturity, sigma), Statistics(), false);
        simulation.addSamples(1000);
        const Statistics& s = simulation.sampleAccumulator();
        out.addCase(std::to_string(steps) + " trades", {{"trades", steps}, {"samples", 1000}, {"seed", 42}},
                    {{"mean", s.mean()}, {"standard deviation", s.standardDeviation()}, {"skewness", s.skewness()},
                     {"kurtosis", s.kurtosis()}, {"formula", std::sqrt(M_PI / 4 / steps) * vega * sigma}});
    }

    out.addCase("refused", {},
                {{"strike", refused(0.0, r, maturity, sigma)}, {"rate", refused(strike, -0.01, maturity, sigma)},
                 {"maturity", refused(strike, r, 0.0, sigma)}, {"volatility", refused(strike, r, maturity, -0.1)}});
    out.write();
    return 0;
}
