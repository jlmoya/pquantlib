// migration-harness/cpp/probes/v143_inst_isdacalc/probe.cpp
//
// The numbers behind three cases of test-suite/creditdefaultswap.cpp, in full:
//
//   * testIsdaEngine: 20 conventional trades on the 2009 Markit curve;
//   * testIsdaCalculatorReconcileSingleQuote: one trade on the 2021 Markit curve;
//   * testIsdaCalculatorReconcileSingleWithIssueDateInThePast: the same trade, made
//     in 2019, so that its accrual rebate has been paid.
//
// The test suite compares with Markit to 1e-6 per cent at best. This probe prints
// what C++ itself computes, together with the bootstrapped curves.
//
// Emits JSON on stdout; stored as references/v143/inst/isdacalc.json.

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/currencies/america.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/indexes/iborindex.hpp>
#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/instruments/makecds.hpp>
#include <ql/pricingengines/credit/isdacdsengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>

using namespace QuantLib;

namespace {

typedef PiecewiseYieldCurve<Discount, LogLinear> IsdaCurve;

ext::shared_ptr<IsdaCurve> isdaCurve(const std::vector<int>& depositMonths,
                                     const std::vector<Real>& depositQuotes,
                                     const std::vector<int>& swapYears,
                                     const std::vector<Real>& swapQuotes,
                                     Frequency fixedFrequency,
                                     const ext::shared_ptr<IborIndex>& index) {
    std::vector<ext::shared_ptr<RateHelper>> helpers;
    for (Size i = 0; i < depositMonths.size(); ++i)
        helpers.push_back(ext::make_shared<DepositRateHelper>(depositQuotes[i],
                                                              depositMonths[i] * Months, 2,
                                                              WeekendsOnly(), ModifiedFollowing,
                                                              false, Actual360()));
    for (Size i = 0; i < swapYears.size(); ++i)
        helpers.push_back(ext::make_shared<SwapRateHelper>(
            swapQuotes[i], swapYears[i] * Years, WeekendsOnly(), fixedFrequency, ModifiedFollowing,
            Thirty360(Thirty360::BondBasis), index));
    return ext::make_shared<IsdaCurve>(0, WeekendsOnly(), helpers, Actual365Fixed());
}

void emitCurve(const std::string& key, const IsdaCurve& curve) {
    std::cout << "  \"" << key << "\": [\n";
    const auto nodes = curve.nodes();
    for (Size i = 0; i < nodes.size(); ++i)
        std::cout << "    [" << nodes[i].first.serialNumber() << ", " << nodes[i].second << "]"
                  << (i + 1 < nodes.size() ? "," : "") << "\n";
    std::cout << "  ],\n";
}

ext::shared_ptr<PricingEngine> isdaEngine(Rate h,
                                          Real recovery,
                                          const Handle<YieldTermStructure>& discount) {
    const Handle<DefaultProbabilityTermStructure> probability(
        ext::make_shared<FlatHazardRate>(0, WeekendsOnly(), h, Actual365Fixed()));
    return ext::make_shared<IsdaCdsEngine>(probability, recovery, discount, ext::nullopt,
                                           IsdaCdsEngine::Taylor, IsdaCdsEngine::HalfDayBias,
                                           IsdaCdsEngine::Piecewise);
}

void emitTrade(Rate h, const CreditDefaultSwap& cds) {
    std::cout << "\"hazard_rate\": " << h << ", \"npv\": " << cds.NPV()
              << ", \"fair_upfront\": " << cds.fairUpfront()
              << ", \"fair_spread\": " << cds.fairSpread()
              << ", \"coupon_leg_npv\": " << cds.couponLegNPV()
              << ", \"default_leg_npv\": " << cds.defaultLegNPV()
              << ", \"accrual_rebate_npv\": " << cds.accrualRebateNPV()
              << ", \"accrual_rebate_date\": " << cds.accrualRebate()->date().serialNumber() << "}";
}

} // namespace

int main() {
    std::cout << std::setprecision(17) << "{\n";
    {
        Settings::instance().evaluationDate() = Date(21, May, 2009);
        const auto index = ext::make_shared<IborIndex>("IsdaIbor", 3 * Months, 2, USDCurrency(),
                                                       WeekendsOnly(), ModifiedFollowing, false,
                                                       Actual360());
        const auto curve = isdaCurve(
            {1, 2, 3, 6, 9, 12}, {0.003081, 0.005525, 0.007163, 0.012413, 0.014, 0.015488},
            {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30},
            {0.011907, 0.01699, 0.021198, 0.02444, 0.026937, 0.028967, 0.030504, 0.031719, 0.03279,
             0.034535, 0.036217, 0.036981, 0.037246, 0.037605},
            Semiannual, index);
        const Handle<YieldTermStructure> discount(curve);
        emitCurve("curve_2009", *curve);
        std::cout << "  \"trades_2009\": [\n";
        const Date termDates[] = {Date(20, June, 2010), Date(20, June, 2011), Date(20, June, 2012),
                                  Date(20, June, 2016), Date(20, June, 2019)};
        bool first = true;
        for (const Date& termDate : termDates) {
            for (const Real spread : {0.001, 0.1}) {
                for (const Real recovery : {0.2, 0.4}) {
                    const ext::shared_ptr<CreditDefaultSwap> quoted =
                        MakeCreditDefaultSwap(termDate, spread).withNominal(10000000.);
                    const Rate h = quoted->impliedHazardRate(0., discount, Actual365Fixed(),
                                                             recovery, 1e-10,
                                                             CreditDefaultSwap::ISDA);
                    const ext::shared_ptr<CreditDefaultSwap> trade =
                        MakeCreditDefaultSwap(termDate, 0.01)
                            .withNominal(10000000.)
                            .withPricingEngine(isdaEngine(h, recovery, discount));
                    std::cout << (first ? "" : ",\n") << "    {\"term_date\": "
                              << termDate.serialNumber() << ", \"spread\": " << spread
                              << ", \"recovery\": " << recovery << ", ";
                    first = false;
                    emitTrade(h, *trade);
                }
            }
        }
        std::cout << "\n  ],\n";
    }
    {
        Settings::instance().evaluationDate() = Date(26, July, 2021);
        const auto index = ext::make_shared<IborIndex>("IsdaIbor", 6 * Months, 2, EURCurrency(),
                                                       WeekendsOnly(), ModifiedFollowing, false,
                                                       Actual360());
        const auto curve = isdaCurve(
            {1, 3, 6, 12}, {-0.0056, -0.005440, -0.005190, -0.004930},
            {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30},
            {-0.004820, -0.004420, -0.003990, -0.003520, -0.002970, -0.002370, -0.001760, -0.001140,
             -0.000540, 0.000570, 0.001880, 0.002940, 0.002820},
            Annual, index);
        const Handle<YieldTermStructure> discount(curve);
        emitCurve("curve_2021", *curve);
        const Date maturity(20, June, 2026);
        const ext::shared_ptr<CreditDefaultSwap> quoted =
            MakeCreditDefaultSwap(maturity, 0.006713).withNominal(1e6);
        const Rate h = quoted->impliedHazardRate(0., discount, Actual365Fixed(), 0.4, 1e-10,
                                                 CreditDefaultSwap::ISDA);
        const ext::shared_ptr<CreditDefaultSwap> trade =
            MakeCreditDefaultSwap(maturity, 0.01)
                .withNominal(1e6)
                .withPricingEngine(isdaEngine(h, 0.4, discount));
        std::cout << "  \"single_quote\": {";
        emitTrade(h, *trade);
        std::cout << ",\n";
        const ext::shared_ptr<CreditDefaultSwap> oldTrade =
            MakeCreditDefaultSwap(maturity, 0.01)
                .withNominal(1e6)
                .withPricingEngine(isdaEngine(h, 0.4, discount))
                .withTradeDate(Date(20, July, 2019));
        // The upfront is in the past, so there is no fair upfront.
        std::cout << "  \"issue_date_in_the_past\": {\"hazard_rate\": " << h
                  << ", \"npv\": " << oldTrade->NPV()
                  << ", \"fair_spread\": " << oldTrade->fairSpread()
                  << ", \"coupon_leg_npv\": " << oldTrade->couponLegNPV()
                  << ", \"default_leg_npv\": " << oldTrade->defaultLegNPV()
                  << ", \"accrual_rebate_npv\": " << oldTrade->accrualRebateNPV()
                  << ", \"accrual_rebate_date\": "
                  << oldTrade->accrualRebate()->date().serialNumber() << "}\n";
    }
    std::cout << "}\n";
    return 0;
}
