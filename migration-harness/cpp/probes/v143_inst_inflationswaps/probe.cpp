// migration-harness/cpp/probes/v143_inst_inflationswaps/probe.cpp
//
// The legs, values and fair rates of CPISwap and ZeroCouponInflationSwap with an interpolated and a flat observation
// of the index, and the observation lags that ZeroCouponInflationSwap refuses.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/inst/inflationswaps.json.

#include <iomanip>
#include <iostream>

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/instruments/cpiswap.hpp>
#include <ql/instruments/zerocouponinflationswap.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

    void printLeg(const Leg& leg) {
        for (Size i = 0; i < leg.size(); ++i)
            std::cout << (i == 0 ? "[[" : ", [") << leg[i]->date().serialNumber() << ", " << leg[i]->amount() << "]";
        std::cout << "]";
    }

    void printSwap(const Swap& swap) {
        std::cout << "\"npv\": " << swap.NPV() << ", \"leg_npv\": [" << swap.legNPV(0) << ", " << swap.legNPV(1)
                  << "], \"leg_bps\": [" << swap.legBPS(0) << ", " << swap.legBPS(1) << "],\n     \"legs\": [";
        printLeg(swap.leg(0));
        std::cout << ",\n              ";
        printLeg(swap.leg(1));
        std::cout << "]";
    }

}

int main() {
    std::cout << std::setprecision(17);
    const Date today(3, March, 2025), start(17, March, 2025), end(17, March, 2029);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> forward(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed()));
    const Handle<ZeroInflationTermStructure> inflation(ext::make_shared<ZeroInflationCurve>(
        today, std::vector<Date>{Date(1, January, 2025), Date(3, March, 2027), Date(3, March, 2035)},
        std::vector<Rate>{0.02, 0.03, 0.025}, Monthly, Actual365Fixed()));
    const auto index = ext::make_shared<UKRPI>(inflation);
    for (Integer k = 0; k <= 60; ++k)
        index->addFixing(Date(1, January, 2020) + k * Months, 290.0 + 1.5 * k + 0.25 * (k % 3));
    const auto euribor = ext::make_shared<Euribor>(6 * Months, forward);
    const auto engine = ext::make_shared<DiscountingSwapEngine>(discount);
    const auto schedule = [&](const Period& tenor) {
        return Schedule(start, end, tenor, TARGET(), ModifiedFollowing, ModifiedFollowing, DateGeneration::Backward,
                        false);
    };

    std::cout << "{\n  \"cpi\": [";
    bool first = true;
    for (const Swap::Type type : {Swap::Payer, Swap::Receiver})
        for (const bool subtract : {true, false})
            for (const Real nominal : {Real(Null<Real>()), 80.0})
                for (const CPI::InterpolationType interpolation : {CPI::Flat, CPI::Linear})
                    for (const bool coupons : {true, false}) {
                        // without coupons the last date is a Saturday, to be adjusted
                        const Schedule floating = coupons ? schedule(6 * Months) :
                                                            Schedule(std::vector<Date>{Date(17, March, 2029)},
                                                                     UnitedKingdom(), ModifiedFollowing);
                        CPISwap swap(type, 100.0, subtract, 0.001, Actual360(), floating, ModifiedFollowing, 2,
                                     euribor, 0.01, 330.0, Actual365Fixed(), schedule(1 * Years), ModifiedFollowing,
                                     3 * Months, index, interpolation, nominal);
                        swap.setPricingEngine(engine);
                        std::cout << (first ? "\n" : ",\n") << "    {\"payer\": " << (type == Swap::Payer ? "true" : "false")
                                  << ", \"subtract\": " << (subtract ? "true" : "false") << ", \"inflation_nominal\": ";
                        if (nominal == Null<Real>())
                            std::cout << "null";
                        else
                            std::cout << nominal;
                        std::cout << ", \"linear\": " << (interpolation == CPI::Linear ? "true" : "false")
                                  << ", \"coupons\": " << (coupons ? "true" : "false") << ",\n     \"fair_rate\": "
                                  << swap.fairRate();
                        if (coupons)
                            std::cout << ", \"fair_spread\": " << swap.fairSpread();
                        std::cout << ", ";
                        printSwap(swap);
                        std::cout << "}";
                        first = false;
                    }

    std::cout << "\n  ],\n  \"zero_coupon\": [";
    first = true;
    for (const Swap::Type type : {Swap::Payer, Swap::Receiver})
        for (const Date& maturity : {Date(16, May, 2025), Date(16, May, 2030)})
            for (const CPI::InterpolationType interpolation : {CPI::Flat, CPI::Linear}) {
                ZeroCouponInflationSwap swap(type, 100.0, Date(16, June, 2020), maturity, UnitedKingdom(),
                                             ModifiedFollowing, Actual365Fixed(), 0.03, index, 3 * Months,
                                             interpolation);
                const Rate withoutEngine = swap.fairRate();
                swap.setPricingEngine(engine);
                std::cout << (first ? "\n" : ",\n") << "    {\"payer\": " << (type == Swap::Payer ? "true" : "false")
                          << ", \"maturity\": " << maturity.serialNumber()
                          << ", \"linear\": " << (interpolation == CPI::Linear ? "true" : "false")
                          << ", \"fair_rate\": " << withoutEngine << ", \"fixed_leg_bps\": " << swap.fixedLegBPS()
                          << ",\n     ";
                printSwap(swap);
                std::cout << "}";
                first = false;
            }

    std::cout << "\n  ],\n  \"lags\": [";
    first = true;
    for (const CPI::InterpolationType interpolation : {CPI::Flat, CPI::Linear})
        for (const Period& lag : {20 * Days, 40 * Days, 1 * Months, 2 * Months, 8 * Weeks, 1 * Years}) {
            std::string outcome = "built";
            try {
                ZeroCouponInflationSwap swap(Swap::Payer, 100.0, Date(16, June, 2021), Date(16, May, 2025),
                                             UnitedKingdom(), ModifiedFollowing, Actual365Fixed(), 0.03, index, lag,
                                             interpolation);
            } catch (std::exception& e) {
                outcome = e.what();
            }
            std::cout << (first ? "\n" : ",\n") << "    {\"linear\": "
                      << (interpolation == CPI::Linear ? "true" : "false") << ", \"length\": " << lag.length()
                      << ", \"units\": " << Integer(lag.units()) << ", \"outcome\": \"" << outcome << "\"}";
            first = false;
        }
    std::cout << "\n  ]\n}\n";
    return 0;
}
