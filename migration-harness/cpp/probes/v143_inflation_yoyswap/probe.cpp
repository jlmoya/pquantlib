// migration-harness/cpp/probes/v143_inflation_yoyswap/probe.cpp
//
// YearOnYearInflationSwap built from its two schedules: the calendar that moves the payments of each leg,
// the coupons and the results, for both kinds of interpolation, both types and before and after payments.
//
// Emits JSON on stdout; stored as references/v143/inflation/yoyswap.json.

#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/yoyinflationcoupon.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/instruments/yearonyearinflationswap.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>

#include <iostream>
#include <nlohmann/json.hpp>
#include <vector>

using namespace QuantLib;
using json = nlohmann::ordered_json;

int main() {
    json out;
    out["probe"] = "v143_inflation_yoyswap";
    for (const Date& today : {Date(15, January, 2024), Date(20, January, 2025), Date(21, January, 2025),
                              Date(24, January, 2030)}) {
        Settings::instance().evaluationDate() = today;
        const Handle<YoYInflationTermStructure> curve(ext::make_shared<YoYInflationCurve>(
            Date(15, January, 2024),
            std::vector<Date>{Date(1, October, 2023), Date(1, October, 2025), Date(1, October, 2030)},
            std::vector<Rate>{0.021, 0.024, 0.029}, Monthly, Actual365Fixed()));
        const auto index = ext::make_shared<YYEUHICP>(curve);
        for (Integer m = 0; m < 84; ++m)
            index->addFixing(Date(1, January, 2023) + m * Months, 0.03 - 0.0001 * m, true);
        const Handle<YieldTermStructure> nominal(
            ext::make_shared<FlatForward>(0, NullCalendar(), 0.034, Actual365Fixed()));
        for (const auto type : {Swap::Payer, Swap::Receiver}) {
            for (const auto interpolation : {CPI::Flat, CPI::Linear}) {
                const Date start(20, January, 2024), end(20, January, 2030);
                const Schedule fixed(start, end, 1 * Years, TARGET(), Unadjusted, Unadjusted,
                                     DateGeneration::Backward, false);
                const Schedule yoy(start, end, 6 * Months, UnitedKingdom(), Following, Following,
                                   DateGeneration::Forward, false);
                YearOnYearInflationSwap swap(type, 1.0e6, fixed, 0.025, Thirty360(Thirty360::BondBasis), yoy,
                                             index, 3 * Months, interpolation, 0.0015, Actual360(),
                                             UnitedStates(UnitedStates::Settlement), Following);
                swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(nominal));
                json legs = json::array();
                for (const Leg& leg : swap.legs()) {
                    json flows = json::array();
                    for (const auto& flow : leg) {
                        const auto coupon = ext::dynamic_pointer_cast<Coupon>(flow);
                        flows.push_back({flow->date().serialNumber(), coupon->accrualStartDate().serialNumber(),
                                         coupon->accrualEndDate().serialNumber(), flow->amount()});
                    }
                    legs.push_back(flows);
                }
                json row{{"today", today.serialNumber()},
                         {"payer", type == Swap::Payer},
                         {"linear", interpolation == CPI::Linear},
                         {"legs", legs},
                         {"expired", swap.isExpired()},
                         {"npv", swap.NPV()},
                         {"fixed_npv", swap.fixedLegNPV()},
                         {"yoy_npv", swap.yoyLegNPV()}};
                if (!swap.isExpired()) {
                    row["fair_rate"] = swap.fairRate();
                    row["fair_spread"] = swap.fairSpread();
                }
                out["swaps"].push_back(row);
            }
        }
    }
    std::cout << out.dump(1) << '\n';
    return 0;
}
