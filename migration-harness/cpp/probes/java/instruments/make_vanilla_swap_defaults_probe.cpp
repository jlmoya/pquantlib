// migration-harness/cpp/probes/instruments/make_vanilla_swap_defaults_probe.cpp
// Reference values for what MakeVanillaSwap and VanillaSwap do when the caller gives no payment convention and no fixed
// rate: the last payment dates, for evaluation dates over two years, and the at-the-money rate with and without a
// separate discount curve. Then the start date that MakeVanillaSwap finds from the evaluation date, the settlement days,
// the calendar of these days and the forward start.

#include <ql/version.hpp>
#include <ql/cashflows/coupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <sstream>
#include <string>
#include <vector>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

std::string payments(const VanillaSwap& swap) {
    std::ostringstream out;
    out << swap.paymentConvention();
    for (const auto& leg : {swap.fixedLeg(), swap.floatingLeg()})
        for (const auto& cf : leg)
            out << ' ' << cf->date().serialNumber();
    return out.str();
}

} // namespace

int main() {
    ReferenceWriter out("instruments/make_vanilla_swap_defaults", QL_VERSION, "make_vanilla_swap_defaults_probe");
    const auto index = ext::make_shared<Euribor6M>();
    const DayCounter bondBasis = Thirty360(Thirty360::BondBasis);

    for (int years : {2, 30}) {
        json made = json::array(), direct = json::array(), days = json::array();
        for (Date d(1, January, 2026); d <= Date(31, December, 2027); d += 4) {
            Settings::instance().evaluationDate() = d;
            const ext::shared_ptr<VanillaSwap> swap = MakeVanillaSwap(years * Years, index, 0.03)
                                                          .withFixedLegConvention(Unadjusted)
                                                          .withFixedLegTerminationDateConvention(Unadjusted);
            days.push_back(d.serialNumber());
            made.push_back(payments(*swap));
            direct.push_back(payments(VanillaSwap(Swap::Payer, 100.0, swap->fixedSchedule(), 0.03, bondBasis,
                                                  swap->floatingSchedule(), index, 0.0, index->dayCounter())));
        }
        out.addCase("payments/" + std::to_string(years) + "Y", json{{"years", years}, {"evaluation_days", days}},
                    json{{"make", made}, {"constructor", direct}});
    }

    const Date today(24, December, 2026);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> forecast(ext::make_shared<ZeroCurve>(
        std::vector<Date>{today, today + 5 * Years, today + 40 * Years}, std::vector<Rate>{0.01, 0.03, 0.05},
        Actual365Fixed()));
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.08, Actual365Fixed()));
    const auto linked = ext::make_shared<Euribor6M>(forecast);
    for (int years : {2, 10, 30}) {
        const ext::shared_ptr<VanillaSwap> single = MakeVanillaSwap(years * Years, linked);
        const ext::shared_ptr<VanillaSwap> dual =
            MakeVanillaSwap(years * Years, linked).withDiscountingTermStructure(discount);
        out.addCase("atm/" + std::to_string(years) + "Y", json{{"years", years}},
                    json{{"single_curve", single->fixedRate()},
                         {"discount_curve", dual->fixedRate()},
                         {"discount_curve_npv", dual->NPV()}});
    }

    // a Saturday, a holiday in London only, the day before a holiday in New York only
    for (const Date& d : {Date(3, May, 2025), Date(5, May, 2025), Date(2, July, 2026)}) {
        Settings::instance().evaluationDate() = d;
        for (Integer days : {-1, 0, 1, 2})
            for (Integer forward : {0, 9, -2})
                for (bool settlementCalendar : {false, true}) {
                    MakeVanillaSwap make(1 * Years, index);
                    make.withFixedRate(0.03).withForwardStart(forward * Days).withFloatingLegCalendar(UnitedKingdom());
                    if (days >= 0)
                        make.withSettlementDays(days);
                    if (settlementCalendar)
                        make.withSettlementCalendar(UnitedStates(UnitedStates::Settlement));
                    const ext::shared_ptr<VanillaSwap> swap = make;
                    out.addCase("start/" + std::to_string(d.serialNumber()) + "/" + std::to_string(days) + "/" +
                                    std::to_string(forward) + (settlementCalendar ? "/calendar" : ""),
                                json{{"evaluation", d.serialNumber()},
                                     {"settlement_days", days < 0 ? json(nullptr) : json(days)},
                                     {"forward_days", forward},
                                     {"settlement_calendar", settlementCalendar}},
                                json{{"start", swap->startDate().serialNumber()},
                                     {"maturity", swap->maturityDate().serialNumber()},
                                     {"fixed_rate", swap->fixedRate()}});
                }
    }
    out.write();
    return 0;
}
