// migration-harness/cpp/probes/java/cashflows/floating_amounts_probe.cpp
// Amounts and accrued amounts of floating-rate coupons whose nominals are no round numbers, to the last bit.

#include <ql/version.hpp>
#include <ql/cashflows/cashflows.hpp>
#include <ql/cashflows/floatingratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/cashflows/floating_amounts", QL_VERSION, "floating_amounts_probe");
    const Date today(30, April, 2014);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.025, Actual365Fixed()));
    const auto index = ext::make_shared<Euribor>(6 * Months, curve);
    const Schedule schedule(Date(5, May, 2014), Date(5, May, 2022), 6 * Months, TARGET(), ModifiedFollowing,
                            ModifiedFollowing, DateGeneration::Forward, false);
    for (const Real nominal : {0.9612222251, 1234567.89, 3.3}) {
        const Leg leg = IborLeg(schedule, index)
                            .withNotionals(nominal)
                            .withPaymentDayCounter(Actual360())
                            .withSpreads(0.00137)
                            .withGearings(1.7);
        std::vector<Real> amounts, accrued;
        for (const auto& cf : leg) {
            const auto coupon = ext::dynamic_pointer_cast<FloatingRateCoupon>(cf);
            amounts.push_back(coupon->amount());
            accrued.push_back(coupon->accruedAmount(coupon->accrualStartDate() + 71));
        }
        out.addCase("nominal " + std::to_string(nominal), {{"nominal", nominal}},
                    {{"amounts", amounts}, {"accrued", accrued}, {"npv", CashFlows::npv(leg, **curve, false)}});
    }
    out.write();
    return 0;
}
