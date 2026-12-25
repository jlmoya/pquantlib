// migration-harness/cpp/probes/v143_cf_yoyleg/probe.cpp
//
// Pins the coupon dates of yoyInflationLeg on schedules with a short first or
// last period.
//
// yoyInflationLeg::operator Leg() gives such a coupon the reference period of
// a full tenor (yoyinflationcoupon.cpp). It shows in the accrual period of an
// ISMA day counter and, for the last coupon, in the fixing date, which is
// taken from the end of the reference period.
//
// The schedules are chosen so that the calendar has to move a reference date
// off a weekend, and one has a single period, which is first and last at once.
//
// Dates are serial numbers. Emits JSON on stdout; stored as
// references/v143/cf/yoyleg.json.

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/cashflows/yoyinflationcoupon.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/settings.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actualactual.hpp>

using namespace QuantLib;

namespace {

bool first = true;

void emit(const std::string& key, const Schedule& schedule) {
    const Leg leg = yoyInflationLeg(schedule, TARGET(), ext::make_shared<YYEUHICP>(), 3 * Months,
                                    CPI::Flat)
                        .withNotionals(1000.0)
                        .withPaymentDayCounter(ActualActual(ActualActual::ISMA))
                        .withPaymentAdjustment(ModifiedFollowing);
    std::cout << (first ? "" : ",\n") << "  \"" << key << "\": [";
    first = false;
    for (Size i = 0; i < leg.size(); ++i) {
        const auto c = ext::dynamic_pointer_cast<YoYInflationCoupon>(leg[i]);
        std::cout << (i ? "," : "") << "\n    {\"payment_date\": " << c->date().serialNumber()
                  << ", \"accrual_start\": " << c->accrualStartDate().serialNumber()
                  << ", \"accrual_end\": " << c->accrualEndDate().serialNumber()
                  << ",\n     \"reference_start\": " << c->referencePeriodStart().serialNumber()
                  << ", \"reference_end\": " << c->referencePeriodEnd().serialNumber()
                  << ", \"fixing_date\": " << c->fixingDate().serialNumber()
                  << ",\n     \"accrual_period\": " << c->accrualPeriod() << "}";
    }
    std::cout << "]";
}

} // namespace

int main() {
    Settings::instance().evaluationDate() = Date(13, August, 2007);
    std::cout << std::setprecision(17) << "{\n";

    auto make = [](const Date& from, const Date& to, BusinessDayConvention bdc) {
        return MakeSchedule().from(from).to(to).withTenor(1 * Years).withCalendar(TARGET())
            .withConvention(bdc);
    };
    const Date start(13, August, 2007);
    emit("regular", make(start, Date(13, August, 2010), Unadjusted).backwards());
    emit("short_first", make(start, Date(13, February, 2011), Unadjusted).backwards());
    emit("short_first_adjusted",
         make(start, Date(10, February, 2011), ModifiedFollowing).backwards());
    emit("short_last", make(start, Date(13, November, 2010), Unadjusted).forwards());
    emit("short_last_adjusted",
         make(Date(8, August, 2007), Date(12, November, 2010), ModifiedFollowing).forwards());
    emit("single_short", make(start, Date(13, February, 2008), Unadjusted).backwards());
    emit("dates_only", Schedule({start, Date(13, February, 2008), Date(13, February, 2009)}));

    std::cout << "\n}\n";
    return 0;
}
