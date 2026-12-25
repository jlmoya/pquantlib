// migration-harness/cpp/probes/v143_inst_cdsexpiry/probe.cpp
//
// Pins when a CreditDefaultSwap counts as expired
// (CreditDefaultSwap::isExpired, ql/instruments/creditdefaultswap.cpp).
//
// The coupons are asked hasOccurred() without a date, so the evaluation date
// decides, together with includeReferenceDateEvents and includeTodaysCashFlows.
// The protection start plays no part. An expired swap returns zero for the NPV,
// the leg values and both fair quotes without calling its engine.
//
// On the Sunday before the last payment the swap is alive but the engine sees no
// coupon left, so the fair spread is not available (null).
//
// The accrual rebate NPV is not printed: C++ leaves it unset for an expired swap.
//
// Emits JSON on stdout; stored as references/v143/inst/cdsexpiry.json.

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/pricingengines/credit/midpointcdsengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>

using namespace QuantLib;

namespace {

bool firstEmitted = false;

// Prints "null" where C++ throws because the result is not available.
template <class F>
std::string value(F f) {
    std::ostringstream out;
    try {
        out << std::setprecision(17) << f();
    } catch (const Error&) {
        return "null";
    }
    return out.str();
}

void emit(const std::string& key, const Date& eval, bool includeReferenceDate,
          const ext::optional<bool>& includeToday) {
    Settings::instance().evaluationDate() = eval;
    Settings::instance().includeReferenceDateEvents() = includeReferenceDate;
    Settings::instance().includeTodaysCashFlows() = includeToday;

    const Schedule schedule(Date(20, March, 2024), Date(20, June, 2026), 3 * Months, WeekendsOnly(),
                            Following, Unadjusted, DateGeneration::CDS, false);
    CreditDefaultSwap cds(Protection::Buyer, 10000000.0, 0.01, schedule, Following, Actual360(), true,
                          true, Date(20, March, 2024), ext::shared_ptr<Claim>(), Actual360(true));
    Handle<YieldTermStructure> discount(
        ext::make_shared<FlatForward>(0, WeekendsOnly(), 0.03, Actual365Fixed()));
    Handle<DefaultProbabilityTermStructure> probability(
        ext::make_shared<FlatHazardRate>(0, WeekendsOnly(), 0.02, Actual365Fixed()));
    cds.setPricingEngine(ext::make_shared<MidPointCdsEngine>(probability, 0.4, discount));

    if (firstEmitted)
        std::cout << ",\n";
    firstEmitted = true;
    std::cout << "  \"" << key << "\": {\n"
              << "    \"eval_date\": " << eval.serialNumber() << ",\n"
              << "    \"include_reference_date_events\": " << (includeReferenceDate ? "true" : "false")
              << ",\n"
              << "    \"include_todays_cash_flows\": "
              << (includeToday ? (*includeToday ? "true" : "false") : "null") << ",\n"
              << "    \"is_expired\": " << (cds.isExpired() ? "true" : "false") << ",\n"
              << "    \"npv\": " << value([&] { return cds.NPV(); }) << ",\n"
              << "    \"fair_spread\": " << value([&] { return cds.fairSpread(); }) << ",\n"
              << "    \"coupon_leg_npv\": " << value([&] { return cds.couponLegNPV(); }) << ",\n"
              << "    \"coupon_leg_bps\": " << value([&] { return cds.couponLegBPS(); }) << ",\n"
              << "    \"default_leg_npv\": " << value([&] { return cds.defaultLegNPV(); }) << ",\n"
              << "    \"upfront_npv\": " << value([&] { return cds.upfrontNPV(); }) << "\n"
              << "  }";
}

} // namespace

int main() {
    std::cout << std::setprecision(17) << "{\n";
    // The last coupon pays on Monday 22 June 2026.
    const Date last(22, June, 2026);

    emit("first_day", Date(20, March, 2024), false, ext::nullopt);
    emit("mid_life", Date(17, June, 2025), false, ext::nullopt);
    emit("friday_before_last_payment", last - 3, false, ext::nullopt);
    // Sunday: the curves already start on the payment date, the swap is still alive.
    emit("sunday_before_last_payment", last - 1, false, ext::nullopt);
    emit("last_payment", last, false, ext::nullopt);
    emit("last_payment_reference_date_events", last, true, ext::nullopt);
    emit("last_payment_todays_cash_flows", last, false, true);
    emit("last_payment_no_todays_cash_flows", last, true, false);
    emit("day_after_last_payment", last + 1, true, true);
    emit("year_later", last + 365, false, ext::nullopt);

    std::cout << "\n}\n";
    return 0;
}
