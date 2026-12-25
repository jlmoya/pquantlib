// migration-harness/cpp/probes/pricingengines/swap/discounting_swap_engine_probe.cpp
// Results of DiscountingSwapEngine for every choice of settlement date, npv date and settlement-date flows, with a curve
// that starts on the evaluation date or before it, and a leg that trades ex-coupon.

#include <ql/version.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/simplecashflow.hpp>
#include <ql/instruments/swap.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    json value(const std::function<Real()>& f) {
        try {
            return f();
        } catch (const Error&) {
            return "not available";
        }
    }

}

int main() {
    ReferenceWriter out("pricingengines/swap/discounting_swap_engine", QL_VERSION, "discounting_swap_engine_probe");
    const Calendar calendar = NullCalendar();
    const Date start(15, March, 2025);
    // the first coupon is paid on 15 September 2025 and trades ex-coupon from 5 September
    const Schedule semiannual(start, start + 2 * Years, 6 * Months, calendar, Unadjusted, Unadjusted,
                              DateGeneration::Backward, false);
    const Schedule quarterly(start, start + 2 * Years, 3 * Months, calendar, Unadjusted, Unadjusted,
                             DateGeneration::Backward, false);
    const Leg first = FixedRateLeg(semiannual)
                          .withNotionals(1000.0)
                          .withCouponRates(0.05, Thirty360(Thirty360::BondBasis))
                          .withExCouponPeriod(10 * Days, calendar, Unadjusted);
    Leg second = FixedRateLeg(quarterly).withNotionals(1200.0).withCouponRates(0.03, Actual365Fixed());
    second.push_back(ext::make_shared<SimpleCashFlow>(7.5, start + 2 * Years));

    struct Dates { std::string name; Date evaluation, reference; };
    const std::vector<Dates> dates{
        {"before", Date(1, July, 2025), Date(1, July, 2025)},
        {"ex-coupon", Date(8, September, 2025), Date(8, September, 2025)},
        {"on payment", Date(15, September, 2025), Date(15, September, 2025)},
        {"curve starts earlier", Date(15, September, 2025), Date(12, September, 2025)},
        {"curve starts later", Date(12, September, 2025), Date(15, September, 2025)}};
    const Integer none = 9999;
    for (const auto& d : dates)
        for (Integer include : {-1, 0, 1})
            for (Integer settlement : {none, 0, 3, -1})
                for (Integer npv : {none, 0, 5, -1}) {
                    if ((settlement == -1 || npv == -1) && (d.name != "before" || include != -1))
                        continue; // a date before the reference date is refused in every case
                    Settings::instance().evaluationDate() = d.evaluation;
                    const Handle<YieldTermStructure> curve(
                        ext::make_shared<FlatForward>(d.reference, 0.04, Actual365Fixed()));
                    ext::optional<bool> includeFlows;
                    if (include >= 0)
                        includeFlows = include == 1;
                    Swap swap(std::vector<Leg>{first, second}, std::vector<bool>{true, false});
                    swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(
                        curve, includeFlows, settlement == none ? Date() : d.reference + settlement,
                        npv == none ? Date() : d.reference + npv));
                    const json in{{"evaluation", d.evaluation.serialNumber()},
                                  {"reference", d.reference.serialNumber()},
                                  {"include", include},
                                  {"settlement", settlement},
                                  {"npv", npv}};
                    json expected;
                    try {
                        swap.NPV();
                        expected = json{{"npv", swap.NPV()},
                                        {"error_estimate", value([&] { return swap.errorEstimate(); })},
                                        {"valuation_date", swap.valuationDate().serialNumber()},
                                        {"npv_date_discount", value([&] { return swap.npvDateDiscount(); })}};
                        for (Size i = 0; i < 2; ++i)
                            expected["legs"].push_back(
                                json{{"npv", value([&] { return swap.legNPV(i); })},
                                     {"bps", value([&] { return swap.legBPS(i); })},
                                     {"start_discount", value([&] { return swap.startDiscounts(i); })},
                                     {"end_discount", value([&] { return swap.endDiscounts(i); })}});
                    } catch (const Error& e) {
                        expected = json{{"error", e.what()}};
                    }
                    out.addCase(d.name + "/include " + std::to_string(include) + "/settlement " +
                                    std::to_string(settlement) + "/npv " + std::to_string(npv), in, expected);
                }
    out.write();
    return 0;
}
