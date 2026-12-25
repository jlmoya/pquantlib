// migration-harness/cpp/probes/experimental/termstructures/basis_swap_rate_helpers_probe.cpp
// Reference values for IborIborBasisSwapRateHelper and OvernightIborBasisSwapRateHelper: their dates for evaluation
// dates over two years, and the quote they imply from a given curve, with par and with indexed coupons.

#include <ql/version.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/experimental/termstructures/basisswapratehelpers.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <sstream>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("experimental/termstructures/basis_swap_rate_helpers", QL_VERSION,
                        "basis_swap_rate_helpers_probe");
    const Calendar calendar = UnitedStates(UnitedStates::GovernmentBond);
    const DayCounter dc = Actual365Fixed();
    const Handle<Quote> basis(ext::make_shared<SimpleQuote>(0.0010));

    const auto make = [&](const std::string& kind, const Period& tenor, bool endOfMonth,
                          const Handle<YieldTermStructure>& known,
                          const Handle<YieldTermStructure>& discount) -> ext::shared_ptr<RateHelper> {
        if (kind == "overnight_ibor")
            return ext::make_shared<OvernightIborBasisSwapRateHelper>(
                basis, tenor, 2, calendar, ModifiedFollowing, endOfMonth, ext::make_shared<Sofr>(known),
                ext::make_shared<USDLibor>(6 * Months), discount);
        const bool bootstrapBase = kind == "ibor_ibor_base";
        return ext::make_shared<IborIborBasisSwapRateHelper>(
            basis, tenor, 2, calendar, ModifiedFollowing, endOfMonth,
            ext::make_shared<USDLibor>(3 * Months, bootstrapBase ? Handle<YieldTermStructure>() : known),
            ext::make_shared<USDLibor>(6 * Months, bootstrapBase ? known : Handle<YieldTermStructure>()), discount,
            bootstrapBase);
    };

    // dates, as serial numbers
    for (const std::string kind : {"ibor_ibor_base", "overnight_ibor"})
        for (int months : {18, 120})
            for (bool endOfMonth : {false, true}) {
                json rows = json::array();
                for (Date d(1, January, 2026); d <= Date(31, December, 2027); d += 3) {
                    Settings::instance().evaluationDate() = d;
                    const Handle<YieldTermStructure> flat(ext::make_shared<FlatForward>(d, 0.02, dc));
                    const auto helper = make(kind, months * Months, endOfMonth, flat, flat);
                    std::ostringstream row;
                    row << d.serialNumber() << ' ' << helper->earliestDate().serialNumber() << ' '
                        << helper->maturityDate().serialNumber() << ' '
                        << helper->latestRelevantDate().serialNumber() << ' ' << helper->pillarDate().serialNumber()
                        << ' ' << helper->latestDate().serialNumber();
                    rows.push_back(row.str());
                }
                out.addCase("dates/" + kind + "/" + std::to_string(months) + "M" + (endOfMonth ? "/eom" : ""),
                            json{{"kind", kind},
                                 {"months", months},
                                 {"end_of_month", endOfMonth},
                                 {"columns",
                                  "evaluationDate earliestDate maturityDate latestRelevantDate pillarDate latestDate"}},
                            json{{"rows", rows}});
            }

    // implied quotes; the swaps start on the last business day of January, so the end-of-month flag matters
    const Date today(28, January, 2026);
    Settings::instance().evaluationDate() = today;
    const auto curve = [&](Rate r1, Rate r2, Rate r3) {
        return ext::make_shared<ZeroCurve>(std::vector<Date>{today, today + 3 * Years, today + 40 * Years},
                                           std::vector<Rate>{r1, r2, r3}, dc);
    };
    const Handle<YieldTermStructure> known(curve(0.010, 0.025, 0.040));
    const Handle<YieldTermStructure> discount(curve(0.050, 0.060, 0.070));
    const auto solved = curve(0.012, 0.030, 0.043);
    for (const std::string kind : {"ibor_ibor_base", "ibor_ibor_other", "overnight_ibor"})
        for (int months : {12, 60, 240})
            for (bool endOfMonth : {false, true})
                for (bool external : {true, false})
                  for (bool par : {true, false}) {
                    if (!external && kind != "overnight_ibor")
                        continue; // the Ibor-Ibor helper needs a discount curve
                    if (par)
                        IborCoupon::Settings::instance().createAtParCoupons();
                    else
                        IborCoupon::Settings::instance().createIndexedCoupons();
                    const auto helper = make(kind, months * Months, endOfMonth, known,
                                             external ? discount : Handle<YieldTermStructure>());
                    helper->setTermStructure(solved.get());
                    out.addCase("quote/" + kind + "/" + std::to_string(months) + "M" + (endOfMonth ? "/eom" : "") +
                                    (external ? "" : "/no_discount_curve") + (par ? "" : "/indexed"),
                                json{{"kind", kind},
                                     {"months", months},
                                     {"end_of_month", endOfMonth},
                                     {"external_discount", external},
                                     {"par", par}},
                                json{{"implied_quote", helper->impliedQuote()}});
                }
    out.write();
    return 0;
}
