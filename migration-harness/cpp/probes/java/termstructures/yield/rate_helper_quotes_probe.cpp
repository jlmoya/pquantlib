// migration-harness/cpp/probes/termstructures/yield/rate_helper_quotes_probe.cpp
// Dates and implied quotes of deposit, FRA, futures and swap helpers on a flat curve, for each argument of their constructors:
// pillar, fixing of the past, IMM dates, indexed coupons, end of month, settlement days, conventions, discount curve.
// Also the arguments they refuse. The spot date is 30 June 2015, so that the end of month matters.

#include <ql/version.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/canada.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("termstructures/yield/rate_helper_quotes", QL_VERSION, "rate_helper_quotes_probe");
    const Date today(26, June, 2015);
    Settings::instance().evaluationDate() = today;
    const Calendar target = TARGET();
    const DayCounter thirty360 = Thirty360(Thirty360::BondBasis), act365 = Actual365Fixed();
    auto e6 = ext::make_shared<Euribor6M>();
    e6->addFixing(Date(10, June, 2015), 0.0123);
    auto curve = ext::make_shared<FlatForward>(today, 0.02, act365);
    Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.05, act365));
    Handle<Quote> rate(ext::make_shared<SimpleQuote>(0.02)), spread(ext::make_shared<SimpleQuote>(0.003)), none;
    const auto maturity = Pillar::MaturityDate, relevant = Pillar::LastRelevantDate, custom = Pillar::CustomDate;
    const Date pillar(15, November, 2015), late(15, January, 2030);

    auto add = [&](const std::string& name, const std::function<ext::shared_ptr<RateHelper>()>& make) {
        json result;
        try {
            auto helper = make();
            result["earliestDate"] = helper->earliestDate().serialNumber();
            result["maturityDate"] = helper->maturityDate().serialNumber();
            result["latestRelevantDate"] = helper->latestRelevantDate().serialNumber();
            result["pillarDate"] = helper->pillarDate().serialNumber();
            result["latestDate"] = helper->latestDate().serialNumber();
            helper->setTermStructure(curve.get());
            result["impliedQuote"] = helper->impliedQuote();
        } catch (std::exception& e) {
            result["throws"] = e.what();
        }
        out.addCase(name, json::object(), result);
    };

    add("deposit", [&] { return ext::make_shared<DepositRateHelper>(rate, e6); });
    add("deposit_no_index", [&] {
        return ext::make_shared<DepositRateHelper>(rate, 6 * Months, 2, target, ModifiedFollowing, true, act365);
    });
    add("deposit_past_fixing", [&] { return ext::make_shared<DepositRateHelper>(rate, Date(10, June, 2015), e6); });
    add("deposit_missing_fixing", [&] { return ext::make_shared<DepositRateHelper>(rate, Date(11, June, 2015), e6); });

    add("fra", [&] { return ext::make_shared<FraRateHelper>(rate, 3, e6); });
    add("fra_maturity", [&] { return ext::make_shared<FraRateHelper>(rate, 3, e6, maturity); });
    add("fra_par", [&] { return ext::make_shared<FraRateHelper>(rate, 3, e6, relevant, Date(), false); });
    add("fra_months", [&] {
        return ext::make_shared<FraRateHelper>(rate, 3, 9, 2, target, ModifiedFollowing, true, act365);
    });
    add("fra_months_custom", [&] {
        return ext::make_shared<FraRateHelper>(rate, 3, 9, 2, target, ModifiedFollowing, true, act365, custom, pillar,
                                               false);
    });
    add("fra_months_reversed", [&] {
        return ext::make_shared<FraRateHelper>(rate, 9, 9, 2, target, ModifiedFollowing, true, act365);
    });
    add("fra_period", [&] {
        return ext::make_shared<FraRateHelper>(rate, 5 * Weeks, 6, 2, target, ModifiedFollowing, true, act365, maturity,
                                               Date(), false);
    });
    add("fra_period_index", [&] { return ext::make_shared<FraRateHelper>(rate, 5 * Weeks, e6, custom, pillar); });
    add("fra_custom_too_early", [&] { return ext::make_shared<FraRateHelper>(rate, 6, e6, custom, pillar); });
    add("fra_custom_too_late", [&] { return ext::make_shared<FraRateHelper>(rate, 6, e6, custom, late); });
    add("fra_imm", [&] { return ext::make_shared<FraRateHelper>(rate, Natural(1), Natural(3), e6); });
    add("fra_imm_maturity", [&] {
        return ext::make_shared<FraRateHelper>(rate, Natural(2), Natural(3), e6, maturity, Date(), false);
    });
    add("fra_dates", [&] {
        return ext::make_shared<FraRateHelper>(rate, Date(17, August, 2015), Date(15, February, 2016), e6);
    });
    add("fra_past_fixing", [&] {
        return ext::make_shared<FraRateHelper>(rate, Date(12, June, 2015), Date(14, December, 2015), e6);
    });
    add("fra_missing_fixing", [&] {
        return ext::make_shared<FraRateHelper>(rate, Date(15, June, 2015), Date(15, December, 2015), e6);
    });

    // A day counter that needs the reference period.
    const DayCounter canadian = Actual365Fixed(Actual365Fixed::Canadian);
    auto cad = ext::make_shared<IborIndex>("foo", 3 * Months, 2, Currency(), Canada(), ModifiedFollowing, true, canadian);
    const Date imm(16, September, 2015);
    add("futures_canadian_months", [&] {
        return ext::make_shared<FuturesRateHelper>(98.0, imm, 3, target, ModifiedFollowing, true, canadian);
    });
    add("futures_canadian_dates", [&] {
        return ext::make_shared<FuturesRateHelper>(98.0, imm, Date(16, December, 2015), canadian, 0.001);
    });
    add("futures_canadian_index", [&] { return ext::make_shared<FuturesRateHelper>(98.0, imm, cad); });

    auto swap = [&](const Handle<Quote>& s, const Period& forward, const Handle<YieldTermStructure>& d, Natural days,
                    Pillar::Choice p, const Date& c, bool eom, const ext::optional<bool>& indexed,
                    const ext::optional<BusinessDayConvention>& convention, Frequency frequency = Annual) {
        return ext::make_shared<SwapRateHelper>(rate, 2 * Years, target, frequency, Unadjusted, thirty360, e6, s,
                                                forward, d, days, p, c, eom, indexed, convention);
    };
    const Handle<YieldTermStructure> own;
    const Natural spot = Null<Natural>();
    const Date date(15, November, 2016);
    add("swap", [&] { return swap(none, 0 * Days, own, spot, relevant, Date(), false, {}, {}); });
    add("swap_spread_forward", [&] { return swap(spread, 3 * Months, own, spot, relevant, Date(), false, {}, {}); });
    add("swap_discount", [&] { return swap(none, 0 * Days, discount, spot, relevant, Date(), false, {}, {}); });
    add("swap_settlement_days", [&] { return swap(none, 0 * Days, own, 5, relevant, Date(), false, {}, {}); });
    add("swap_maturity", [&] { return swap(none, 0 * Days, own, spot, maturity, Date(), false, {}, {}); });
    add("swap_custom", [&] { return swap(none, 0 * Days, own, spot, custom, date, false, {}, {}); });
    add("swap_custom_too_early", [&] { return swap(none, 0 * Days, own, spot, custom, today, false, {}, {}); });
    add("swap_custom_too_late", [&] { return swap(none, 0 * Days, own, spot, custom, late, false, {}, {}); });
    add("swap_end_of_month", [&] { return swap(none, 0 * Days, own, spot, relevant, Date(), true, {}, {}); });
    add("swap_indexed", [&] { return swap(none, 0 * Days, own, spot, relevant, Date(), false, true, {}); });
    add("swap_at_par", [&] { return swap(none, 0 * Days, own, spot, relevant, Date(), false, false, {}); });
    add("swap_float_convention", [&] {
        return swap(none, 2 * Months, own, spot, relevant, Date(), false, {}, Unadjusted);
    });
    add("swap_once", [&] { return swap(none, 0 * Days, own, spot, relevant, Date(), false, {}, {}, Once); });

    const Date start(31, July, 2015), end(31, July, 2018);
    auto dated = [&](Frequency frequency, const Handle<YieldTermStructure>& d, Pillar::Choice p, const Date& c,
                     bool eom, const ext::optional<bool>& indexed,
                     const ext::optional<BusinessDayConvention>& convention) {
        return ext::make_shared<SwapRateHelper>(rate, start, end, target, frequency, Unadjusted, thirty360, e6, spread,
                                                d, p, c, eom, indexed, convention);
    };
    add("dates", [&] { return dated(Annual, own, relevant, Date(), false, {}, {}); });
    add("dates_all", [&] { return dated(Semiannual, discount, custom, date, true, true, Following); });
    add("dates_once", [&] { return dated(Once, own, relevant, Date(), false, {}, {}); });

    auto index = ext::make_shared<EuriborSwapIsdaFixA>(3 * Years);
    add("swap_index", [&] { return ext::make_shared<SwapRateHelper>(rate, index); });
    add("swap_index_all", [&] {
        return ext::make_shared<SwapRateHelper>(rate, index, spread, 1 * Months, discount, custom, date, true, true);
    });
    out.write();
    return 0;
}
