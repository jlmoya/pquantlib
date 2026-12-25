// migration-harness/cpp/probes/cashflows/coupon_messages_probe.cpp
// What coupons and their pricers refuse, and which pricer decides about the period of an Ibor fixing.

#include <ql/version.hpp>
#include <ql/cashflows/blackovernightindexedcouponpricer.hpp>
#include <ql/cashflows/capflooredcoupon.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/cashflows/simplecashflow.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("cashflows/coupon_messages", QL_VERSION, "coupon_messages_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        std::string message = "none";
        try {
            f();
        } catch (const Error& e) {
            message = e.what();
        }
        out.addCase("refused: " + name, json::object(), message);
    };

    refused("cash flow without date", [] { SimpleCashFlow(100.0, Date()); });

    // the 30th and the 31st are the same day for this day counter
    const auto overnight = ext::make_shared<IborIndex>("Bond", 1 * Days, 0, EURCurrency(), NullCalendar(), Following,
                                                       false, Thirty360(Thirty360::BondBasis), curve);
    const auto oneDay = [&](const Date& start) {
        auto coupon =
            ext::make_shared<IborCoupon>(start + 1, 100.0, start, start + 1, 0, overnight, 1.0, 0.0, Date(), Date(),
                                         Actual365Fixed());
        coupon->setPricer(ext::make_shared<BlackIborCouponPricer>());
        return coupon;
    };
    const Date end(30, October, 2015), past(30, July, 2015);
    refused("forecast over no time", [&] { overnight->fixing(end); });
    refused("coupon over no time", [&] { oneDay(end)->rate(); });
    refused("fixing of a coupon over no time", [&] { oneDay(end)->indexFixing(); });
    refused("value date of a coupon over no time", [&] { oneDay(end)->fixingValueDate(); });
    refused("maturity date of a coupon over no time", [&] { oneDay(end)->fixingMaturityDate(); });
    refused("fixed coupon over no time", [&] { oneDay(past)->indexFixing(); });
    refused("missing fixing", [&] { oneDay(past - 1)->indexFixing(); });
    refused("coupon without pricer", [&] {
        IborCoupon(end + 1, 100.0, end, end + 1, 0, overnight).fixingValueDate();
    });
    refused("pricer of another coupon", [&] {
        const auto on = ext::make_shared<OvernightIndexedCoupon>(Date(18, December, 2015), 100.0,
                                                                 Date(16, October, 2015), Date(16, December, 2015),
                                                                 ext::make_shared<Eonia>(curve));
        BlackIborCouponPricer().initialize(*on);
    });

    // A coupon keeps the dates that it got from the first pricer that asked, until it is given one.
    const auto euribor = ext::make_shared<Euribor>(6 * Months, curve);
    const auto quarter = [&] {
        return IborCoupon(Date(16, March, 2016), 100.0, Date(16, December, 2015), Date(16, March, 2016), 2, euribor);
    };
    const auto pricer = [](bool indexed) {
        return ext::make_shared<BlackIborCouponPricer>(Handle<OptionletVolatilityStructure>(),
                                                       BlackIborCouponPricer::Black76,
                                                       Handle<Quote>(ext::make_shared<SimpleQuote>(1.0)), indexed);
    };
    const auto periods = [&](const std::string& name, const std::function<void(IborCoupon&)>& change) {
        IborCoupon coupon = quarter();
        coupon.setPricer(pricer(false));
        change(coupon);
        out.addCase("period: " + name, json::object(),
                    {{"end", coupon.fixingEndDate().serialNumber()}, {"maturity", coupon.fixingMaturityDate().serialNumber()},
                     {"time", coupon.spanningTime()}, {"index time", coupon.spanningTimeIndexMaturity()},
                     {"fixing", coupon.indexFixing()}});
    };
    periods("own pricer", [](IborCoupon&) {});
    periods("another pricer first", [&](IborCoupon& c) { pricer(true)->initialize(c); });
    periods("another pricer later", [&](IborCoupon& c) {
        c.fixingEndDate();
        pricer(true)->initialize(c);
    });
    periods("given another pricer", [&](IborCoupon& c) {
        c.fixingEndDate();
        c.setPricer(pricer(true));
    });

    // optionlets of overnight coupons
    const Handle<OptionletVolatilityStructure> vol(
        ext::make_shared<ConstantOptionletVolatility>(today, TARGET(), Following, 0.2, Actual365Fixed()));
    const Handle<OptionletVolatilityStructure> none;
    const auto optionlet = [&](RateAveraging::Type averaging, const Handle<OptionletVolatilityStructure>& v,
                               bool effective, bool daily, const Handle<YieldTermStructure>& c) {
        const auto eonia = ext::make_shared<Eonia>(c);
        OvernightIndexedCoupon coupon(Date(18, December, 2015), 100.0, Date(16, October, 2015),
                                      Date(16, December, 2015), eonia, 1.0, 0.0, Date(), Date(), DayCounter(), false,
                                      averaging);
        const auto rate = [&](auto&& p) {
            // the coupon has a curve while the pricer takes it
            p.initialize(coupon);
            p.capletRate(0.02, daily);
        };
        if (averaging == RateAveraging::Compound)
            rate(BlackCompoundingOvernightIndexedCouponPricer(v, effective));
        else
            rate(BlackAveragingOvernightIndexedCouponPricer(v, effective));
    };
    for (const auto averaging : {RateAveraging::Compound, RateAveraging::Simple}) {
        const std::string name = averaging == RateAveraging::Compound ? "compounded " : "averaged ";
        refused(name + "caplet without volatility", [&] { optionlet(averaging, none, false, false, curve); });
        refused(name + "daily caplet without volatility", [&] { optionlet(averaging, none, false, true, curve); });
        refused(name + "daily caplet of an effective volatility",
                [&] { optionlet(averaging, vol, true, true, curve); });
        refused(name + "caplet", [&] { optionlet(averaging, vol, false, true, curve); });
    }
    out.write();
    return 0;
}
