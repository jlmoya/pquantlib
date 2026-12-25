// migration-harness/cpp/probes/v143_cf_overnightcapfloor/probe.cpp
//
// Pins CappedFlooredOvernightIndexedCoupon (overnightindexedcoupon.cpp) and the
// Black pricers behind it when the coupon uses the fixing conventions that
// change the optionlet:
//   * a cap on the daily rate or on the rate of the whole period, which take
//     different effective strikes;
//   * a spread that compounds daily, which belongs to the rate being capped;
//   * lockout, where the daily formula freezes the forward rate;
//   * negative gearing, which swaps cap and floor for the period rate only;
//   * coupons that are fixed in full, in part, or not at all.
// v143_cf_blackovernight covers the plain coupon.
//
// The coupon owns a pricer of its own next to the underlying's: setPricer
// changes the first only, setCouponPricer both. That is why a coupon without
// its own pricer has no rate.
//
// Emits JSON on stdout; stored as references/v143/cf/overnightcapfloor.json.

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/cashflows/blackovernightindexedcouponpricer.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/cashflows/overnightindexedcouponpricer.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

    const Date kToday(23, November, 2021);
    const auto kCompound = RateAveraging::Compound;
    const auto kSimple = RateAveraging::Simple;

    struct Case {
        std::string key;
        Date start, end;
        Real curveRate;
        Real cap = Null<Real>(), floor = Null<Real>();
        bool naked = false;
        bool daily = false;
        bool normalVol = false;
        Natural lookback = Null<Natural>();
        Natural lockout = 0;
        bool shift = false;
        RateAveraging::Type averaging = kCompound;
        Real gearing = 1.0;
        Spread spread = 0.0;
        bool compoundSpread = false;
        bool legPricer = false; // setCouponPricer: one pricer for both coupons
    };

    bool firstEmitted = false;

    std::string str(Real x) {
        if (x == Null<Real>())
            return "null";
        std::ostringstream out;
        out << std::setprecision(17) << x;
        return out.str();
    }
    std::string str(bool x) { return x ? "true" : "false"; }

    ext::shared_ptr<OvernightIndexedCoupon> makeUnderlying(const Case& c) {
        Handle<YieldTermStructure> h(ext::make_shared<FlatForward>(kToday, c.curveRate, Actual360(),
                                                                   Continuous, Annual));
        return ext::make_shared<OvernightIndexedCoupon>(
            c.end, 1000000.0, c.start, c.end, ext::make_shared<Sofr>(h), c.gearing, c.spread, Date(),
            Date(), DayCounter(), false, c.averaging, c.lookback, c.lockout, c.shift,
            c.compoundSpread);
    }

    ext::shared_ptr<CappedFlooredOvernightIndexedCoupon> makeCoupon(const Case& c) {
        return ext::make_shared<CappedFlooredOvernightIndexedCoupon>(makeUnderlying(c), c.cap,
                                                                     c.floor, c.naked, c.daily);
    }

    ext::shared_ptr<OvernightIndexedCouponPricer> makePricer(const Case& c) {
        Handle<OptionletVolatilityStructure> vol(ext::make_shared<ConstantOptionletVolatility>(
            kToday, NullCalendar(), Following, c.normalVol ? 0.0020 : 0.30, Actual365Fixed(),
            c.normalVol ? Normal : ShiftedLognormal, c.normalVol ? 0.0 : 0.01));
        if (c.averaging == kSimple)
            return ext::make_shared<BlackAveragingOvernightIndexedCouponPricer>(vol);
        return ext::make_shared<BlackCompoundingOvernightIndexedCouponPricer>(vol);
    }

    void emitInputs(const Case& c) {
        std::cout << (firstEmitted ? ",\n" : "") << "  \"" << c.key << "\": {\n";
        firstEmitted = true;
        std::cout << "    \"inputs\": {\"start\": " << c.start.serialNumber()
                  << ", \"end\": " << c.end.serialNumber() << ", \"curve_rate\": " << str(c.curveRate)
                  << ",\n      \"cap\": " << str(c.cap) << ", \"floor\": " << str(c.floor)
                  << ", \"naked\": " << str(c.naked) << ", \"daily\": " << str(c.daily)
                  << ", \"normal_vol\": " << str(c.normalVol) << ",\n      \"lookback\": "
                  << (c.lookback == Null<Natural>() ? "null" : std::to_string(c.lookback))
                  << ", \"lockout\": " << c.lockout << ", \"shift\": " << str(c.shift)
                  << ", \"simple\": " << str(c.averaging == kSimple)
                  << ",\n      \"gearing\": " << str(c.gearing) << ", \"spread\": " << str(c.spread)
                  << ", \"compound_spread\": " << str(c.compoundSpread)
                  << ", \"leg_pricer\": " << str(c.legPricer) << "}";
    }

    void emit(const Case& c) {
        auto coupon = makeCoupon(c);
        if (c.legPricer)
            setCouponPricer({coupon}, makePricer(c));
        else
            coupon->setPricer(makePricer(c));
        emitInputs(c);
        std::cout << ",\n    \"is_capped\": " << str(coupon->isCapped())
                  << ", \"is_floored\": " << str(coupon->isFloored())
                  << ",\n    \"cap\": " << str(coupon->cap())
                  << ", \"floor\": " << str(coupon->floor())
                  << ",\n    \"effective_cap\": " << str(coupon->effectiveCap())
                  << ", \"effective_floor\": " << str(coupon->effectiveFloor())
                  << ",\n    \"underlying_rate\": " << str(coupon->underlying()->rate())
                  << ", \"rate\": " << str(coupon->rate())
                  << ", \"amount\": " << str(coupon->amount())
                  << ",\n    \"effective_caplet_volatility\": "
                  << str(coupon->effectiveCapletVolatility())
                  << ", \"effective_floorlet_volatility\": "
                  << str(coupon->effectiveFloorletVolatility())
                  << ",\n    \"accrual_date\": " << (c.start + 20).serialNumber()
                  << ", \"accrued\": " << str(coupon->accruedAmount(c.start + 20)) << "\n  }";
    }

    template <class F>
    void emitError(const std::string& key, F f) {
        std::string message;
        try {
            f();
        } catch (std::exception& e) {
            message = e.what();
        }
        QL_REQUIRE(!message.empty(), "probe: " << key << " was expected to fail");
        std::cout << ",\n  \"" << key << "\": {\"error\": \"" << message << "\"}";
    }

    // Cap only, floor only and both, on the period rate and on the daily rate.
    void emitStrikes(const Case& base, Rate cap, Rate floor) {
        for (bool daily : {false, true}) {
            const std::string kind = daily ? "_daily" : "_period";
            Case c = base;
            c.daily = daily;
            c.key = base.key + kind + "_cap";
            c.cap = cap;
            emit(c);
            c.key = base.key + kind + "_collar";
            c.floor = floor;
            emit(c);
            c.key = base.key + kind + "_floor";
            c.cap = Null<Real>();
            emit(c);
        }
    }

} // namespace

int main() {
    Settings::instance().evaluationDate() = kToday;

    std::cout << "{\n  \"fixings\": [";
    {
        Sofr sofr;
        Size i = 0;
        for (Date d(1, October, 2021); d < kToday; ++d)
            if (sofr.fixingCalendar().isBusinessDay(d)) {
                const Rate r = 0.0100 + 0.0010 * Real((5 * i) % 7);
                sofr.addFixing(d, r);
                std::cout << (i++ == 0 ? "" : ", ") << "[" << d.serialNumber() << ", " << str(r) << "]";
            }
    }
    std::cout << "]";
    firstEmitted = true;

    Case fixed;
    fixed.key = "fixed";
    fixed.start = Date(12, October, 2021);
    fixed.end = Date(12, November, 2021);
    fixed.curveRate = 0.0130;

    Case current;
    current.key = "current";
    current.start = Date(10, November, 2021);
    current.end = Date(11, February, 2022);
    current.curveRate = 0.0130;

    Case future;
    future.key = "future";
    future.start = Date(10, January, 2022);
    future.end = Date(11, April, 2022);
    future.curveRate = 0.0130;

    for (const Case& window : {fixed, current, future}) {
        Case c = window;
        emitStrikes(c, 0.0135, 0.0125);

        c.key = window.key + "_spread_added";
        c.spread = 0.0020;
        emitStrikes(c, 0.0155, 0.0145);
        c.key = window.key + "_spread_compounded";
        c.compoundSpread = true;
        emitStrikes(c, 0.0155, 0.0145);

        c = window;
        c.key += "_lockout3";
        c.lockout = 3;
        emitStrikes(c, 0.0135, 0.0125);
        c.key = window.key + "_lookback2_shift_lockout2";
        c.lookback = 2;
        c.lockout = 2;
        c.shift = true;
        emitStrikes(c, 0.0135, 0.0125);

        c = window;
        c.key += "_simple";
        c.averaging = kSimple;
        emitStrikes(c, 0.0135, 0.0125);

        c = window;
        c.key += "_geared";
        c.gearing = -1.5;
        c.spread = 0.0400;
        emitStrikes(c, 0.0210, 0.0200);
    }
    {
        Case c = current;
        c.key = "naked_cap";
        c.naked = true;
        c.cap = 0.0135;
        emit(c);
        c.key = "naked_collar";
        c.floor = 0.0125;
        emit(c);
        c.key = "naked_daily_floor";
        c.cap = Null<Real>();
        c.daily = true;
        emit(c);
        // Asking the underlying for its effective spread resets the shared
        // pricer, and with it the floorlet volatility just recorded.
        c.key = "shared_pricer_spread_compounded_collar";
        c.naked = false;
        c.daily = false;
        c.cap = 0.0155;
        c.floor = 0.0145;
        c.spread = 0.0020;
        c.compoundSpread = true;
        c.legPricer = true;
        emit(c);
        c = current;
        c.floor = 0.0125;
        c.key = "normal_vol_collar";
        c.naked = false;
        c.daily = false;
        c.normalVol = true;
        c.cap = 0.0135;
        emit(c);
        c.key = "normal_vol_daily_collar";
        c.daily = true;
        emit(c);
        c.key = "neither";
        c.cap = c.floor = Null<Real>();
        emit(c);
        // With a negative gearing only the period cap escapes the order check.
        c.key = "geared_cap_below_floor";
        c.daily = false;
        c.normalVol = false;
        c.gearing = -1.0;
        c.spread = 0.0400;
        c.cap = 0.0260;
        c.floor = 0.0280;
        emit(c);
    }

    // What C++ rejects.
    Case c = current;
    c.cap = 0.0125;
    c.floor = 0.0135;
    emitError("error_cap_below_floor", [&] { makeCoupon(c); });
    c.gearing = -1.0;
    c.daily = true;
    emitError("error_geared_daily_cap_below_floor", [&] { makeCoupon(c); });
    c = current;
    c.cap = 0.0135;
    c.compoundSpread = true;
    c.gearing = 1.5;
    emitError("error_geared_compounded_spread", [&] { makeCoupon(c); });
    c = current;
    c.cap = 0.0135;
    emitError("error_no_pricer", [&] { makeCoupon(c)->rate(); });
    const auto ibor = ext::make_shared<BlackIborCouponPricer>();
    const auto compounding = ext::make_shared<CompoundingOvernightIndexedCouponPricer>();
    const auto averaging = ext::make_shared<ArithmeticAveragedOvernightIndexedCouponPricer>();
    emitError("error_ibor_pricer", [&] { makeCoupon(c)->setPricer(ibor); });
    emitError("error_leg_ibor_pricer_capped", [&] { setCouponPricer({makeCoupon(c)}, ibor); });
    emitError("error_leg_averaging_pricer_capped",
              [&] { setCouponPricer({makeCoupon(c)}, averaging); });
    emitError("error_leg_averaging_pricer", [&] { setCouponPricer({makeUnderlying(c)}, averaging); });
    emitError("error_leg_ibor_pricer", [&] { setCouponPricer({makeUnderlying(c)}, ibor); });
    c.averaging = kSimple;
    emitError("error_leg_compounding_pricer_capped",
              [&] { setCouponPricer({makeCoupon(c)}, compounding); });
    emitError("error_leg_compounding_pricer",
              [&] { setCouponPricer({makeUnderlying(c)}, compounding); });

    std::cout << "\n}\n";
    return 0;
}
