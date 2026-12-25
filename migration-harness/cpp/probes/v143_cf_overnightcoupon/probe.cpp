// migration-harness/cpp/probes/v143_cf_overnightcoupon/probe.cpp
//
// Pins OvernightIndexedCoupon and its two default pricers
// (overnightindexedcoupon.cpp, overnightindexedcouponpricer.cpp).
//
// The four conventions a daily rate can be observed under all move different
// dates, so each case prints the whole schedule and not only the rate:
//   * lookback moves the fixing dates; without observation shift the interest
//     dates stay, with it the day-count weights move too;
//   * lockout freezes the last fixing dates;
//   * telescopic value dates drop the middle of the schedule and depend on
//     the evaluation date;
//   * an index with a fixing delay of its own makes the difference between
//     "no lookback given" (use the index's) and "lookback of zero".
//
// Every case carries its own inputs, so the port's test builds the coupon from
// the JSON and the two sides cannot drift apart.
//
// Emits JSON on stdout; stored as references/v143/cf/overnightcoupon.json.

#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/cashflows/overnightindexedcouponpricer.hpp>
#include <ql/currencies/america.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/discountcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

    const Natural kNoLookback = Null<Natural>();
    const auto kCompound = RateAveraging::Compound;
    const auto kSimple = RateAveraging::Simple;

    // Convexity-adjusting pricer for the arithmetic average: mrs, vol, byApprox.
    struct TakadaPricer {
        Real meanReversion, volatility;
        bool byApprox;
    };

    struct Case {
        std::string key;
        Date eval, start, end;
        std::string index = "sofr";
        Real curveRate = Null<Real>(); // flat, Act/360, continuous
        Natural lookback = kNoLookback;
        Natural lockout = 0;
        bool shift = false;
        bool telescopic = false;
        RateAveraging::Type averaging = kCompound;
        Real gearing = 1.0;
        Spread spread = 0.0;
        bool compoundSpread = false;
        Date payment = Date();
        Date rateStart = Date(), rateEnd = Date();
        Date exCoupon = Date();
        bool act365 = false; // coupon day counter; the index's own otherwise
        ext::optional<Integer> rounding = ext::nullopt;
        ext::optional<TakadaPricer> pricer = ext::nullopt;
        std::vector<Date> accrualDates = {};
        Date curveEnd = Date(); // a curve that stops here, no extrapolation
    };

    std::map<std::string, std::vector<std::pair<Date, Rate>>> fixings;
    bool firstEmitted = false;

    // NaN and Infinity are spelled the way Python's json module reads them.
    std::string str(Real x) {
        if (std::isnan(x))
            return "NaN";
        if (std::isinf(x))
            return x > 0.0 ? "Infinity" : "-Infinity";
        std::ostringstream out;
        out << std::setprecision(17) << x;
        return out.str();
    }
    std::string str(bool x) { return x ? "true" : "false"; }
    std::string str(const Date& d) {
        return d == Date() ? "null" : std::to_string(d.serialNumber());
    }
    template <class T>
    std::string str(const std::vector<T>& xs) {
        std::string s = "[";
        for (Size i = 0; i < xs.size(); ++i)
            s += (i == 0 ? "" : ", ") + str(xs[i]);
        return s + "]";
    }

    ext::shared_ptr<OvernightIndex> makeIndex(const Case& c) {
        Handle<YieldTermStructure> h;
        if (c.curveEnd != Date())
            h = Handle<YieldTermStructure>(ext::make_shared<DiscountCurve>(
                std::vector<Date>{c.eval, c.curveEnd}, std::vector<DiscountFactor>{1.0, 0.99},
                Actual360()));
        else if (c.curveRate != Null<Real>())
            h = Handle<YieldTermStructure>(ext::make_shared<FlatForward>(
                c.eval, c.curveRate, Actual360(), Continuous, Annual));
        if (c.index == "estr")
            return ext::make_shared<Estr>(h);
        if (c.index == "sofr")
            return ext::make_shared<Sofr>(h);
        // Same calendar as SOFR. "delayed" publishes one day before its value
        // date; "fixedtoday" has the evaluation date's fixing as well.
        return ext::make_shared<OvernightIndex>(c.index, c.index == "delayed" ? 1 : 0,
                                                USDCurrency(),
                                                UnitedStates(UnitedStates::SOFR), Actual360(), h);
    }

    ext::shared_ptr<OvernightIndexedCoupon> makeCoupon(const Case& c) {
        return ext::make_shared<OvernightIndexedCoupon>(
            c.payment == Date() ? c.end : c.payment, 1000000.0, c.start, c.end, makeIndex(c),
            c.gearing, c.spread, Date(), Date(), c.act365 ? DayCounter(Actual365Fixed()) : DayCounter(),
            c.telescopic, c.averaging, c.lookback, c.lockout, c.shift, c.compoundSpread, c.rateStart,
            c.rateEnd, c.exCoupon, c.rounding);
    }

    void emitInputs(const Case& c) {
        if (firstEmitted)
            std::cout << ",\n";
        firstEmitted = true;
        std::cout << "  \"" << c.key << "\": {\n"
                  << "    \"inputs\": {\n"
                  << "      \"eval\": " << str(c.eval) << ", \"start\": " << str(c.start)
                  << ", \"end\": " << str(c.end) << ",\n"
                  << "      \"payment\": " << str(c.payment == Date() ? c.end : c.payment)
                  << ", \"index\": \"" << c.index << "\",\n"
                  << "      \"curve_rate\": "
                  << (c.curveRate == Null<Real>() ? "null" : str(c.curveRate))
                  << ", \"curve_end\": " << str(c.curveEnd) << ",\n"
                  << "      \"lookback\": "
                  << (c.lookback == kNoLookback ? "null" : std::to_string(c.lookback))
                  << ", \"lockout\": " << c.lockout << ", \"shift\": " << str(c.shift)
                  << ", \"telescopic\": " << str(c.telescopic) << ",\n"
                  << "      \"simple\": " << str(c.averaging == kSimple)
                  << ", \"gearing\": " << str(c.gearing) << ", \"spread\": " << str(c.spread)
                  << ", \"compound_spread\": " << str(c.compoundSpread) << ",\n"
                  << "      \"rate_start\": " << str(c.rateStart)
                  << ", \"rate_end\": " << str(c.rateEnd) << ", \"ex_coupon\": " << str(c.exCoupon)
                  << ", \"act365\": " << str(c.act365) << ",\n"
                  << "      \"rounding\": "
                  << (c.rounding.has_value() ? std::to_string(*c.rounding) : "null")
                  << ", \"pricer\": ";
        if (c.pricer.has_value())
            std::cout << "[" << str(c.pricer->meanReversion) << ", " << str(c.pricer->volatility)
                      << ", " << str(c.pricer->byApprox) << "]";
        else
            std::cout << "null";
        std::cout << "\n    }";
    }

    void emit(const Case& c) {
        Settings::instance().evaluationDate() = c.eval;
        auto coupon = makeCoupon(c);
        if (c.pricer.has_value())
            coupon->setPricer(ext::make_shared<ArithmeticAveragedOvernightIndexedCouponPricer>(
                c.pricer->meanReversion, c.pricer->volatility, c.pricer->byApprox));

        emitInputs(c);
        std::cout << ",\n    \"fixing_days\": " << coupon->fixingDays()
                  << ",\n    \"lockout_days\": " << coupon->lockoutDays()
                  << ",\n    \"apply_observation_shift\": " << str(coupon->applyObservationShift())
                  << ",\n    \"can_apply_telescopic_formula\": "
                  << str(coupon->canApplyTelescopicFormula())
                  << ",\n    \"fixing_date\": " << str(coupon->fixingDate())
                  << ",\n    \"value_dates\": " << str(coupon->valueDates())
                  << ",\n    \"fixing_dates\": " << str(coupon->fixingDates())
                  << ",\n    \"interest_dates\": " << str(coupon->interestDates())
                  << ",\n    \"dt\": " << str(coupon->dt())
                  << ",\n    \"rate\": " << str(coupon->rate())
                  << ",\n    \"amount\": " << str(coupon->amount())
                  << ",\n    \"effective_spread\": " << str(coupon->effectiveSpread());
        if (c.averaging == kCompound)
            std::cout << ",\n    \"effective_index_fixing\": "
                      << str(coupon->effectiveIndexFixing());
        std::cout << ",\n    \"accrued\": [";
        for (Size i = 0; i < c.accrualDates.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << "[" << str(c.accrualDates[i]) << ", "
                      << str(coupon->accruedAmount(c.accrualDates[i])) << "]";
        std::cout << "]\n  }";
    }

    // Cases C++ rejects, either in the constructor or when the rate is asked for.
    void emitError(const Case& c) {
        Settings::instance().evaluationDate() = c.eval;
        emitInputs(c);
        std::string where = "constructor", message;
        try {
            auto coupon = makeCoupon(c);
            where = "rate";
            coupon->rate();
            QL_FAIL("probe: case " << c.key << " was expected to fail");
        } catch (std::exception& e) {
            message = e.what();
        }
        std::cout << ",\n    \"error_in\": \"" << where << "\",\n    \"error\": \"" << message
                  << "\"\n  }";
    }

    void addFixings() {
        const Calendar cal = UnitedStates(UnitedStates::SOFR);
        // 2019 and 2021 windows, a level that moves every day; 24 November
        // 2021 onwards is missing on purpose, as is everything in between.
        std::vector<std::pair<Date, Rate>> xs;
        Size i = 0;
        for (Date d(17, June, 2019); d <= Date(5, August, 2019); ++d)
            if (cal.isBusinessDay(d))
                xs.emplace_back(d, 0.0237 + 0.0001 * Real((7 * i++) % 19));
        for (Date d(11, October, 2021); d < Date(23, November, 2021); ++d)
            if (cal.isBusinessDay(d))
                xs.emplace_back(d, 0.0008 + 0.0001 * Real((5 * i++) % 7));
        fixings["sofr"] = xs;
        fixings["delayed"] = xs;
        fixings["fixedtoday"] = xs;
        fixings["fixedtoday"].emplace_back(Date(23, November, 2021), 0.0007);

        for (auto& [name, series] : fixings) {
            Case c;
            c.index = name;
            auto index = makeIndex(c);
            for (auto& [d, r] : series)
                index->addFixing(d, r);
        }
        std::cout << "  \"fixings\": {";
        bool first = true;
        for (auto& [name, series] : fixings) {
            std::cout << (first ? "\n" : ",\n") << "    \"" << name << "\": [";
            first = false;
            for (Size j = 0; j < series.size(); ++j)
                std::cout << (j == 0 ? "" : ", ") << "[" << str(series[j].first) << ", "
                          << str(series[j].second) << "]";
            std::cout << "]";
        }
        std::cout << "\n  }";
        firstEmitted = true;
    }

    // One window under every convention. `suffix` cases share the inputs of
    // `base`, so a difference between two of them is the convention's doing.
    void emitConventions(const Case& base) {
        auto with = [&](const std::string& suffix, Natural lookback, Natural lockout, bool shift,
                        bool telescopic) {
            Case c = base;
            c.key += suffix;
            c.lookback = lookback;
            c.lockout = lockout;
            c.shift = shift;
            c.telescopic = telescopic;
            emit(c);
        };
        with("", kNoLookback, 0, false, false);
        with("_telescopic", kNoLookback, 0, false, true);
        with("_lookback0", 0, 0, false, false);
        with("_lookback2", 2, 0, false, false);
        with("_lookback5_shift", 5, 0, true, false);
        with("_lookback5_shift_telescopic", 5, 0, true, true);
        with("_lockout3", kNoLookback, 3, false, false);
        with("_lockout3_telescopic", kNoLookback, 3, false, true);
        with("_lookback2_lockout2", 2, 2, false, false);
        with("_lookback5_lockout3_shift", 5, 3, true, false);
        with("_lookback5_lockout3_shift_telescopic", 5, 3, true, true);
        // No lookback given, yet a shift: C++ keeps the index's fixing dates
        // but weighs the fixings by the value dates.
        with("_shift_only", kNoLookback, 0, true, false);
        with("_lookback0_shift", 0, 0, true, false);
    }

} // namespace

int main() {
    std::cout << "{\n";
    addFixings();

    const Date today(23, November, 2021);

    // Fixed in full. Starts on a Saturday, so the first fixing belongs to the
    // Friday before and accrues from the start date only.
    {
        Case c;
        c.key = "past";
        c.eval = today;
        c.start = Date(29, June, 2019);
        c.end = Date(31, July, 2019);
        c.accrualDates = {Date(28, June, 2019), Date(29, June, 2019), Date(30, June, 2019),
                          Date(4, July, 2019),  Date(16, July, 2019), Date(30, July, 2019),
                          Date(31, July, 2019), Date(1, August, 2019)};
        emitConventions(c);
    }

    // Partly fixed: today's own fixing is not in yet, and is forecast.
    {
        Case c;
        c.key = "current";
        c.eval = today;
        c.start = Date(10, November, 2021);
        c.end = Date(11, February, 2022);
        c.payment = Date(15, February, 2022);
        c.curveRate = 0.0010;
        c.accrualDates = {Date(12, November, 2021), Date(23, November, 2021),
                          Date(24, November, 2021), Date(28, November, 2021),
                          Date(8, February, 2022),  Date(10, February, 2022),
                          Date(11, February, 2022), Date(14, February, 2022),
                          Date(16, February, 2022)};
        emitConventions(c);

        c.key = "current_spread_added";
        c.spread = 0.0025;
        c.gearing = 1.5;
        c.lookback = 2;
        emit(c);
        c.key = "current_spread_compounded";
        c.compoundSpread = true;
        emit(c);
        c.key = "current_spread_compounded_lockout_shift";
        c.lockout = 2;
        c.shift = true;
        emit(c);
        // The telescopic ratio of discounts leaves the daily spread out.
        c.key = "current_spread_compounded_telescopic";
        c.lookback = kNoLookback;
        c.lockout = 0;
        c.shift = false;
        c.telescopic = true;
        emit(c);
    }

    // The same coupon once today's fixing is in.
    {
        Case c;
        c.key = "today_fixed";
        c.index = "fixedtoday";
        c.eval = today;
        c.start = Date(10, November, 2021);
        c.end = Date(10, December, 2021);
        c.curveRate = 0.0010;
        c.accrualDates = {Date(23, November, 2021), Date(24, November, 2021),
                          Date(1, December, 2021)};
        emit(c);
        c.key = "today_fixed_lookback1";
        c.lookback = 1;
        emit(c);
        c.key = "today_fixed_simple";
        c.lookback = kNoLookback;
        c.averaging = kSimple;
        emit(c);
    }

    // The evaluation date is a Saturday.
    {
        Case c;
        c.key = "today_holiday";
        c.eval = Date(20, November, 2021);
        c.start = Date(10, November, 2021);
        c.end = Date(10, December, 2021);
        c.curveRate = 0.0010;
        c.accrualDates = {Date(20, November, 2021), Date(22, November, 2021)};
        emit(c);
        c.key = "today_holiday_telescopic";
        c.telescopic = true;
        emit(c);
    }

    // Entirely forecast, at a rate high enough for the conventions to matter.
    // Starts on Good Friday 2022, a fixing holiday.
    {
        Case c;
        c.key = "future";
        c.eval = today;
        c.start = Date(15, April, 2022);
        c.end = Date(17, July, 2022);
        c.payment = Date(19, July, 2022);
        c.curveRate = 0.0350;
        c.accrualDates = {Date(16, April, 2022), Date(18, April, 2022), Date(19, April, 2022),
                          Date(29, May, 2022),   Date(14, July, 2022),  Date(17, July, 2022),
                          Date(19, July, 2022)};
        emitConventions(c);

        // An index that fixes one day ahead: no lookback means one day.
        c.index = "delayed";
        c.key = "delayed";
        emit(c);
        c.key = "delayed_telescopic";
        c.telescopic = true;
        emit(c);
        c.telescopic = false;
        c.key = "delayed_lookback0";
        c.lookback = 0;
        emit(c);
        c.key = "delayed_lookback1";
        c.lookback = 1;
        emit(c);
        c.key = "delayed_lookback3";
        c.lookback = 3;
        emit(c);
        c.key = "delayed_lookback3_lockout2_shift";
        c.lockout = 2;
        c.shift = true;
        emit(c);
        c.key = "delayed_simple";
        c.lookback = kNoLookback;
        c.lockout = 0;
        c.shift = false;
        c.averaging = kSimple;
        emit(c);
        c.key = "delayed_simple_telescopic";
        c.telescopic = true;
        emit(c);
    }

    // Long telescopic coupon on another calendar, evaluated on its first day.
    {
        Case c;
        c.key = "estr_telescopic";
        c.index = "estr";
        c.eval = Date(5, February, 2009);
        c.start = Date(9, February, 2009);
        c.end = Date(9, February, 2010);
        c.payment = Date(11, February, 2010);
        c.curveRate = 0.05;
        c.telescopic = true;
        c.accrualDates = {Date(20, February, 2009), Date(9, August, 2009), Date(9, February, 2010)};
        emit(c);
        c.key = "estr_telescopic_lockout5";
        c.lockout = 5;
        emit(c);
        c.key = "estr_telescopic_simple";
        c.lockout = 0;
        c.averaging = kSimple;
        c.accrualDates = {Date(20, February, 2009), Date(9, February, 2010)};
        emit(c);
        // Shorter than the seven-day front stub.
        c.key = "estr_telescopic_short";
        c.averaging = kCompound;
        c.end = Date(13, February, 2009);
        c.payment = Date();
        c.accrualDates = {Date(11, February, 2009)};
        emit(c);
    }

    // The coupon's own day counter is not the index's: the averaging is done
    // on the index's, the payment on the coupon's.
    {
        Case c;
        c.key = "act365";
        c.eval = today;
        c.start = Date(10, November, 2021);
        c.end = Date(10, December, 2021);
        c.curveRate = 0.0010;
        c.act365 = true;
        c.accrualDates = {Date(15, November, 2021), Date(1, December, 2021)};
        emit(c);
        // The arithmetic average divides by the coupon's accrued period instead.
        c.key = "act365_simple";
        c.averaging = kSimple;
        emit(c);
    }

    // Rate observed over a window that is not the accrual window.
    {
        Case c;
        c.key = "in_advance";
        c.eval = today;
        c.start = Date(10, December, 2021);
        c.end = Date(10, January, 2022);
        c.payment = Date(12, January, 2022);
        c.rateStart = Date(10, November, 2021);
        c.rateEnd = Date(10, December, 2021);
        c.curveRate = 0.0010;
        c.accrualDates = {Date(10, December, 2021), Date(11, December, 2021),
                          Date(9, January, 2022), Date(12, January, 2022)};
        emit(c);
        c.key = "in_advance_lookback2_lockout1";
        c.lookback = 2;
        c.lockout = 1;
        emit(c);
        // Only the last days are observed: nothing to average before them, and
        // 0/0 on their first day.
        c.key = "last_days";
        c.lookback = kNoLookback;
        c.lockout = 0;
        c.rateStart = Date(3, January, 2022);
        c.rateEnd = Date(10, January, 2022);
        c.accrualDates = {Date(15, December, 2021), Date(3, January, 2022),
                          Date(4, January, 2022)};
        emit(c);
        c.rateStart = Date(10, November, 2021);
        c.rateEnd = Date(10, December, 2021);
        c.accrualDates = {Date(10, December, 2021), Date(11, December, 2021),
                          Date(9, January, 2022), Date(12, January, 2022)};
        c.key = "in_advance_simple";
        c.lookback = kNoLookback;
        c.lockout = 0;
        c.averaging = kSimple;
        emit(c);
    }

    // Ex-coupon: negative accrual after the ex-coupon date.
    {
        Case c;
        c.key = "ex_coupon";
        c.eval = today;
        c.start = Date(10, November, 2021);
        c.end = Date(10, December, 2021);
        c.payment = Date(14, December, 2021);
        c.exCoupon = Date(3, December, 2021);
        c.curveRate = 0.0010;
        c.accrualDates = {Date(2, December, 2021),  Date(3, December, 2021),
                          Date(9, December, 2021),  Date(10, December, 2021),
                          Date(13, December, 2021), Date(15, December, 2021)};
        emit(c);
        c.key = "ex_coupon_after_accrual_end";
        c.exCoupon = Date(13, December, 2021);
        emit(c);
        // The arithmetic average divides by the accrued period, which is zero
        // at the end of an ex-coupon period: C++ returns an infinite rate.
        c.key = "ex_coupon_simple";
        c.exCoupon = Date(3, December, 2021);
        c.averaging = kSimple;
        c.accrualDates = {Date(2, December, 2021), Date(9, December, 2021)};
        emit(c);
    }

    // Rounding applies to the rate inside amount(), and only there.
    {
        Case c;
        c.eval = today;
        c.start = Date(10, December, 2021);
        c.end = Date(10, January, 2022);
        c.curveRate = 0.0350;
        c.accrualDates = {Date(1, January, 2022)};
        for (Integer precision : {2, 4, 5, 7}) {
            c.key = "rounding" + std::to_string(precision);
            c.rounding = precision;
            emit(c);
        }
        c.key = "rounding4_geared";
        c.rounding = 4;
        c.gearing = -1.25;
        c.spread = 0.00123;
        emit(c);
        c.key = "rounding5_geared_simple";
        c.rounding = 5;
        c.averaging = kSimple;
        emit(c);
    }

    // Arithmetic average: day by day, by Takada's approximation, and with the
    // Hull-White convexity adjustment in both.
    {
        Case c;
        c.key = "simple_past";
        c.eval = today;
        c.start = Date(29, June, 2019);
        c.end = Date(31, July, 2019);
        c.averaging = kSimple;
        c.accrualDates = {Date(30, June, 2019), Date(16, July, 2019), Date(31, July, 2019)};
        emit(c);

        c.key = "simple_current";
        c.start = Date(10, November, 2021);
        c.end = Date(11, February, 2022);
        c.curveRate = 0.0350;
        c.gearing = 1.5;
        c.spread = 0.0025;
        // The day-by-day sum adds whole days, also past the accrual date.
        c.accrualDates = {Date(12, November, 2021), Date(28, November, 2021),
                          Date(11, February, 2022)};
        emit(c);
        c.key = "simple_current_telescopic";
        c.telescopic = true;
        emit(c);
        c.telescopic = false;
        c.key = "simple_current_approx";
        c.pricer = TakadaPricer{0.03, 0.0, true};
        emit(c);
        c.key = "simple_current_convexity";
        c.pricer = TakadaPricer{0.05, 0.20, false};
        emit(c);
        c.key = "simple_current_approx_convexity";
        c.pricer = TakadaPricer{0.05, 0.20, true};
        emit(c);

        c.key = "simple_future_convexity";
        c.start = Date(15, April, 2025);
        c.end = Date(15, October, 2025);
        c.pricer = TakadaPricer{0.02, 0.015, false};
        c.accrualDates = {Date(18, July, 2025)};
        emit(c);
        c.key = "simple_future_approx_convexity";
        c.pricer = TakadaPricer{0.02, 0.015, true};
        emit(c);
    }

    // What C++ rejects.
    {
        Case c;
        c.eval = today;
        c.start = Date(1, July, 2019);
        c.end = Date(31, July, 2019); // 21 fixings
        c.key = "error_telescopic_lookback";
        c.telescopic = true;
        c.lookback = 2;
        emitError(c);
        // A shift helps only an index without a fixing delay of its own.
        c.key = "error_telescopic_shift_delayed_index";
        c.index = "delayed";
        c.shift = true;
        emitError(c);
        c.index = "sofr";
        c.shift = false;
        c.telescopic = false;
        c.lookback = kNoLookback;
        c.key = "error_lockout_all_fixings";
        c.lockout = 21;
        emitError(c);
        c.lockout = 0;
        c.averaging = kSimple;
        c.key = "error_simple_lookback";
        c.lookback = 2;
        emitError(c);
        c.lookback = kNoLookback;
        c.key = "error_simple_lockout";
        c.lockout = 2;
        emitError(c);
        c.lockout = 0;
        c.key = "error_simple_shift";
        c.shift = true;
        emitError(c);
        c.shift = false;
        c.averaging = kCompound;
        c.key = "error_payment_before_end";
        c.payment = Date(30, July, 2019);
        emitError(c);
        c.payment = Date(1, August, 2019);
        c.key = "error_empty_period";
        c.start = c.end;
        emitError(c);
    }
    for (bool simple : {false, true}) {
        const std::string suffix = simple ? "_simple" : "";
        Case c;
        c.averaging = simple ? kSimple : kCompound;
        c.eval = today;
        c.curveRate = 0.0010;
        // 7 and 8 October 2021 have no fixing.
        c.key = "error_missing_fixing" + suffix;
        c.start = Date(7, October, 2021);
        c.end = Date(8, November, 2021);
        emitError(c);
        c.key = "error_no_curve" + suffix;
        c.start = Date(10, November, 2021);
        c.end = Date(10, December, 2021);
        c.curveRate = Null<Real>();
        emitError(c);
    }
    {
        Case c;
        c.key = "error_curve_too_short";
        c.eval = today;
        c.start = Date(10, December, 2021);
        c.end = Date(10, January, 2022);
        c.curveEnd = Date(9, January, 2022);
        emitError(c);
    }

    std::cout << "\n}\n";
    return 0;
}
