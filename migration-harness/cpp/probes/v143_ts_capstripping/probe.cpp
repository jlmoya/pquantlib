// migration-harness/cpp/probes/v143_ts_capstripping/probe.cpp
//
// Pins the caps that OptionletStripper1 and OptionletStripper2 strip.
//
// Those of an Ibor index leave out the first optionlet because its rate is
// already set. Here the curve is steep and starts below the lowest strike, so
// that optionlet would be in the money and would change every price. Those of an
// overnight index have compounded coupons from the reference date of the
// surface on, the first one included.
//
// With a quote, the clock of the cap engine starts at the evaluation date for an
// Ibor index and at the date of the surface for an overnight one; with two
// settlement days they differ. The volatility type, the displacement and the
// payment lag of the first stripper are those of the second one.
//
// Emits JSON on stdout; stored as references/v143/ts/capstripping.json.

#include <functional>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/math/matrix.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolcurve.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolsurface.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper1.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper2.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

const std::vector<Rate> kStrikes = {0.02, 0.035, 0.05};

template <class V>
std::string row(const V& v) {
    std::ostringstream out;
    out << std::setprecision(17) << "[";
    for (Size i = 0; i < v.size(); ++i)
        out << (i ? ", " : "") << v[i];
    out << "]";
    return out.str();
}

std::string matrix(const Matrix& m) {
    std::string out = "[";
    for (Size i = 0; i < m.rows(); ++i)
        out += (i ? ", " : "") + row(std::vector<Real>(m.row_begin(i), m.row_end(i)));
    return out + "]";
}

std::string rows(Size n, const std::function<std::vector<Real>(Size)>& f) {
    std::string out = "[";
    for (Size i = 0; i < n; ++i)
        out += (i ? ", " : "") + row(f(i));
    return out + "]";
}

std::string tenorRow(const std::vector<Period>& v) {
    std::ostringstream out;
    out << "[";
    for (Size i = 0; i < v.size(); ++i)
        out << (i ? ", " : "") << "\"" << v[i] << "\"";
    out << "]";
    return out.str();
}

std::vector<Real> serials(const std::vector<Date>& v) {
    std::vector<Real> result;
    for (const Date& d : v)
        result.push_back(Real(d.serialNumber()));
    return result;
}

void print(const std::string& name, const ext::shared_ptr<OptionletStripper1>& s1,
           const Handle<CapFloorTermVolCurve>& atmCurve) {
    std::cout << "  \"" << name << "\": {\n";
    std::cout << "    \"tenors\": " << tenorRow(s1->optionletFixingTenors()) << ",\n";
    std::cout << "    \"fixing_dates\": " << row(serials(s1->optionletFixingDates())) << ",\n";
    std::cout << "    \"fixing_times\": " << row(s1->optionletFixingTimes()) << ",\n";
    std::cout << "    \"payment_dates\": " << row(serials(s1->optionletPaymentDates())) << ",\n";
    std::cout << "    \"accrual_periods\": " << row(s1->optionletAccrualPeriods()) << ",\n";
    std::cout << "    \"switch_strike\": " << std::setprecision(17) << s1->switchStrike()
              << ",\n";
    std::cout << "    \"atm_optionlet_rates\": " << row(s1->atmOptionletRates()) << ",\n";
    std::cout << "    \"cap_floor_prices\": " << matrix(s1->capFloorPrices()) << ",\n";
    std::cout << "    \"optionlet_prices\": " << matrix(s1->optionletPrices()) << ",\n";
    std::cout << "    \"optionlet_volatilities\": "
              << rows(s1->optionletMaturities(),
                      [&](Size i) { return s1->optionletVolatilities(i); })
              << ",\n";

    const OptionletStripper2 s2(s1, atmCurve);
    std::cout << "    \"stripper2_payment_lag\": " << s2.paymentLag() << ",\n";
    std::cout << "    \"atm_cap_floor_strikes\": " << row(s2.atmCapFloorStrikes()) << ",\n";
    std::cout << "    \"atm_cap_floor_prices\": " << row(s2.atmCapFloorPrices()) << ",\n";
    std::cout << "    \"spreads_vol\": " << row(s2.spreadsVol()) << ",\n";
    std::cout << "    \"stripper2_strikes\": "
              << rows(s2.optionletMaturities(), [&](Size i) { return s2.optionletStrikes(i); })
              << ",\n";
    std::cout << "    \"stripper2_volatilities\": "
              << rows(s2.optionletMaturities(),
                      [&](Size i) { return s2.optionletVolatilities(i); })
              << "\n  },\n";
}

std::string message(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return std::string("\"") + e.what() + "\"";
    }
    return "null";
}

} // namespace

int main() {
    const Date today(15, January, 2024);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Calendar cal = TARGET();

    // continuous zero rates, linear in between
    const std::vector<Date> dates = {today, today + 3 * Months, today + 6 * Months,
                                     today + 1 * Years, today + 2 * Years, today + 3 * Years,
                                     today + 10 * Years};
    const std::vector<Rate> zeros = {0.01, 0.01, 0.015, 0.022, 0.03, 0.035, 0.04};
    Handle<YieldTermStructure> curve(ext::make_shared<ZeroCurve>(dates, zeros, dc));
    auto index = ext::make_shared<Euribor>(3 * Months, curve);

    const std::vector<Period> tenors = {1 * Years, 2 * Years, 3 * Years, 5 * Years};
    Matrix vols(4, 3);
    for (Size i = 0; i < 4; ++i)
        for (Size j = 0; j < 3; ++j)
            vols[i][j] = 0.24 - 0.012 * Real(j);
    Matrix normalVols(4, 3);
    for (Size i = 0; i < 4; ++i)
        for (Size j = 0; j < 3; ++j)
            normalVols[i][j] = 0.0085 + 0.0002 * Real(i) - 0.0003 * Real(j);
    auto overnight = ext::make_shared<Sofr>(curve);
    // the first day is a holiday in New York
    overnight->addFixing(Date(12, January, 2024), 0.0102);
    const std::vector<Period> atmTenors = {1 * Years, 2 * Years, 3 * Years};
    const std::vector<Volatility> atmVols = {0.235, 0.225, 0.215};
    // the first overnight optionlet has no value at the two higher strikes, so
    // that its volatility is zero there and the spread of 3Y has to be positive
    const std::vector<Volatility> overnightAtmVols = {0.235, 0.232, 0.229};
    const std::vector<Volatility> normalAtmVols = {0.0080, 0.0083, 0.0091};

    const auto surfaceOf = [&](Natural days, const std::vector<Period>& t, const Matrix& m) {
        return ext::make_shared<CapFloorTermVolSurface>(days, cal, ModifiedFollowing, t, kStrikes,
                                                        m, dc);
    };
    const auto curveOf = [&](Natural days, const std::vector<Period>& t,
                             const std::vector<Volatility>& v) {
        return Handle<CapFloorTermVolCurve>(
            ext::make_shared<CapFloorTermVolCurve>(days, cal, ModifiedFollowing, t, v, dc));
    };
    const auto stripper = [&](const ext::shared_ptr<CapFloorTermVolSurface>& surface,
                              const ext::shared_ptr<IborIndex>& i, VolatilityType type,
                              Real shift, std::optional<Period> frequency, Natural lag,
                              bool dontThrow = false) {
        return ext::make_shared<OptionletStripper1>(surface, i, Null<Rate>(), 1.0e-6, 100,
                                                    Handle<YieldTermStructure>(), type, shift,
                                                    dontThrow, frequency, lag);
    };

    std::cout << "{\n";
    for (Natural days : {0, 2}) {
        const std::string suffix = "_" + std::to_string(days);
        const auto lognormal = curveOf(days, atmTenors, atmVols);
        const auto lognormalOvernight = curveOf(days, atmTenors, overnightAtmVols);
        const auto normal = curveOf(days, atmTenors, normalAtmVols);
        print("lognormal" + suffix,
              stripper(surfaceOf(days, tenors, vols), index, ShiftedLognormal, 0.0, std::nullopt, 0),
              lognormal);
        print("shifted" + suffix,
              stripper(surfaceOf(days, tenors, vols), index, ShiftedLognormal, 0.01, std::nullopt, 0),
              lognormal);
        print("normal" + suffix,
              stripper(surfaceOf(days, tenors, normalVols), index, Normal, 0.0, std::nullopt, 0),
              normal);
        print("lognormal, paid 3 days later" + suffix,
              stripper(surfaceOf(days, tenors, vols), index, ShiftedLognormal, 0.0, std::nullopt, 3),
              lognormal);
        print("overnight lognormal" + suffix,
              stripper(surfaceOf(days, tenors, vols), overnight, ShiftedLognormal, 0.0, 3 * Months, 0),
              lognormalOvernight);
        print("overnight shifted, paid 2 days later" + suffix,
              stripper(surfaceOf(days, tenors, vols), overnight, ShiftedLognormal, 0.01, 6 * Months, 2),
              lognormalOvernight);
        print("overnight normal, paid 2 days later" + suffix,
              stripper(surfaceOf(days, tenors, normalVols), overnight, Normal, 0.0, 3 * Months, 2),
              normal);
        // four months hold one Ibor coupon besides the first one, which fixes
        // before the first optionlet
        print("front stub" + suffix,
              stripper(surfaceOf(days, tenors, vols), index, ShiftedLognormal, 0.0, std::nullopt, 0),
              curveOf(days, {4 * Months, 1 * Years, 18 * Months}, {0.22, 0.23, 0.225}));
    }

    const auto ibor = [&] {
        return stripper(surfaceOf(0, tenors, vols), index, ShiftedLognormal, 0.0, std::nullopt, 0);
    };
    const auto calculate = [&](const ext::shared_ptr<OptionletStripper1>& s1,
                               const Handle<CapFloorTermVolCurve>& atmCurve) {
        return message([&] { OptionletStripper2(s1, atmCurve).spreadsVol(); });
    };
    std::cout << "  \"messages\": {\n";
    std::cout << "    \"no optionlet\": "
              << calculate(ibor(), curveOf(0, {3 * Months, 1 * Years}, {0.2, 0.2})) << ",\n";
    Matrix two(2, 3, 0.2);
    std::cout << "    \"one optionlet\": "
              << calculate(stripper(surfaceOf(0, {6 * Months, 8 * Months}, two), index,
                                    ShiftedLognormal, 0.0, std::nullopt, 0),
                           curveOf(0, {4 * Months, 6 * Months}, {0.2, 0.2}))
              << ",\n";
    std::cout << "    \"overnight cap longer than the surface\": "
              << calculate(stripper(surfaceOf(0, tenors, vols), overnight, ShiftedLognormal, 0.0,
                                    3 * Months, 0),
                           curveOf(0, {1 * Years, 7 * Years}, {0.2, 0.2}))
              << ",\n";
    std::cout << "    \"Ibor cap longer than the surface\": "
              << calculate(ibor(), curveOf(0, {1 * Years, 7 * Years}, {0.2, 0.2})) << ",\n";
    std::cout << "    \"too high\": "
              << calculate(ibor(), curveOf(0, {1 * Years, 2 * Years}, {0.24, 0.45})) << ",\n";
    Matrix rising(4, 3);
    for (Size i = 0; i < 4; ++i)
        for (Size j = 0; j < 3; ++j)
            rising[i][j] = 0.10 + 0.08 * Real(i);
    std::cout << "    \"too low\": "
              << calculate(stripper(surfaceOf(0, tenors, rising), index, ShiftedLognormal, 0.0,
                                    std::nullopt, 0),
                           curveOf(0, {1 * Years, 3 * Years}, {0.1, 0.01}))
              << ",\n";
    std::cout << "    \"zero volatility at the strike\": "
              << calculate(stripper(surfaceOf(0, tenors, vols), overnight, ShiftedLognormal, 0.0,
                                    3 * Months, 0),
                           curveOf(0, atmTenors, atmVols))
              << ",\n";
    Matrix steep(4, 3);
    for (Size i = 0; i < 4; ++i)
        for (Size j = 0; j < 3; ++j)
            steep[i][j] = 0.10 + 0.22 * Real(j);
    std::cout << "    \"negative\": "
              << calculate(stripper(surfaceOf(0, tenors, steep), index, ShiftedLognormal, 0.0,
                                    std::nullopt, 0, true),
                           curveOf(0, {4 * Months, 1 * Years}, {0.1, 0.1}))
              << ",\n";
    std::cout << "    \"overnight, surface too short\": "
              << message([&] {
                     stripper(surfaceOf(0, {3 * Months, 5 * Months}, two), overnight,
                              ShiftedLognormal, 0.0, 6 * Months, 0);
                 })
              << ",\n";
    std::cout << "    \"overnight, one period\": "
              << message([&] {
                     stripper(surfaceOf(0, {3 * Months, 6 * Months}, two), overnight,
                              ShiftedLognormal, 0.0, 6 * Months, 0)
                         ->optionletFixingDates();
                 })
              << "\n  }\n}\n";
    return 0;
}
