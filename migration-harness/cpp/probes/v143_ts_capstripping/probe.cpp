// migration-harness/cpp/probes/v143_ts_capstripping/probe.cpp
//
// Pins the caps that OptionletStripper1 and OptionletStripper2 strip.
//
// Both build them with MakeCapFloor, which leaves out the first optionlet
// because its rate is already set. Here the curve is steep and starts below
// the lowest strike, so that optionlet would be in the money and would change
// every price. OptionletStripper2 prices with BlackCapFloorEngine, whose clock
// starts at the evaluation date for the at-the-money volatility and at the
// date of the adapter for the stripped ones; with two settlement days they
// differ.
//
// Emits JSON on stdout; stored as references/v143/ts/capstripping.json.

#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/indexes/ibor/euribor.hpp>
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
    const Matrix normalVols(4, 3, 0.008);
    const std::vector<Period> atmTenors = {1 * Years, 2 * Years, 3 * Years};
    const std::vector<Volatility> atmVols = {0.235, 0.225, 0.215};

    const auto surface = [&](Natural days, const Matrix& m) {
        return ext::make_shared<CapFloorTermVolSurface>(days, cal, ModifiedFollowing, tenors,
                                                        kStrikes, m, dc);
    };
    const auto atmCurve = [&](Natural days) {
        return Handle<CapFloorTermVolCurve>(ext::make_shared<CapFloorTermVolCurve>(
            days, cal, ModifiedFollowing, atmTenors, atmVols, dc));
    };

    std::cout << "{\n";
    for (Natural days : {0, 2}) {
        for (Real shift : {0.0, 0.01}) {
            const auto s1 = ext::make_shared<OptionletStripper1>(
                surface(days, vols), index, Null<Rate>(), 1.0e-6, 100,
                Handle<YieldTermStructure>(), ShiftedLognormal, shift);
            std::cout << "  \"" << (shift == 0.0 ? "lognormal" : "shifted") << "_" << days
                      << "\": {\n";
            std::cout << "    \"switch_strike\": " << std::setprecision(17) << s1->switchStrike()
                      << ",\n";
            std::cout << "    \"atm_optionlet_rates\": " << row(s1->atmOptionletRates()) << ",\n";
            std::cout << "    \"cap_floor_prices\": " << matrix(s1->capFloorPrices()) << ",\n";
            std::cout << "    \"optionlet_prices\": " << matrix(s1->optionletPrices()) << ",\n";
            std::cout << "    \"optionlet_volatilities\": "
                      << rows(s1->optionletMaturities(),
                              [&](Size i) { return s1->optionletVolatilities(i); })
                      << ",\n";

            const OptionletStripper2 s2(s1, atmCurve(days));
            std::cout << "    \"atm_cap_floor_strikes\": " << row(s2.atmCapFloorStrikes())
                      << ",\n";
            std::cout << "    \"atm_cap_floor_prices\": " << row(s2.atmCapFloorPrices()) << ",\n";
            std::cout << "    \"spreads_vol\": " << row(s2.spreadsVol()) << ",\n";
            std::cout << "    \"stripper2_strikes\": "
                      << rows(s2.optionletMaturities(),
                              [&](Size i) { return s2.optionletStrikes(i); })
                      << ",\n";
            std::cout << "    \"stripper2_volatilities\": "
                      << rows(s2.optionletMaturities(),
                              [&](Size i) { return s2.optionletVolatilities(i); })
                      << "\n  },\n";
        }
    }
    // OptionletStripper2 always uses the lognormal engine
    std::cout << "  \"stripper2_on_normal_volatilities\": ";
    try {
        const auto s1 = ext::make_shared<OptionletStripper1>(
            surface(0, normalVols), index, Null<Rate>(), 1.0e-6, 100,
            Handle<YieldTermStructure>(), Normal);
        const OptionletStripper2 s2(s1, atmCurve(0));
        s2.atmCapFloorStrikes();
        std::cout << "\"ok\"";
    } catch (const std::exception& e) {
        std::cout << "\"" << e.what() << "\"";
    }
    std::cout << "\n}\n";
    return 0;
}
