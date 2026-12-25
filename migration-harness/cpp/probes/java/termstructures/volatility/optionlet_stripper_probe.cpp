// migration-harness/cpp/probes/termstructures/volatility/optionlet_stripper_probe.cpp
// OptionletStripper1 and 2, optionlet by optionlet, on the market data of test-suite/optionletstripper.cpp.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolcurve.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolsurface.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper1.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper2.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const std::vector<int> discountDates = {
        42124, 42129, 42143, 42221, 42254, 42282, 42313, 42345, 42374, 42405, 42465, 42495, 42587, 42681, 42772,
        42860, 43227, 43956, 44321, 44686, 45051, 45418, 45782, 46147, 46512, 47609, 49436, 51263, 53087, 56739, 60392
    };
    const std::vector<Rate> discountRates = {
        -0.00292, -0.00292, -0.001441, -0.00117, -0.001204, -0.001212, -0.001223, -0.001236, -0.001221, -0.001238,
        -0.001262, -0.00125, -0.001256, -0.001233, -0.00118, -0.001108, -0.000619, 0.000833, 0.001617, 0.002414,
        0.003183, 0.003883, 0.004514, 0.005074, 0.005606, 0.006856, 0.00813, 0.008709, 0.009136, 0.009601, 0.009384
    };
    const std::vector<int> forwardDates = {
        42124, 42313, 42436, 42556, 42618, 42800, 42830, 42860, 43227, 43591, 43956, 44321, 44686, 45051, 45418,
        45782, 46147, 46512, 46878, 47245, 47609, 47973, 48339, 48704, 49069, 49436, 49800, 50165, 50530, 50895,
        51263, 51627, 51991, 52356, 52722, 53087, 54913, 56739, 60392, 64045
    };
    const std::vector<Rate> forwardRates = {
        0.000649, 0.000649, 0.000684, 0.000717, 0.000745, 0.000872, 0.000905, 0.000954, 0.001532, 0.002319, 0.003147,
        0.003949, 0.004743, 0.00551, 0.006198, 0.006798, 0.007339, 0.007832, 0.008242, 0.008614, 0.008935, 0.009205,
        0.009443, 0.009651, 0.009818, 0.009952, 0.010054, 0.010146, 0.010206, 0.010266, 0.010315, 0.010365, 0.010416,
        0.010468, 0.010519, 0.010571, 0.010757, 0.010806, 0.010423, 0.010217
    };
    const std::vector<Rate> smileStrikes = {
        0.015, 0.0175, 0.02, 0.0225, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.07, 0.08, 0.1
    };
    const std::vector<Volatility> smileVols = {
        0.287, 0.274, 0.256, 0.245, 0.227, 0.148, 0.096, 0.09, 0.11, 0.139, 0.166, 0.19, 0.214, 0.303, 0.258, 0.22,
        0.203, 0.19, 0.153, 0.126, 0.118, 0.147, 0.165, 0.18, 0.192, 0.212, 0.303, 0.257, 0.216, 0.196, 0.182, 0.154,
        0.134, 0.127, 0.149, 0.166, 0.18, 0.192, 0.212, 0.305, 0.266, 0.226, 0.203, 0.19, 0.167, 0.151, 0.144, 0.16,
        0.172, 0.183, 0.193, 0.209, 0.294, 0.261, 0.216, 0.201, 0.19, 0.171, 0.158, 0.151, 0.163, 0.172, 0.181, 0.188,
        0.201, 0.276, 0.248, 0.212, 0.199, 0.189, 0.172, 0.16, 0.155, 0.162, 0.17, 0.177, 0.183, 0.195, 0.26, 0.237,
        0.21, 0.198, 0.188, 0.172, 0.161, 0.156, 0.161, 0.167, 0.173, 0.179, 0.19, 0.25, 0.231, 0.208, 0.196, 0.187,
        0.172, 0.162, 0.156, 0.16, 0.165, 0.17, 0.175, 0.185, 0.244, 0.226, 0.206, 0.195, 0.186, 0.171, 0.161, 0.156,
        0.158, 0.162, 0.166, 0.171, 0.18, 0.239, 0.222, 0.204, 0.193, 0.185, 0.17, 0.16, 0.155, 0.156, 0.159, 0.163,
        0.168, 0.177, 0.235, 0.219, 0.202, 0.192, 0.183, 0.169, 0.159, 0.154, 0.154, 0.156, 0.16, 0.164, 0.173, 0.227,
        0.212, 0.197, 0.187, 0.179, 0.166, 0.156, 0.151, 0.149, 0.15, 0.153, 0.157, 0.165, 0.22, 0.206, 0.192, 0.183,
        0.175, 0.162, 0.153, 0.147, 0.144, 0.144, 0.147, 0.151, 0.158, 0.211, 0.197, 0.185, 0.176, 0.168, 0.156,
        0.147, 0.142, 0.138, 0.138, 0.14, 0.144, 0.151, 0.204, 0.192, 0.18, 0.171, 0.164, 0.152, 0.143, 0.138, 0.134,
        0.134, 0.137, 0.14, 0.148, 0.2, 0.187, 0.176, 0.167, 0.16, 0.148, 0.14, 0.135, 0.131, 0.132, 0.135, 0.139,
        0.146
    };
    const std::vector<Rate> marketStrikes = {
        -0.005, -0.0025, -0.00125, 0.0, 0.00125, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1
    };
    // normal volatilities in percent
    const std::vector<Real> marketVols = {
        0.49, 0.39, 0.34, 0.31, 0.34, 0.37, 0.50, 0.75, 0.99, 1.21, 1.64, 2.44, 4.29, 0.44, 0.36, 0.33, 0.31, 0.33,
        0.35, 0.45, 0.65, 0.83, 1.00, 1.32, 1.93, 3.30, 0.40, 0.35, 0.33, 0.31, 0.33, 0.34, 0.41, 0.55, 0.69, 0.82,
        1.08, 1.56, 2.68, 0.42, 0.39, 0.38, 0.37, 0.38, 0.39, 0.43, 0.54, 0.64, 0.74, 0.94, 1.31, 2.18, 0.46, 0.43,
        0.42, 0.41, 0.42, 0.43, 0.47, 0.56, 0.66, 0.75, 0.93, 1.28, 2.07, 0.49, 0.47, 0.46, 0.45, 0.46, 0.47, 0.51,
        0.59, 0.68, 0.76, 0.93, 1.25, 1.99, 0.51, 0.49, 0.49, 0.48, 0.49, 0.50, 0.54, 0.62, 0.70, 0.78, 0.94, 1.24,
        1.94, 0.52, 0.51, 0.51, 0.51, 0.52, 0.53, 0.56, 0.63, 0.71, 0.79, 0.94, 1.23, 1.89, 0.53, 0.52, 0.52, 0.52,
        0.53, 0.54, 0.57, 0.65, 0.72, 0.79, 0.94, 1.21, 1.83, 0.55, 0.54, 0.54, 0.54, 0.55, 0.56, 0.59, 0.66, 0.72,
        0.79, 0.91, 1.15, 1.71, 0.56, 0.56, 0.56, 0.56, 0.57, 0.58, 0.61, 0.67, 0.72, 0.78, 0.89, 1.09, 1.59, 0.59,
        0.58, 0.58, 0.59, 0.59, 0.60, 0.63, 0.68, 0.73, 0.78, 0.86, 1.03, 1.45, 0.61, 0.61, 0.61, 0.61, 0.62, 0.62,
        0.64, 0.69, 0.73, 0.77, 0.85, 1.02, 1.44, 0.62, 0.62, 0.63, 0.63, 0.64, 0.64, 0.65, 0.69, 0.72, 0.76, 0.82,
        0.96, 1.32, 0.62, 0.63, 0.63, 0.63, 0.65, 0.66, 0.66, 0.68, 0.72, 0.74, 0.80, 0.93, 1.25, 0.62, 0.62, 0.62,
        0.62, 0.66, 0.67, 0.67, 0.67, 0.72, 0.72, 0.78, 0.90, 1.25
    };
    const std::vector<Volatility> atmVols = {
        0.090304, 0.12180, 0.13077, 0.14832, 0.15570, 0.15816, 0.15932, 0.16035, 0.15951, 0.15855, 0.15754, 0.15459,
        0.15163, 0.14575, 0.14175, 0.13889
    };
    const std::vector<Integer> tenorsInMonths = {12, 18, 24, 36, 48, 60, 72, 84, 96, 108, 120, 144, 180, 240, 300, 360};

    std::vector<Period> tenors() {
        std::vector<Period> result;
        for (Integer m : tenorsInMonths)
            result.push_back(m % 12 == 0 ? Period(m / 12, Years) : Period(m, Months));
        return result;
    }

    Handle<YieldTermStructure> zeroCurve(const std::vector<int>& serials, const std::vector<Rate>& rates) {
        std::vector<Date> dates;
        for (int s : serials)
            dates.emplace_back(s);
        return Handle<YieldTermStructure>(ext::make_shared<ZeroCurve>(dates, rates, Actual365Fixed(), TARGET()));
    }

    json serials(const std::vector<Date>& dates) {
        json result = json::array();
        for (const Date& d : dates)
            result.push_back(d.serialNumber());
        return result;
    }

    json rows(const Matrix& m) {
        json result = json::array();
        for (Size i = 0; i < m.rows(); ++i)
            result.push_back(std::vector<Real>(m.row_begin(i), m.row_end(i)));
        return result;
    }

    json describe(const OptionletStripper& s) {
        json strikes = json::array(), vols = json::array(), months = json::array();
        for (Size i = 0; i < s.optionletMaturities(); ++i) {
            strikes.push_back(s.optionletStrikes(i));
            vols.push_back(s.optionletVolatilities(i));
            months.push_back(QuantLib::months(s.optionletFixingTenors()[i]));
        }
        return json{{"tenors_in_months", months},
                    {"fixing_dates", serials(s.optionletFixingDates())},
                    {"payment_dates", serials(s.optionletPaymentDates())},
                    {"fixing_times", s.optionletFixingTimes()},
                    {"accrual_periods", s.optionletAccrualPeriods()},
                    {"atm_rates", s.atmOptionletRates()},
                    {"strikes", strikes},
                    {"volatilities", vols}};
    }

    json describe1(const OptionletStripper1& s) {
        json result = describe(s);
        result["switch_strike"] = s.switchStrike();
        result["cap_floor_prices"] = rows(s.capFloorPrices());
        result["cap_floor_volatilities"] = rows(s.capFloorVolatilities());
        result["optionlet_prices"] = rows(s.optionletPrices());
        return result;
    }

    ext::shared_ptr<CapFloorTermVolSurface>
    surface(const std::vector<Rate>& strikes, const std::vector<Volatility>& vols, Real scale) {
        Matrix m(tenorsInMonths.size(), strikes.size());
        std::copy(vols.begin(), vols.end(), m.begin());
        m /= scale;
        return ext::make_shared<CapFloorTermVolSurface>(0, TARGET(), Following, tenors(), strikes, m,
                                                        Actual365Fixed());
    }

}

int main() {
    ReferenceWriter out("termstructures/volatility/optionlet_stripper", QL_VERSION, "optionlet_stripper_probe");

    const json market{{"evaluation_date", 42124},
                      {"discount_dates", discountDates},
                      {"discount_rates", discountRates},
                      {"forward_dates", forwardDates},
                      {"forward_rates", forwardRates},
                      {"tenors_in_months", tenorsInMonths},
                      {"strikes", marketStrikes},
                      {"volatilities", marketVols},
                      {"scale", 100.0}};
    const json flat{{"evaluation_date", 41575},
                    {"flat_rate", 0.04},
                    {"tenors_in_months", tenorsInMonths},
                    {"strikes", smileStrikes},
                    {"volatilities", smileVols},
                    {"scale", 1.0}};

    {
        Settings::instance().evaluationDate() = Date(30, April, 2015);
        const auto discounting = zeroCurve(discountDates, discountRates);
        const auto index = ext::make_shared<Euribor6M>(zeroCurve(forwardDates, forwardRates));
        const auto vols = surface(marketStrikes, marketVols, 100.0);
        const OptionletStripper1 normal(vols, index, Null<Rate>(), 1.0e-6, 100, discounting, Normal);
        out.addCase("normal", market, describe1(normal));
        const OptionletStripper1 shifted(vols, index, Null<Rate>(), 1.0e-6, 100, discounting, ShiftedLognormal, 0.03,
                                         true);
        out.addCase("shifted_lognormal", market, describe1(shifted));
        const OptionletStripper1 given(vols, index, 0.01, 1.0e-6, 100, discounting, Normal);
        out.addCase("normal_switch_at_1_percent", market, describe1(given));
    }
    {
        Settings::instance().evaluationDate() = Date(28, October, 2013);
        const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(0, TARGET(), 0.04, Actual365Fixed()));
        const auto index = ext::make_shared<Euribor6M>(curve);
        const auto vols = surface(smileStrikes, smileVols, 1.0);
        const auto lognormal = ext::make_shared<OptionletStripper1>(vols, index, Null<Rate>(), 1.0e-6);
        out.addCase("lognormal", flat, describe1(*lognormal));

        std::vector<Handle<Quote>> quotes;
        for (Volatility v : atmVols)
            quotes.emplace_back(ext::make_shared<SimpleQuote>(v));
        const Handle<CapFloorTermVolCurve> atm(
            ext::make_shared<CapFloorTermVolCurve>(0, TARGET(), Following, tenors(), quotes, Actual365Fixed()));
        const OptionletStripper2 second(lognormal, atm);
        json expected = describe(second);
        expected["atm_strikes"] = second.atmCapFloorStrikes();
        expected["atm_prices"] = second.atmCapFloorPrices();
        expected["spreads"] = second.spreadsVol();
        json inputs = flat;
        inputs["atm_volatilities"] = atmVols;
        out.addCase("lognormal_with_atm_curve", inputs, expected);
    }
    out.write();
    return 0;
}
