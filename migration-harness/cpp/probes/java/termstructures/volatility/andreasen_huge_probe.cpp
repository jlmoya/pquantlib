// Reference values for AndreasenHugeVolatilityInterpl: prices and local volatilities for all kinds of interpolation and
// calibration. The data must be free of arbitrage: otherwise the optimum lies on the bound of the volatilities, and the
// prices of C++ itself change by 1e-4 when the spot changes by 1e-15.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/andreasenhugevolatilityinterpl.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("termstructures/volatility/andreasen_huge", QL_VERSION, "andreasen_huge_probe");

    const Date today(4, January, 2018);
    const DayCounter dc = Actual365Fixed();
    const Handle<Quote> spot(ext::make_shared<SimpleQuote>(100.0));

    struct Entry {
        Real strike;
        Integer months;
        Volatility vol;
    };
    const Rate r = 0.025, q = 0.085;
    const Entry data[] = {{75, 3, 0.32}, {90, 3, 0.29}, {100, 3, 0.27}, {110, 3, 0.26}, {130, 3, 0.25},
                          {60, 12, 0.31}, {85, 12, 0.27}, {100, 12, 0.25}, {120, 12, 0.24}, {160, 12, 0.235}};

    const std::pair<std::string, AndreasenHugeVolatilityInterpl::InterpolationType> interpolations[] = {
        {"CubicSpline", AndreasenHugeVolatilityInterpl::CubicSpline},
        {"Linear", AndreasenHugeVolatilityInterpl::Linear},
        {"PiecewiseConstant", AndreasenHugeVolatilityInterpl::PiecewiseConstant}};
    const std::pair<std::string, AndreasenHugeVolatilityInterpl::CalibrationType> calibrations[] = {
        {"Call", AndreasenHugeVolatilityInterpl::Call},
        {"Put", AndreasenHugeVolatilityInterpl::Put},
        {"CallPut", AndreasenHugeVolatilityInterpl::CallPut}};

    const std::vector<Time> times = {0.05, 0.2, 0.4};
    const std::vector<Real> strikes = {60, 80, 95, 100, 107, 125, 160};

    {
        const Handle<YieldTermStructure> rTS(ext::make_shared<FlatForward>(today, r, dc));
        const Handle<YieldTermStructure> qTS(ext::make_shared<FlatForward>(today, q, dc));
        AndreasenHugeVolatilityInterpl::CalibrationSet calibrationSet;
        json entries = json::array();
        for (const auto& e : data) {
            calibrationSet.emplace_back(
                ext::make_shared<VanillaOption>(ext::make_shared<PlainVanillaPayoff>(Option::Call, e.strike),
                                                ext::make_shared<EuropeanExercise>(today + e.months * Months)),
                ext::make_shared<SimpleQuote>(e.vol));
            entries.push_back(json::array({e.strike, e.months, e.vol}));
        }
        for (const auto& i : interpolations)
            for (const auto& c : calibrations) {
                const AndreasenHugeVolatilityInterpl ah(calibrationSet, spot, rTS, qTS, i.second, c.second, 101);
                json calls = json::array(), puts = json::array(), localVols = json::array();
                for (Time t : times)
                    for (Real k : strikes) {
                        calls.push_back(ah.optionPrice(t, k, Option::Call));
                        puts.push_back(ah.optionPrice(t, k, Option::Put));
                        localVols.push_back(ah.localVol(t, k));
                    }
                const auto error = ah.calibrationError();
                out.addCase(i.first + "_" + c.first,
                            json{{"r", r}, {"q", q}, {"entries", entries}, {"times", times}, {"strikes", strikes},
                                 {"interpolation", i.first}, {"calibration", c.first}},
                            json{{"call", calls}, {"put", puts}, {"localVol", localVols},
                                 {"maxError", std::get<1>(error)}, {"avgError", std::get<2>(error)}});
            }
    }

    // Far from the forward the squared local volatility is a quotient of rounding errors. It is negative at some nodes
    // here, for which C++ sets the local volatility to 0.25.
    {
        const Handle<YieldTermStructure> rTS(ext::make_shared<FlatForward>(today, 0.02, dc));
        const Handle<YieldTermStructure> qTS(ext::make_shared<FlatForward>(today, 0.0, dc));
        AndreasenHugeVolatilityInterpl::CalibrationSet calibrationSet;
        for (Real strike : {50.0, 80.0, 100.0, 120.0, 150.0})
            calibrationSet.emplace_back(
                ext::make_shared<VanillaOption>(ext::make_shared<PlainVanillaPayoff>(Option::Put, strike),
                                                ext::make_shared<EuropeanExercise>(today + 1 * Years)),
                ext::make_shared<SimpleQuote>(0.18));
        const AndreasenHugeVolatilityInterpl ah(calibrationSet, spot, rTS, qTS,
                                                AndreasenHugeVolatilityInterpl::CubicSpline,
                                                AndreasenHugeVolatilityInterpl::Put, 500);
        Volatility minimum = QL_MAX_REAL;
        for (Real k = ah.minStrike(); k < ah.maxStrike(); k *= 1.01)
            minimum = std::min(minimum, ah.localVol(1.0, k));
        out.addCase("wings", json::object(), json{{"minimum", minimum}});
    }

    out.write();
    return 0;
}
