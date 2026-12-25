// migration-harness/cpp/probes/termstructures/volatility/swaption_vol_structure_probe.cpp
// Every way to ask a swaption volatility structure: option as tenor, date or time, swap as tenor or length; the range
// checks; and the strike at the money of a cube whose swap indexes discount with a curve of their own.

#include <ql/version.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/interpolatedswaptionvolatilitycube.hpp>
#include <ql/termstructures/volatility/swaption/spreadedswaptionvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionvolmatrix.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json attempt(const std::function<Real()>& f) {
        try {
            return f();
        } catch (std::exception& e) {
            return std::string(e.what());
        }
    }

    template <class Option, class Length>
    void ask(json& e, const std::string& how, const SwaptionVolatilityStructure& vol, const Option& option,
             const Length& swap, Rate strike, bool extrapolate) {
        e["volatility " + how] = attempt([&] { return vol.volatility(option, swap, strike, extrapolate); });
        e["variance " + how] = attempt([&] { return vol.blackVariance(option, swap, strike, extrapolate); });
        e["shift " + how] = attempt([&] { return vol.shift(option, swap, extrapolate); });
        e["smile " + how] =
            attempt([&] { return vol.smileSection(option, swap, extrapolate)->volatility(strike); });
        e["smile time " + how] =
            attempt([&] { return vol.smileSection(option, swap, extrapolate)->exerciseTime(); });
    }

    template <class Option>
    void askBoth(json& e, const std::string& how, const SwaptionVolatilityStructure& vol, const Option& option,
                 const Period& tenor, Time length, Rate strike, bool extrapolate) {
        ask(e, how + "/tenor", vol, option, tenor, strike, extrapolate);
        ask(e, how + "/length", vol, option, length, strike, extrapolate);
    }
}

int main() {
    ReferenceWriter out("termstructures/volatility/swaption_vol_structure", QL_VERSION,
                        "swaption_vol_structure_probe");
    const Date today(18, March, 2024), reference(20, March, 2024);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;
    const Handle<YieldTermStructure> forward(ext::make_shared<FlatForward>(today, 0.030, dc)),
        discount(ext::make_shared<FlatForward>(today, 0.055, dc));

    const std::vector<Period> options = {1 * Years, 3 * Years, 5 * Years}, swaps = {1 * Years, 5 * Years, 10 * Years};
    Matrix vols(3, 3), shifts(3, 3);
    for (Size i = 0; i < 3; ++i)
        for (Size j = 0; j < 3; ++j) {
            vols[i][j] = 0.30 - 0.03 * i - 0.01 * j;
            shifts[i][j] = 0.010 + 0.002 * i + 0.001 * j;
        }

    std::vector<std::pair<std::string, ext::shared_ptr<SwaptionVolatilityStructure>>> surfaces;
    surfaces.emplace_back("constant", ext::make_shared<ConstantSwaptionVolatility>(
                                          2, TARGET(), Preceding, 0.20, dc, ShiftedLognormal, 0.01));
    surfaces.emplace_back("constant_normal", ext::make_shared<ConstantSwaptionVolatility>(
                                                 reference, TARGET(), Unadjusted, 0.006, dc, Normal));
    const auto matrix = ext::make_shared<SwaptionVolatilityMatrix>(
        reference, TARGET(), ModifiedFollowing, options, swaps, vols, dc, false, ShiftedLognormal, shifts);
    surfaces.emplace_back("matrix", matrix);
    surfaces.emplace_back("spreaded", ext::make_shared<SpreadedSwaptionVolatility>(
                                          Handle<SwaptionVolatilityStructure>(matrix),
                                          Handle<Quote>(ext::make_shared<SimpleQuote>(0.015))));
    // of its own, because a cube switches the extrapolation of its surface on
    const auto atm = ext::make_shared<SwaptionVolatilityMatrix>(
        reference, TARGET(), ModifiedFollowing, options, swaps, vols, dc, false, ShiftedLognormal, shifts);
    std::vector<std::vector<Handle<Quote>>> spreads;
    for (Size i = 0; i < 9; ++i) {
        std::vector<Handle<Quote>> row;
        for (Size j = 0; j < 3; ++j)
            row.emplace_back(ext::make_shared<SimpleQuote>(0.01 * j * j + 0.001 * i));
        spreads.push_back(row);
    }
    const auto cube = [&](bool own) {
        const auto index = own ? ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, forward, discount)
                               : ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, forward);
        const auto shorter = own ? ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, forward, discount)
                                 : ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, forward);
        return ext::make_shared<InterpolatedSwaptionVolatilityCube>(
            Handle<SwaptionVolatilityStructure>(atm), std::vector<Period>{1 * Years, 3 * Years, 5 * Years},
            std::vector<Period>{1 * Years, 5 * Years, 10 * Years}, std::vector<Spread>{-0.01, 0.0, 0.01}, spreads,
            index, shorter, false);
    };
    const auto one = cube(false), two = cube(true);
    surfaces.emplace_back("cube", one);
    surfaces.emplace_back("cube_two_curves", two);

    for (const auto& [name, vol] : surfaces) {
        json e = json::object();
        e["reference_date"] = vol->referenceDate().serialNumber();
        e["max_date"] = vol->maxDate().serialNumber();
        e["max_time"] = vol->maxTime();
        e["max_swap_length"] = vol->maxSwapLength();
        e["convention"] = static_cast<int>(vol->businessDayConvention());
        // a Saturday under one of the conventions
        e["option_date"] = vol->optionDateFromTenor(18 * Months).serialNumber();
        const Date date(15, September, 2026);
        askBoth(e, "option tenor", *vol, 18 * Months, 7 * Years, 6.5, 0.035, false);
        askBoth(e, "option date", *vol, date, 7 * Years, 6.5, 0.035, false);
        askBoth(e, "option time", *vol, Time(2.25), 7 * Years, 6.5, 0.035, false);
        askBoth(e, "far date", *vol, Date(15, September, 2031), 7 * Years, 6.5, 0.035, false);
        askBoth(e, "far date allowed", *vol, Date(15, September, 2031), 7 * Years, 6.5, 0.035, true);
        askBoth(e, "far time", *vol, Time(7.5), 7 * Years, 6.5, 0.035, false);
        askBoth(e, "far swap", *vol, date, 120 * Years, 120.5, 0.035, false);
        askBoth(e, "far swap allowed", *vol, date, 12 * Years, 12.5, 0.035, true);
        askBoth(e, "no swap", *vol, Time(2.25), 0 * Years, 0.0, 0.035, true);
        askBoth(e, "past date", *vol, Date(15, March, 2024), 7 * Years, 6.5, 0.035, true);
        askBoth(e, "past time", *vol, Time(-0.5), 7 * Years, 6.5, 0.035, true);
        out.addCase(name, json::object(), e);
    }
    for (const auto& [name, vol] : {std::make_pair("strike_one_curve", one), std::make_pair("strike_two_curves", two)}) {
        json e = json::array();
        for (const Period& option : options)
            for (const Period& swap : swaps)
                e.push_back(vol->atmStrike(option, swap));
        out.addCase(name, json::object(), e);
    }
    out.write();
    return 0;
}
