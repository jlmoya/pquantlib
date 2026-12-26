// migration-harness/cpp/probes/v143_ts_xabrcalibration/probe.cpp
//
// The swaption volatility cubes with SABR, no-arbitrage SABR and ZABR smiles, calibrated with free parameters: every
// calibration argument, the cube calibrated to the at-the-money volatilities in two passes and in one, recalibration,
// changes of the quotes and of the evaluation date, and the errors.
//
// Each case carries its own settings, so that the test can build the same cube.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/ts/xabrcalibration.json.

#include <ql/experimental/volatility/noarbsabrswaptionvolatilitycube.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/sabrswaptionvolatilitycube.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionvolmatrix.hpp>
#include <ql/termstructures/volatility/swaption/zabrswaptionvolatilitycube.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/utilities/dataparsers.hpp>
#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    typedef std::vector<std::vector<Real>> Table;
    typedef std::vector<std::vector<Handle<Quote>>> Quotes;
    typedef XabrSwaptionVolatilityCube<SwaptionVolCubeZabrModel<ZabrLocalVolatility>> ZabrLocalCube;

    const Date today(15, January, 2024);
    const std::vector<std::string> queriedOptions{"9M", "1Y", "2Y", "4Y"}, queriedSwaps{"1Y", "2Y", "4Y", "7Y"};
    const std::vector<Spread> queriedSpreads{-0.012, 0.0, 0.013};

    std::vector<Period> periods(const json& j) {
        std::vector<Period> v;
        for (const auto& s : j)
            v.push_back(PeriodParser::parse(s.get<std::string>()));
        return v;
    }

    json table(const Matrix& m) {
        json rows = json::array();
        for (Size i = 0; i < m.rows(); ++i)
            rows.push_back(std::vector<Real>(m.row_begin(i), m.row_end(i)));
        return rows;
    }

    Handle<YieldTermStructure> curve(Spread spread) {
        std::vector<Date> dates{today, Date(15, January, 2025), Date(15, January, 2027), Date(15, January, 2030),
                                Date(16, January, 2034), Date(15, January, 2050)};
        std::vector<Rate> rates{0.020, 0.023, 0.027, 0.031, 0.034, 0.036};
        for (Rate& r : rates)
            r += spread;
        return Handle<YieldTermStructure>(ext::make_shared<ZeroCurve>(dates, rates, Actual365Fixed()));
    }

    Quotes quotes(const Table& values, std::vector<ext::shared_ptr<SimpleQuote>>& flat) {
        Quotes q;
        for (const auto& row : values) {
            q.emplace_back();
            for (Real x : row) {
                flat.push_back(ext::make_shared<SimpleQuote>(x));
                q.back().emplace_back(flat.back());
            }
        }
        return q;
    }

    // the settings that all cases start from
    json base() {
        return {{"model", "sabr"},
                {"evaluation_date", today.serialNumber()},
                {"atm", {{"kind", "matrix"},
                         {"volatilities", Table{{0.31, 0.30, 0.285, 0.27},
                                                {0.30, 0.29, 0.275, 0.262},
                                                {0.28, 0.272, 0.26, 0.25},
                                                {0.262, 0.255, 0.246, 0.238}}},
                         {"shifts", nullptr},
                         {"normal", false}}},
                {"atm_option_tenors", {"6M", "1Y", "2Y", "3Y"}},
                {"atm_swap_tenors", {"1Y", "2Y", "3Y", "5Y"}},
                {"option_tenors", {"1Y", "3Y"}},
                {"swap_tenors", {"2Y", "5Y"}},
                {"strike_spreads", {-0.015, -0.0075, 0.0, 0.0075, 0.015}},
                {"vol_spreads", Table{{0.071, 0.024, 0.001, -0.009, -0.007},
                                      {0.064, 0.022, 0.0, -0.008, -0.006},
                                      {0.052, 0.019, 0.0, -0.007, -0.0065},
                                      {0.047, 0.017, -0.001, -0.0065, -0.006}}},
                {"guess", Table{{0.05, 0.5, 0.45, -0.1}, {0.045, 0.55, 0.4, -0.15},
                                {0.048, 0.45, 0.35, -0.05}, {0.04, 0.5, 0.3, -0.2}}},
                {"fixed", {false, true, false, false}},
                {"vega_weighted", false},
                {"atm_calibrated", false},
                {"end_criteria", nullptr},
                {"max_error_tolerance", nullptr},
                {"method", nullptr},
                {"error_accept", nullptr},
                {"use_max_error", false},
                {"max_guesses", 50},
                {"backward_flat", false},
                {"cutoff_strike", 0.0001},
                {"single_pass", false},
                {"short_index", "isda 1Y"},
                {"exogenous_discount", false}};
    }

    json with(json changes) {
        json c = base();
        c.merge_patch(changes);
        return c;
    }

    struct Market {
        Handle<SwaptionVolatilityStructure> atm;
        ext::shared_ptr<SimpleQuote> atmQuote;
        std::vector<ext::shared_ptr<SimpleQuote>> spreads, guesses;
    };

    Real orNull(const json& j) { return j.is_null() ? Null<Real>() : j.get<Real>(); }

    template <class Cube>
    ext::shared_ptr<Cube> build(const json& c, Market& m) {
        Settings::instance().evaluationDate() = Date(c["evaluation_date"].get<Date::serial_type>());
        const json& atm = c["atm"];
        if (atm["kind"] == "matrix") {
            const Table v = atm["volatilities"];
            Matrix vols(v.size(), v[0].size()), shifts;
            for (Size i = 0; i < vols.rows(); ++i)
                std::copy(v[i].begin(), v[i].end(), vols.row_begin(i));
            if (!atm["shifts"].is_null()) {
                const Table s = atm["shifts"];
                shifts = Matrix(s.size(), s[0].size());
                for (Size i = 0; i < shifts.rows(); ++i)
                    std::copy(s[i].begin(), s[i].end(), shifts.row_begin(i));
            }
            m.atm = Handle<SwaptionVolatilityStructure>(ext::make_shared<SwaptionVolatilityMatrix>(
                today, TARGET(), Following, periods(c["atm_option_tenors"]), periods(c["atm_swap_tenors"]), vols,
                Actual365Fixed(), false, atm["normal"].get<bool>() ? Normal : ShiftedLognormal, shifts));
        } else {
            m.atmQuote = ext::make_shared<SimpleQuote>(atm["volatility"].get<Real>());
            m.atm = Handle<SwaptionVolatilityStructure>(ext::make_shared<ConstantSwaptionVolatility>(
                0, TARGET(), Following, Handle<Quote>(m.atmQuote), Actual365Fixed()));
        }

        const Handle<YieldTermStructure> forwarding = curve(0.0), discounting = curve(-0.004);
        const bool exogenous = c["exogenous_discount"];
        const auto isda = [&](const Period& p) -> ext::shared_ptr<SwapIndex> {
            if (exogenous)
                return ext::make_shared<EuriborSwapIsdaFixA>(p, forwarding, discounting);
            return ext::make_shared<EuriborSwapIsdaFixA>(p, forwarding);
        };
        ext::shared_ptr<SwapIndex> shortIndex;
        if (c["short_index"] == "ifr 2Y")
            shortIndex = exogenous ? ext::make_shared<EuriborSwapIfrFix>(2 * Years, forwarding, discounting) :
                                     ext::make_shared<EuriborSwapIfrFix>(2 * Years, forwarding);
        else
            shortIndex = isda(c["short_index"] == "isda 1Y" ? 1 * Years : 10 * Years);

        ext::shared_ptr<EndCriteria> endCriteria;
        if (!c["end_criteria"].is_null()) {
            const json& e = c["end_criteria"];
            endCriteria = ext::make_shared<EndCriteria>(e[0].get<Size>(), e[1].get<Size>(), e[2].get<Real>(),
                                                        e[3].get<Real>(), e[4].get<Real>());
        }
        ext::shared_ptr<OptimizationMethod> method;
        if (!c["method"].is_null()) {
            const json& e = c["method"];
            method = ext::make_shared<LevenbergMarquardt>(e[0].get<Real>(), e[1].get<Real>(), e[2].get<Real>());
        }
        return ext::make_shared<Cube>(
            m.atm, periods(c["option_tenors"]), periods(c["swap_tenors"]),
            c["strike_spreads"].get<std::vector<Spread>>(), quotes(c["vol_spreads"], m.spreads), isda(5 * Years),
            shortIndex, c["vega_weighted"].get<bool>(), quotes(c["guess"], m.guesses),
            c["fixed"].get<std::vector<bool>>(), c["atm_calibrated"].get<bool>(), endCriteria,
            orNull(c["max_error_tolerance"]), method, orNull(c["error_accept"]), c["use_max_error"].get<bool>(),
            c["max_guesses"].get<Size>(), c["backward_flat"].get<bool>(), c["cutoff_strike"].get<Real>(),
            c["single_pass"].get<bool>());
    }

    template <class Cube>
    json state(const json& c, const Cube& cube) {
        json r;
        r["market"] = table(cube.marketVolCube());
        r["atm_calibrated"] = table(cube.volCubeAtmCalibrated());
        r["sparse"] = table(cube.sparseSabrParameters());
        if (c["atm_calibrated"].get<bool>() || c["single_pass"].get<bool>())
            r["dense"] = table(cube.denseSabrParameters());
        r["option_dates"] = json::array();
        for (const Date& d : cube.optionDates())
            r["option_dates"].push_back(d.serialNumber());
        r["option_times"] = cube.optionTimes();
        // every strike at the money that a calibration needs
        std::vector<Date> dates = cube.optionDates();
        std::vector<std::string> tenors = c["swap_tenors"];
        if (const auto atm = ext::dynamic_pointer_cast<SwaptionVolatilityDiscrete>(*cube.atmVol())) {
            dates.insert(dates.end(), atm->optionDates().begin(), atm->optionDates().end());
            for (const auto& s : c["atm_swap_tenors"])
                tenors.push_back(s);
        }
        r["strikes"] = json::array();
        for (const Date& d : dates)
            for (const std::string& s : tenors)
                r["strikes"].push_back({d.serialNumber(), s, cube.atmStrike(d, PeriodParser::parse(s))});
        json smiles = json::array();
        for (const Period& o : periods(queriedOptions)) {
            for (const Period& s : periods(queriedSwaps)) {
                const auto smile = cube.smileSection(o, s, true);
                const Rate atm = smile->atmLevel();
                std::vector<Real> vols, variances;
                for (Spread x : queriedSpreads) {
                    vols.push_back(cube.volatility(o, s, atm + x, true));
                    variances.push_back(smile->variance(atm + x));
                }
                smiles.push_back({{"exercise_time", smile->exerciseTime()},
                                  {"atm_level", atm},
                                  {"shift", smile->shift()},
                                  {"normal", smile->volatilityType() == Normal},
                                  {"cube_shift", cube.shift(o, s, true)},
                                  {"atm_strike", cube.atmStrike(o, s)},
                                  {"volatilities", vols},
                                  {"variances", variances}});
            }
        }
        r["smiles"] = smiles;
        return r;
    }

    template <class F>
    json message(const F& f) {
        try {
            f();
            return nullptr;
        } catch (const Error& e) {
            return std::string(e.what());
        }
    }

    // what happens to the cube, and what it says after each step
    template <class Cube>
    json steps(const json& c, const json& actions, bool usedBefore = true) {
        Market m;
        const auto cube = build<Cube>(c, m);
        json r = json::array();
        r.push_back({{"action", nullptr}, {"state", usedBefore ? state(c, *cube) : json(nullptr)}});
        for (const json& a : actions) {
            const std::string what = a["what"];
            if (what == "recalibration") {
                const Period swapTenor = PeriodParser::parse(a["swap_tenor"].get<std::string>());
                if (a.contains("tenors"))
                    cube->recalibration(periods(a["tenors"]), a["beta"].get<std::vector<Real>>(), swapTenor);
                else if (a["beta"].is_array())
                    cube->recalibration(a["beta"].get<std::vector<Real>>(), swapTenor);
                else
                    cube->recalibration(a["beta"].get<Real>(), swapTenor);
            } else if (what == "update") {
                cube->updateAfterRecalibration();
            } else if (what == "spread") {
                m.spreads[a["index"].get<Size>()]->setValue(a["value"].get<Real>());
            } else if (what == "guess") {
                m.guesses[a["index"].get<Size>()]->setValue(a["value"].get<Real>());
            } else if (what == "atm") {
                m.atmQuote->setValue(a["value"].get<Real>());
            } else if (what == "date") {
                Settings::instance().evaluationDate() = Date(a["value"].get<Date::serial_type>());
            }
            r.push_back({{"action", a}, {"state", a.contains("quiet") ? json(nullptr) : state(c, *cube)}});
        }
        return {{"settings", c}, {"steps", r}};
    }

    template <class Cube>
    json failure(const json& c) {
        Market m;
        ext::shared_ptr<Cube> cube;
        const json atConstruction = message([&] { cube = build<Cube>(c, m); });
        const bool built = atConstruction.is_null();
        return {{"settings", c},
                {"construction", atConstruction},
                {"calculation", built ? message([&] { cube->sparseSabrParameters(); }) : json(nullptr)},
                {"smile", built ? message([&] { cube->smileSection(1 * Years, 2 * Years); }) : json(nullptr)}};
    }

    json recalibrationFailure(const json& c, bool calculated, const std::vector<Real>& beta, const Period& swapTenor) {
        Market m;
        const auto cube = build<SabrSwaptionVolatilityCube>(c, m);
        if (calculated)
            cube->sparseSabrParameters();
        std::ostringstream tenor;
        tenor << swapTenor;
        return {{"settings", c},
                {"calculated", calculated},
                {"beta", beta},
                {"swap_tenor", tenor.str()},
                {"error", message([&] { cube->recalibration(beta, swapTenor); })}};
    }
}

int main() {
    const Table shifts{{0.02, 0.021, 0.022, 0.024}, {0.021, 0.022, 0.023, 0.025},
                       {0.022, 0.023, 0.024, 0.026}, {0.023, 0.024, 0.025, 0.027}};
    const Table normalVols{{0.0082, 0.0085, 0.0086, 0.0084}, {0.0084, 0.0086, 0.0087, 0.0085},
                           {0.0083, 0.0084, 0.0085, 0.0083}, {0.0081, 0.0082, 0.0083, 0.0081}};
    const Table normalSpreads{{0.0011, 0.0004, 0.0, 0.0005, 0.0013}, {0.0010, 0.0004, 0.0, 0.0004, 0.0012},
                              {0.0009, 0.0003, 0.0, 0.0003, 0.0010}, {0.0008, 0.0003, 0.0, 0.0003, 0.0009}};
    const Table zabrGuess{{0.05, 0.5, 0.45, -0.1, 0.9}, {0.045, 0.55, 0.4, -0.15, 0.8},
                          {0.048, 0.45, 0.35, -0.05, 0.9}, {0.04, 0.5, 0.3, -0.2, 0.85}};
    const Table threeSpreads{{0.045, 0.001, -0.009}, {0.042, 0.0, -0.008}, {0.036, 0.0, -0.008}, {0.033, 0.0, -0.007}};
    const Table rough{{0.071, 0.024, 0.006, -0.009, -0.001}, {0.064, 0.022, 0.005, -0.008, 0.0},
                      {0.052, 0.019, 0.005, -0.007, -0.001}, {0.047, 0.017, 0.004, -0.0065, -0.001}};
    const json constant{{"kind", "constant"}, {"volatility", 0.27}, {"volatilities", nullptr}};
    const json recalibrations{
        {{"what", "recalibration"}, {"beta", 0.7}, {"swap_tenor", "5Y"}},
        {{"what", "recalibration"}, {"beta", {0.35, 0.6}}, {"swap_tenor", "2Y"}},
        {{"what", "recalibration"}, {"tenors", {"6M", "2Y", "30M"}}, {"beta", {0.8, 0.4, 0.5}}, {"swap_tenor", "5Y"}},
        {{"what", "update"}},
        // nobody uses the cube between a change of its quotes and the next recalibration
        {{"what", "spread"}, {"index", 16}, {"value", 0.02}, {"quiet", true}},
        {{"what", "recalibration"}, {"beta", 0.6}, {"swap_tenor", "5Y"}}};

    json out;
    out["meta"] = {{"queried_options", queriedOptions},
                   {"queried_swaps", queriedSwaps},
                   {"queried_spreads", queriedSpreads}};

    typedef SabrSwaptionVolatilityCube Sabr;
    typedef ZabrSwaptionVolatilityCube Zabr;
    typedef NoArbSabrSwaptionVolatilityCube NoArb;
    const json none = json::array();
    json& cases = out["cases"];

    cases["defaults"] = steps<Sabr>(base(), none);
    cases["vega_weighted"] = steps<Sabr>(with({{"vega_weighted", true}, {"max_error_tolerance", 0.01}}), none);
    cases["all_free"] = steps<Sabr>(with({{"fixed", {false, false, false, false}},
                                          {"end_criteria", {400, 50, 1e-7, 1e-7, 1e-7}},
                                          {"method", {1e-6, 1e-6, 1e-6}},
                                          {"error_accept", 1e-5},
                                          {"use_max_error", true},
                                          {"max_guesses", 4}}),
                                    none);
    cases["cutoff"] = steps<Sabr>(with({{"cutoff_strike", 0.021}, {"error_accept", 1e-7}, {"max_guesses", 3}}), none);
    cases["atm_calibrated"] = steps<Sabr>(with({{"atm_calibrated", true}}), none);
    cases["atm_calibrated_shifted"] = steps<Sabr>(with({{"atm", {{"shifts", shifts}}},
                                                        {"atm_calibrated", true},
                                                        {"backward_flat", true},
                                                        {"vega_weighted", true},
                                                        {"cutoff_strike", 0.03},
                                                        {"max_error_tolerance", 0.02}}),
                                                  none);
    cases["atm_calibrated_normal"] = steps<Sabr>(with({{"atm", {{"volatilities", normalVols}, {"normal", true}}},
                                                       {"vol_spreads", normalSpreads},
                                                       {"atm_calibrated", true},
                                                       {"max_error_tolerance", 0.0005},
                                                       {"exogenous_discount", true},
                                                       {"short_index", "ifr 2Y"}}),
                                                 none);
    cases["other_evaluation_date"] = steps<Sabr>(with({{"evaluation_date", Date(4, March, 2024).serialNumber()},
                                                       {"fixed", {true, true, true, true}},
                                                       {"max_error_tolerance", 1.0}}),
                                                 none);
    cases["zabr"] = steps<Zabr>(with({{"model", "zabr"},
                                      {"atm", {{"normal", true}}},
                                      {"guess", zabrGuess},
                                      {"fixed", {false, true, false, false, true}},
                                      {"max_guesses", 2},
                                      {"max_error_tolerance", 0.02}}),
                                none);
    cases["zabr_local"] = steps<ZabrLocalCube>(with({{"model", "zabr local"},
                                                     {"guess", zabrGuess},
                                                     {"fixed", {true, true, true, true, true}},
                                                     {"max_error_tolerance", 1.0}}),
                                               none);
    cases["no_arbitrage"] = steps<NoArb>(with({{"model", "noarb"},
                                               {"strike_spreads", {-0.01, 0.0, 0.01}},
                                               {"vol_spreads", threeSpreads},
                                               {"fixed", {false, true, true, true}},
                                               {"error_accept", 0.02},
                                               {"max_error_tolerance", 0.05}}),
                                         none);
    cases["recalibration"] = steps<Sabr>(base(), recalibrations);
    cases["recalibration_atm_calibrated"] = steps<Sabr>(with({{"atm_calibrated", true}}), recalibrations);
    cases["changes"] = steps<Sabr>(with({{"atm", constant}}),
                                   {{{"what", "spread"}, {"index", 7}, {"value", 0.006}},
                                    {{"what", "date"}, {"value", Date(12, February, 2024).serialNumber()}},
                                    {{"what", "atm"}, {"value", 0.24}},
                                    {{"what", "guess"}, {"index", 5}, {"value", 0.65}}});

    cases["recalibration_first"] = steps<Sabr>(
        base(), {{{"what", "recalibration"}, {"beta", {0.5, 0.45}}, {"swap_tenor", "5Y"}}}, false);

    const json onePass{{"single_pass", true}}, onePassAtm{{"single_pass", true}, {"atm_calibrated", true}};
    const auto alsoWith = [&](const json& first, json changes) {
        changes.merge_patch(first);
        return with(changes);
    };
    cases["single_pass"] = steps<Sabr>(with(onePass), none);
    cases["single_pass_atm"] = steps<Sabr>(with(onePassAtm), none);
    cases["single_pass_atm_shifted"] = steps<Sabr>(alsoWith(onePassAtm, {{"atm", {{"shifts", shifts}}},
                                                                         {"backward_flat", true},
                                                                         {"vega_weighted", true},
                                                                         {"cutoff_strike", 0.03},
                                                                         {"max_error_tolerance", 0.02}}),
                                                   none);
    const json normal{{"atm", {{"volatilities", normalVols}, {"normal", true}}},
                      {"vol_spreads", normalSpreads},
                      {"max_error_tolerance", 0.0005},
                      {"exogenous_discount", true},
                      {"short_index", "ifr 2Y"}};
    cases["single_pass_normal"] = steps<Sabr>(alsoWith(onePass, normal), none);
    cases["single_pass_atm_normal"] = steps<Sabr>(alsoWith(onePassAtm, normal), none);
    cases["single_pass_one_strike"] = steps<Sabr>(alsoWith(onePassAtm, {{"strike_spreads", {0.0}},
                                                                        {"vol_spreads", {{0.01}, {0.008}, {-0.004}, {0.0}}},
                                                                        {"fixed", {false, true, true, true}}}),
                                                  none);
    cases["single_pass_atm_zabr"] = steps<Zabr>(alsoWith(onePassAtm, {{"model", "zabr"},
                                                                      {"guess", zabrGuess},
                                                                      {"fixed", {false, true, false, false, true}},
                                                                      {"max_guesses", 2},
                                                                      {"max_error_tolerance", 0.02}}),
                                                none);
    cases["single_pass_atm_no_arbitrage"] =
        steps<NoArb>(alsoWith(onePassAtm, {{"model", "noarb"},
                                           {"atm_option_tenors", {"6M", "3Y"}},
                                           {"atm_swap_tenors", {"1Y", "5Y"}},
                                           {"atm", {{"volatilities", Table{{0.31, 0.27}, {0.262, 0.238}}}}},
                                           {"strike_spreads", {-0.01, 0.0, 0.01}},
                                           {"vol_spreads", threeSpreads},
                                           {"fixed", {false, true, true, true}},
                                           {"error_accept", 0.02},
                                           {"max_error_tolerance", 0.05}}),
                     none);
    cases["recalibration_single_pass"] = steps<Sabr>(with(onePass), recalibrations);
    cases["recalibration_single_pass_atm"] = steps<Sabr>(with(onePassAtm), recalibrations);

    json& failures = out["failures"];
    failures["tolerance"] = failure<Sabr>(with({{"max_error_tolerance", 0.0005}}));
    failures["default_vega_tolerance"] = failure<Sabr>(with({{"vega_weighted", true}, {"vol_spreads", rough}}));
    failures["max_error"] = failure<Sabr>(with({{"max_error_tolerance", 0.0015}, {"use_max_error", true}}));
    failures["max_iterations"] = failure<Sabr>(with({{"end_criteria", {4, 3, 1e-8, 1e-8, 1e-8}}, {"max_guesses", 1}}));
    failures["zabr_tolerance"] = failure<Zabr>(with({{"model", "zabr"},
                                                     {"guess", zabrGuess},
                                                     {"fixed", {true, true, true, true, true}}}));
    failures["zabr_shift"] = failure<Zabr>(with({{"model", "zabr"},
                                                 {"atm", {{"shifts", shifts}}},
                                                 {"guess", zabrGuess},
                                                 {"fixed", {true, true, true, true, true}},
                                                 {"max_error_tolerance", 1.0}}));
    failures["no_arbitrage_shift"] = failure<NoArb>(with({{"model", "noarb"}, {"atm", {{"shifts", shifts}}}}));
    failures["no_strikes"] = failure<Sabr>(with({{"cutoff_strike", 0.2}}));
    failures["above_the_options"] = failure<Sabr>(with({{"option_tenors", {"1Y", "2Y"}}, {"atm_calibrated", true}}));
    failures["above_the_swaps"] = failure<Sabr>(with({{"swap_tenors", {"2Y", "3Y"}}, {"atm_calibrated", true}}));
    failures["spreads_out_of_order"] = failure<Sabr>(with({{"strike_spreads", {-0.015, -0.0075, 0.0, 0.0, 0.015}}}));
    failures["no_volatilities"] = failure<Sabr>(with({{"vol_spreads", none}}));
    failures["rows"] = failure<Sabr>(with({{"option_tenors", {"1Y", "2Y", "3Y"}}}));
    failures["columns"] = failure<Sabr>(with({{"strike_spreads", {-0.015, 0.0, 0.0075, 0.015}}}));
    failures["short_index"] = failure<Sabr>(with({{"short_index", "isda 10Y"}}));
    failures["atm_without_pillars"] = failure<Sabr>(with({{"atm", constant}, {"atm_calibrated", true}}));
    failures["single_pass_without_pillars"] = failure<Sabr>(alsoWith(onePass, {{"atm", constant}}));
    failures["single_pass_tolerance"] = failure<Sabr>(alsoWith(onePassAtm, {{"max_error_tolerance", 0.0005}}));
    failures["single_pass_max_iterations"] = failure<Sabr>(
        alsoWith(onePassAtm, {{"end_criteria", {4, 3, 1e-8, 1e-8, 1e-8}}, {"max_guesses", 1}}));
    failures["single_pass_above_the_options"] = failure<Sabr>(alsoWith(onePass, {{"option_tenors", {"1Y", "2Y"}}}));
    failures["single_pass_above_the_swaps"] = failure<Sabr>(alsoWith(onePass, {{"swap_tenors", {"2Y", "3Y"}}}));
    failures["single_pass_zabr_shift"] = failure<Zabr>(alsoWith(onePassAtm, {{"model", "zabr"},
                                                                            {"atm", {{"shifts", shifts}}},
                                                                            {"guess", zabrGuess},
                                                                            {"fixed", {true, true, true, true, true}},
                                                                            {"max_error_tolerance", 1.0}}));

    json& again = out["recalibration_failures"];
    again["number_of_betas"] = recalibrationFailure(base(), true, {0.5, 0.5, 0.5}, 5 * Years);
    again["swap_tenor"] = recalibrationFailure(base(), true, {0.5, 0.5}, 3 * Years);
    again["tolerance"] =
        recalibrationFailure(with({{"max_error_tolerance", 0.00125}}), true, {0.35, 0.6}, 2 * Years);
    again["max_error"] = recalibrationFailure(with({{"max_error_tolerance", 0.002}, {"use_max_error", true}}), true,
                                              {0.35, 0.6}, 2 * Years);
    again["max_iterations"] = recalibrationFailure(
        with({{"end_criteria", {5, 4, 1e-8, 1e-8, 1e-8}}, {"max_guesses", 1}}), true, {0.0, 0.99}, 2 * Years);
    again["single_pass_tolerance"] = recalibrationFailure(alsoWith(onePassAtm, {{"max_error_tolerance", 0.0027}}),
                                                          true, {0.0, 0.99}, 2 * Years);
    again["number_of_betas_first"] = recalibrationFailure(base(), false, {0.5}, 5 * Years);

    // which smiles need the permission to extrapolate
    Market m;
    const auto cube = build<Sabr>(base(), m);
    out["ranges"] = json::array();
    for (const std::string o : {"6M", "3Y", "4Y"})
        for (const std::string s : {"1Y", "5Y", "7Y"})
            for (bool extrapolate : {false, true}) {
                const Period option = PeriodParser::parse(o), swap = PeriodParser::parse(s);
                out["ranges"].push_back(
                    {{"option", o},
                     {"swap", s},
                     {"extrapolate", extrapolate},
                     {"throws", !message([&] { cube->smileSection(option, swap, extrapolate); }).is_null()}});
            }

    std::cout << out.dump(1) << std::endl;
}
