// migration-harness/cpp/probes/v143_ts_optionletsmile/probe.cpp
//
// StrippedOptionlet, its adapter and both strippers after a change of a quote, of the curve and of the evaluation
// date, and the smile sections of the optionlet structures.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/ts/optionletsmile.json.

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolcurve.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolsurface.hpp>
#include <ql/termstructures/volatility/optionlet/capletvariancecurve.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper1.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper2.hpp>
#include <ql/termstructures/volatility/optionlet/spreadedoptionletvol.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionlet.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionletadapter.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <iostream>
#include <nlohmann/json.hpp>

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    const Date today(15, January, 2026);
    const std::vector<Rate> queried{0.005, 0.01, 0.018, 0.03, 0.044, 0.07};

    template <class F>
    json value(const F& f) {
        try {
            const Real x = f();
            return x == Null<Real>() ? json(nullptr) : json(x);
        } catch (const Error&) {
            return "throws";
        }
    }

    json smile(const ext::shared_ptr<SmileSection>& s) {
        json vols = json::array(), variances = json::array();
        for (Rate k : queried) {
            vols.push_back(value([&] { return s->volatility(k); }));
            variances.push_back(value([&] { return s->variance(k); }));
        }
        return {{"exercise_time", s->exerciseTime()},
                {"atm_level", value([&] { return s->atmLevel(); })},
                {"volatility_type", s->volatilityType() == Normal ? "Normal" : "ShiftedLognormal"},
                {"shift", s->shift()},
                {"day_counter", s->dayCounter().name()},
                {"option_price", value([&] { return s->optionPrice(0.03); })},
                {"volatilities", vols},
                {"variances", variances}};
    }

    template <class F>
    json smileOrThrows(const F& f) {
        try {
            return smile(f());
        } catch (const Error&) {
            return "throws";
        }
    }

    json structure(const OptionletVolatilityStructure& v) {
        json vols = json::array();
        for (Time t : {0.1, 0.6, 1.0, 1.7, 2.9})
            for (Rate k : queried)
                vols.push_back({t, k, value([&] { return v.volatility(t, k, true); })});
        return {{"reference_date", v.referenceDate().serialNumber()},
                {"max_date", v.maxDate().serialNumber()},
                {"volatilities", vols},
                {"smile_at_1.3", smile(v.smileSection(1.3, true))},
                {"smile_at_0", smileOrThrows([&] { return v.smileSection(0.0, true); })},
                {"smile_at_18_months", smile(v.smileSection(18 * Months, true))},
                {"smile_after_400_days", smile(v.smileSection(v.referenceDate() + 400, true))},
                {"smile_at_40_years", smileOrThrows([&] { return v.smileSection(40.0); })}};
    }

    json stripped(const StrippedOptionletBase& s) {
        json strikes = json::array(), vols = json::array(), dates = json::array();
        for (Size i = 0; i < s.optionletMaturities(); ++i) {
            strikes.push_back(s.optionletStrikes(i));
            vols.push_back(s.optionletVolatilities(i));
            dates.push_back(s.optionletFixingDates()[i].serialNumber());
        }
        return {{"strikes", strikes},
                {"volatilities", vols},
                {"fixing_dates", dates},
                {"fixing_times", s.optionletFixingTimes()},
                {"atm_rates", s.atmOptionletRates()}};
    }

    std::vector<std::vector<Handle<Quote>>> quotes(Size rows, Size columns, Real scale,
                                                   ext::shared_ptr<SimpleQuote>& changing, Real slope = 1.0) {
        std::vector<std::vector<Handle<Quote>>> result(rows);
        for (Size i = 0; i < rows; ++i)
            for (Size j = 0; j < columns; ++j) {
                const auto q = ext::make_shared<SimpleQuote>(
                    scale * (0.24 + slope * (-0.012 * Real(i) + 0.002 * Real(i * i)) - 0.02 * Real(j) + 0.006 * Real(j * j)));
                if (i == 1 && j == 1)
                    changing = q;
                result[i].emplace_back(q);
            }
        return result;
    }

    template <class F>
    bool throws(const F& f) {
        try {
            f();
            return false;
        } catch (const Error&) {
            return true;
        }
    }
}

int main() {
    const Calendar calendar = TARGET();
    const DayCounter dc = Actual365Fixed();
    json result;

    // containers with strikes by date or for all dates; two and three strikes get another spline than four and more
    struct Case { std::string name; std::vector<Rate> strikes; bool byDate; VolatilityType type; Real shift, scale; };
    for (const Case& c : std::vector<Case>{{"two_strikes", {0.01, 0.04}, false, ShiftedLognormal, 0.0, 1.0},
                                           {"three_strikes", {0.01, 0.03, 0.05}, false, ShiftedLognormal, 0.02, 1.0},
                                           {"five_strikes", {0.01, 0.02, 0.03, 0.04, 0.06}, false, Normal, 0.0, 0.04},
                                           {"by_date", {0.01, 0.02, 0.03, 0.04}, true, ShiftedLognormal, 0.0, 1.0}}) {
        Settings::instance().evaluationDate() = today;
        const auto rate = ext::make_shared<SimpleQuote>(0.028);
        const auto index = ext::make_shared<Euribor6M>(Handle<YieldTermStructure>(
            ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed())));
        const std::vector<Date> dates{Date(15, July, 2026), Date(15, January, 2027), Date(17, January, 2028)};
        std::vector<std::vector<Rate>> strikes(dates.size(), c.strikes);
        if (c.byDate)
            for (Size i = 0; i < strikes.size(); ++i)
                for (Rate& k : strikes[i])
                    k += 0.003 * Real(i);
        ext::shared_ptr<SimpleQuote> changing;
        const auto q = quotes(dates.size(), c.strikes.size(), c.scale, changing);
        const auto s = c.byDate ? ext::make_shared<StrippedOptionlet>(2, calendar, Following, index, dates, strikes, q,
                                                                      dc, c.type, c.shift) :
                                  ext::make_shared<StrippedOptionlet>(2, calendar, Following, index, dates, c.strikes,
                                                                      q, dc, c.type, c.shift);
        const StrippedOptionletAdapter adapter(s);
        json states;
        const auto record = [&](const std::string& name) {
            states[name] = {{"container", stripped(*s)}, {"adapter", structure(adapter)}};
        };
        record("start");
        changing->setValue(0.3 * c.scale);
        record("quote");
        rate->setValue(0.035);
        record("rate");
        Settings::instance().evaluationDate() = Date(10, March, 2026);
        record("date");
        result["containers"][c.name] = states;
    }

    // strippers that follow the quotes of their surface and curve, the rate and the evaluation date
    for (bool second : {false, true}) {
        Settings::instance().evaluationDate() = today;
        const auto rate = ext::make_shared<SimpleQuote>(0.028);
        const auto index = ext::make_shared<Euribor6M>(Handle<YieldTermStructure>(
            ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed())));
        const std::vector<Period> tenors{1 * Years, 2 * Years, 3 * Years};
        ext::shared_ptr<SimpleQuote> changing;
        const auto surface = ext::make_shared<CapFloorTermVolSurface>(
            0, calendar, Following, tenors, std::vector<Rate>{0.01, 0.02, 0.03, 0.04}, quotes(3, 4, 1.0, changing, 0.2),
            dc);
        const auto first = ext::make_shared<OptionletStripper1>(surface, index);
        const auto atm = ext::make_shared<SimpleQuote>(0.21);
        const std::vector<Handle<Quote>> atmQuotes{Handle<Quote>(ext::make_shared<SimpleQuote>(0.22)),
                                                   Handle<Quote>(atm)};
        ext::shared_ptr<OptionletStripper> s = first;
        if (second)
            s = ext::make_shared<OptionletStripper2>(
                first, Handle<CapFloorTermVolCurve>(ext::make_shared<CapFloorTermVolCurve>(
                           0, calendar, Following, std::vector<Period>{1 * Years, 2 * Years}, atmQuotes, dc)));
        const StrippedOptionletAdapter adapter(s);
        json states;
        const auto record = [&](const std::string& name) {
            // the pillars of the curve lag one change behind the evaluation date, so its last one can be too late
            try {
                states[name] = {{"container", stripped(*s)}, {"adapter", structure(adapter)}};
            } catch (const Error&) {
                states[name] = "throws";
            }
        };
        record("start");
        changing->setValue(0.228);
        record("quote");
        atm->setValue(0.23);
        record("atm_quote");
        rate->setValue(0.031);
        record("rate");
        Settings::instance().evaluationDate() = Date(10, March, 2026);
        record("date");
        Settings::instance().evaluationDate() = Date(11, March, 2026);
        record("next_date");
        result["strippers"][second ? "second" : "first"] = states;
    }

    // the other structures
    Settings::instance().evaluationDate() = today;
    const auto constant = ext::make_shared<ConstantOptionletVolatility>(today, calendar, Following, 0.2, Actual360(),
                                                                        Normal, 0.0);
    const auto moving = ext::make_shared<ConstantOptionletVolatility>(2, calendar, Following, 0.2, dc,
                                                                      ShiftedLognormal, 0.01);
    CapletVarianceCurve variance(today, {today + 200, today + 600, today + 1500}, {0.2, 0.22, 0.19}, dc, Normal, 0.0);
    ext::shared_ptr<SimpleQuote> unused;
    const auto adapter = ext::make_shared<StrippedOptionletAdapter>(ext::make_shared<StrippedOptionlet>(
        0, calendar, Following, ext::make_shared<Euribor6M>(), std::vector<Date>{today + 180, today + 700},
        std::vector<Rate>{0.01, 0.02, 0.03, 0.05}, quotes(2, 4, 1.0, unused), dc, ShiftedLognormal, 0.01));
    const auto spread = ext::make_shared<SimpleQuote>(-0.05);
    const auto spreaded = ext::make_shared<SpreadedOptionletVolatility>(
        Handle<OptionletVolatilityStructure>(adapter), Handle<Quote>(spread));
    const auto held = spreaded->smileSection(1.3, true);
    const json before = smile(held);
    spread->setValue(-0.3);
    const json negative = smile(held);
    spread->setValue(0.01);
    const auto tenorSmile = [&](const OptionletVolatilityStructure& v) {
        return json{{"smile_at_1.3", smile(v.smileSection(1.3, true))},
                    {"smile_after_400_days", smile(v.smileSection(v.referenceDate() + 400, true))},
                    {"reference_date_after_400_days", value([&] {
                         return Real(v.smileSection(v.referenceDate() + 400, true)->referenceDate().serialNumber());
                     })},
                    {"smile_at_200_years", smileOrThrows([&] { return v.smileSection(200.0); })}};
    };
    result["structures"] = {{"constant", tenorSmile(*constant)},
                            {"constant_moving", tenorSmile(*moving)},
                            {"variance_curve", tenorSmile(variance)},
                            {"spreaded", tenorSmile(*spreaded)},
                            {"spreaded_held", before},
                            {"spreaded_below_zero", negative}};

    const auto build = [&](const std::vector<Date>& dates, const std::vector<std::vector<Rate>>& strikes, Size rows,
                           Size columns, bool evaluate) {
        return throws([&] {
            const auto s = ext::make_shared<StrippedOptionlet>(0, calendar, Following, ext::make_shared<Euribor6M>(),
                                                               dates, strikes, quotes(rows, columns, 1.0, unused), dc);
            const StrippedOptionletAdapter a(s);
            if (evaluate)
                a.volatility(0.5, 0.01, true);
        });
    };
    const std::vector<Date> two{today + 100, today + 300};
    const std::vector<Rate> k{0.01, 0.02};
    result["throws"] = {{"good", build(two, {k, k}, 2, 2, true)},
                        {"no_dates", build({}, {}, 0, 2, false)},
                        {"rows", build(two, {k, k}, 3, 2, false)},
                        {"columns", build(two, {k, k}, 2, 3, false)},
                        {"strike_rows", build(two, {k}, 2, 2, false)},
                        {"equal_strikes", build(two, {k, {0.02, 0.02}}, 2, 2, false)},
                        {"equal_dates", build({today + 100, today + 100}, {k, k}, 2, 2, false)},
                        {"first_date_today", build({today, today + 100}, {k, k}, 2, 2, false)},
                        {"one_strike", build(two, {{0.01}, {0.01}}, 2, 1, false)},
                        {"one_strike_evaluated", build(two, {{0.01}, {0.01}}, 2, 1, true)},
                        {"one_date", build({today + 100}, {k}, 1, 2, false)},
                        {"one_date_evaluated", build({today + 100}, {k}, 1, 2, true)}};
    std::cout.precision(17);
    std::cout << result.dump(1) << "\n";
}
