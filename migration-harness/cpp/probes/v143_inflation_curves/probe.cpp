// migration-harness/cpp/probes/v143_inflation_curves/probe.cpp
//
// Helpers for zero-coupon inflation swaps, and the piecewise inflation curves while their market changes:
// quotes, fixings, seasonality, the nominal curve and the evaluation date.
//
// Emits JSON on stdout; stored as references/v143/inflation/curves.json.

#include <ql/cashflows/zeroinflationcashflow.hpp>
#include <ql/indexes/inflation/aucpi.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/inflationhelpers.hpp>
#include <ql/termstructures/inflation/piecewiseyoyinflationcurve.hpp>
#include <ql/termstructures/inflation/piecewisezeroinflationcurve.hpp>
#include <ql/termstructures/inflation/seasonality.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>

#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using namespace QuantLib;
using json = nlohmann::ordered_json;

namespace {

const Date today(4, February, 2026), later(20, March, 2026);

json tried(const std::function<json()>& f) {
    try {
        return f();
    } catch (std::exception& e) {
        return json{{"error", e.what()}};
    }
}

class Flag : public Observer {
  public:
    void update() override { up = true; }
    bool up = false;
};

json serial(const Date& d) { return d == Date() ? json() : json(d.serialNumber()); }

void store(InflationIndex& index) {
    index.clearFixings();
    for (Integer m = 0; m < 24; m += 12 / index.frequency())
        index.addFixing(Date(1, January, 2024) + m * Months, 120.0 + 0.25 * m);
}

// --- the helper alone ---

json helpers() {
    json out = json::array();
    const auto euhicp = ext::make_shared<EUHICP>();
    const auto aucpi = ext::make_shared<AUCPI>(Quarterly, false);
    for (const auto& index : std::vector<ext::shared_ptr<ZeroInflationIndex>>{euhicp, aucpi}) {
        for (const Date& start : {Date(), Date(6, February, 2026), Date(20, February, 2026)}) {
            for (const Date& end : {Date(6, February, 2028), Date(20, March, 2031)}) {
                for (const Integer lag : {1, 3, 6}) {
                    for (const bool linear : {false, true}) {
                        for (const std::string pillar : {"last", "maturity", "custom", "custom_early", "custom_late"}) {
                            if (!linear && pillar != "last" && pillar != "custom_late")
                                continue;
                            Settings::instance().evaluationDate() = today;
                            store(*index);
                            const Date observed = inflationPeriod(end - lag * Months, index->frequency()).first;
                            const Date custom = pillar == "custom" ? observed + 7 :
                                                pillar == "custom_early" ? observed - 1 :
                                                pillar == "custom_late" ? observed + 200 : Date();
                            const auto choice = pillar == "last" ? Pillar::LastRelevantDate :
                                                pillar == "maturity" ? Pillar::MaturityDate : Pillar::CustomDate;
                            json row{{"index", index->familyName()},
                                     {"start", serial(start)},
                                     {"end", serial(end)},
                                     {"lag", lag},
                                     {"linear", linear},
                                     {"pillar", pillar},
                                     {"custom", serial(custom)}};
                            row["helper"] = tried([&] {
                                const Handle<Quote> quote(ext::make_shared<SimpleQuote>(0.02));
                                const auto type = linear ? CPI::Linear : CPI::Flat;
                                const DayCounter dayCounter = Thirty360(Thirty360::BondBasis);
                                const auto helper = start == Date() ?
                                    ext::make_shared<ZeroCouponInflationSwapHelper>(
                                        quote, lag * Months, end, TARGET(), ModifiedFollowing, dayCounter, index,
                                        type, choice, custom) :
                                    ext::make_shared<ZeroCouponInflationSwapHelper>(
                                        quote, lag * Months, start, end, TARGET(), ModifiedFollowing, dayCounter,
                                        index, type, choice, custom);
                                json seen{{"dates",
                                           {serial(helper->earliestDate()), serial(helper->latestDate()),
                                            serial(helper->pillarDate()), serial(helper->maturityDate()),
                                            serial(helper->latestRelevantDate())}},
                                          {"swap_start", serial(helper->swap()->startDate())}};
                                seen["without_curve"] = tried([&] { return json(helper->impliedQuote()); });
                                ZeroInflationCurve curve(today, {Date(1, October, 2025), Date(1, January, 2029),
                                                                 Date(1, January, 2034)},
                                                         {0.019, 0.022, 0.026}, index->frequency(), Actual365Fixed());
                                helper->setTermStructure(&curve);
                                seen["implied"] = tried([&] { return json(helper->impliedQuote()); });
                                seen["error"] = tried([&] { return json(helper->quoteError()); });
                                Flag flag;
                                flag.registerWith(helper);
                                index->addFixing(Date(1, October, 2025), 126.5, true);
                                seen["fixing_notified"] = flag.up;
                                seen["after_fixing"] = tried([&] { return json(helper->impliedQuote()); });
                                flag.up = false;
                                Settings::instance().evaluationDate() = later;
                                seen["date_notified"] = flag.up;
                                seen["later_start"] = serial(helper->swap()->startDate());
                                seen["later_pillar"] = serial(helper->pillarDate());
                                seen["later_implied"] = tried([&] { return json(helper->impliedQuote()); });
                                seen["index_untouched"] = index->zeroInflationTermStructure().empty();
                                return seen;
                            });
                            out.push_back(row);
                        }
                    }
                }
            }
        }
    }
    return out;
}

// --- the curves ---

template <class Curve>
json look(const Curve& curve, Flag& flag, const std::function<Rate(const Date&)>& rate) {
    json out{{"notified", flag.up}};
    flag.up = false;
    try {
        for (const Date& d : curve.dates())
            out["dates"].push_back(d.serialNumber());
        out["data"] = curve.data();
        out["times"] = curve.times();
        out["max_date"] = curve.maxDate().serialNumber();
        out["base_date"] = curve.baseDate().serialNumber();
        for (const Date& d : {Date(15, November, 2026), Date(1, June, 2028), Date(1, November, 2030)})
            out["rates"].push_back(rate(d));
    } catch (std::exception& e) {
        out["error"] = e.what();
    }
    return out;
}

struct Quotes {
    std::vector<ext::shared_ptr<SimpleQuote>> quotes;
    explicit Quotes(const std::vector<Real>& values) {
        for (Real v : values)
            quotes.push_back(ext::make_shared<SimpleQuote>(v));
    }
    Handle<Quote> operator[](Size i) const { return Handle<Quote>(quotes[i]); }
};

const std::vector<Integer> years{1, 2, 5, 10};

std::vector<Rate> monthly() { // a factor for each month
    return {1.003, 1.001, 0.999, 1.002, 1.0, 0.998, 0.997, 1.001, 1.002, 0.999, 1.0, 0.998};
}

template <class I>
json zeroCurve(const std::string& name, bool started, bool linear, bool followsFixings) {
    Settings::instance().evaluationDate() = today;
    const auto index = ext::make_shared<EUHICP>();
    store(*index);
    Quotes quotes({0.0205, 0.0215, 0.0225, 0.0235});
    const Date start(6, February, 2026);
    std::vector<ext::shared_ptr<BootstrapHelper<ZeroInflationTermStructure>>> instruments;
    const auto type = linear ? CPI::Linear : CPI::Flat;
    const DayCounter dayCounter = Thirty360(Thirty360::BondBasis);
    for (Size i = 0; i < years.size(); ++i) {
        const Date end = start + years[i] * Years;
        instruments.push_back(started ?
            ext::make_shared<ZeroCouponInflationSwapHelper>(quotes[i], 3 * Months, start, end, TARGET(),
                                                            ModifiedFollowing, dayCounter, index, type) :
            ext::make_shared<ZeroCouponInflationSwapHelper>(quotes[i], 3 * Months, end, TARGET(),
                                                            ModifiedFollowing, dayCounter, index, type));
    }
    using Curve = PiecewiseZeroInflationCurve<I>;
    const I interpolator = [] {
        if constexpr (std::is_same_v<I, Cubic>)
            return Cubic(CubicInterpolation::Spline, false, CubicInterpolation::SecondDerivative, 0.0,
                         CubicInterpolation::SecondDerivative, 0.0);
        else
            return I();
    }();
    const auto curve = followsFixings ?
        ext::make_shared<Curve>(today, std::function<Date()>([=] { return index->lastFixingDate(); }), Monthly,
                                Actual365Fixed(), instruments, ext::shared_ptr<Seasonality>(), 1.0e-14, interpolator) :
        ext::make_shared<Curve>(today, Date(1, November, 2025), Monthly, Actual365Fixed(), instruments,
                                ext::shared_ptr<Seasonality>(), 1.0e-14, interpolator);
    Flag flag;
    flag.registerWith(curve);
    json steps = json::array();
    const auto step = [&](const std::string& what, const std::function<void()>& change) {
        change();
        json seen = look(*curve, flag, [&](const Date& d) { return curve->zeroRate(d); });
        json row{{"step", what}};
        row.update(seen);
        steps.push_back(row);
    };
    step("built", [] {});
    step("quote", [&] { quotes.quotes[1]->setValue(0.0221); });
    step("fixing", [&] { index->addFixing(Date(1, November, 2025), 125.9, true); });
    step("new fixing", [&] { index->addFixing(Date(1, January, 2026), 126.25); });
    step("bad quote", [&] { quotes.quotes[2]->setValue(-1.5); });
    step("good quote", [&] { quotes.quotes[2]->setValue(0.0229); });
    step("seasonality", [&] {
        curve->setSeasonality(ext::make_shared<MultiplicativePriceSeasonality>(
            Date(1, January, 2024), Monthly, monthly()));
    });
    step("no seasonality", [&] { curve->setSeasonality(ext::shared_ptr<Seasonality>()); });
    step("date", [] { Settings::instance().evaluationDate() = later; });
    step("quote later", [&] { quotes.quotes[0]->setValue(0.0199); });
    step("no quote", [&] { quotes.quotes[3]->reset(); });
    return {{"name", name},     {"started", started}, {"linear", linear}, {"follows_fixings", followsFixings},
            {"steps", steps}};
}

template <class I>
json yoyCurve(const std::string& name, bool started, bool linear) {
    Settings::instance().evaluationDate() = today;
    const auto index = ext::make_shared<YYEUHICP>();
    index->clearFixings();
    for (Integer m = 0; m < 24; ++m)
        index->addFixing(Date(1, January, 2024) + m * Months, 0.019 + 0.0001 * m);
    Quotes quotes({0.0205, 0.0215, 0.0225, 0.0235});
    const auto rate = ext::make_shared<SimpleQuote>(0.03);
    const Handle<YieldTermStructure> nominal(
        ext::make_shared<FlatForward>(0, NullCalendar(), Handle<Quote>(rate), Actual365Fixed()));
    const Date start(6, February, 2026);
    std::vector<ext::shared_ptr<BootstrapHelper<YoYInflationTermStructure>>> instruments;
    const auto type = linear ? CPI::Linear : CPI::Flat;
    const DayCounter dayCounter = Thirty360(Thirty360::BondBasis);
    for (Size i = 0; i < years.size(); ++i) {
        const Date end = start + years[i] * Years;
        instruments.push_back(started ?
            ext::make_shared<YearOnYearInflationSwapHelper>(quotes[i], 3 * Months, start, end, TARGET(),
                                                            ModifiedFollowing, dayCounter, index, type, nominal) :
            ext::make_shared<YearOnYearInflationSwapHelper>(quotes[i], 3 * Months, end, TARGET(),
                                                            ModifiedFollowing, dayCounter, index, type, nominal));
    }
    const I interpolator = [] {
        if constexpr (std::is_same_v<I, Cubic>)
            return Cubic(CubicInterpolation::Spline, false, CubicInterpolation::SecondDerivative, 0.0,
                         CubicInterpolation::SecondDerivative, 0.0);
        else
            return I();
    }();
    const auto curve = ext::make_shared<PiecewiseYoYInflationCurve<I>>(
        today, Date(1, November, 2025), 0.0197, Monthly, Actual365Fixed(), instruments,
        ext::shared_ptr<Seasonality>(), 1.0e-12, interpolator);
    Flag flag;
    flag.registerWith(curve);
    json steps = json::array();
    const auto step = [&](const std::string& what, const std::function<void()>& change) {
        change();
        json seen = look(*curve, flag, [&](const Date& d) { return curve->yoyRate(d); });
        json row{{"step", what}};
        row.update(seen);
        steps.push_back(row);
    };
    step("built", [] {});
    step("quote", [&] { quotes.quotes[1]->setValue(0.0221); });
    step("nominal", [&] { rate->setValue(0.05); });
    step("fixing", [&] { index->addFixing(Date(1, December, 2025), 0.0216, true); });
    step("bad quote", [&] { quotes.quotes[2]->setValue(-1.5); });
    step("good quote", [&] { quotes.quotes[2]->setValue(0.0229); });
    step("date", [] { Settings::instance().evaluationDate() = later; });
    step("quote later", [&] { quotes.quotes[0]->setValue(0.0199); });
    step("no quote", [&] { quotes.quotes[3]->reset(); });
    return {{"name", name}, {"started", started}, {"linear", linear}, {"steps", steps}};
}

}

int main() {
    json out;
    out["probe"] = "v143_inflation_curves";
    out["helpers"] = helpers();
    for (const bool started : {false, true}) {
        for (const bool linear : {false, true}) {
            for (const bool followsFixings : {false, true}) {
                out["zero_curves"].push_back(zeroCurve<Linear>("linear", started, linear, followsFixings));
                out["zero_curves"].push_back(zeroCurve<Cubic>("spline", started, linear, followsFixings));
            }
            out["yoy_curves"].push_back(yoyCurve<Linear>("linear", started, linear));
            out["yoy_curves"].push_back(yoyCurve<Cubic>("spline", started, linear));
        }
    }
    out["empty"] = {
        {"zero", tried([] {
             return json(PiecewiseZeroInflationCurve<Linear>(today, Date(1, November, 2025), Monthly,
                                                             Actual365Fixed(), {}).maxDate().serialNumber());
         })},
        {"yoy", tried([] {
             return json(PiecewiseYoYInflationCurve<Linear>(today, Date(1, November, 2025), 0.02, Monthly,
                                                            Actual365Fixed(), {}).maxDate().serialNumber());
         })}};
    std::cout << out.dump(1) << '\n';
    return 0;
}
