// migration-harness/cpp/probes/java/termstructures/jumps_probe.cpp
// Reference values for the jumps of yield and default curves: which ones count, what is refused, and what happens to
// them when a curve moves with the evaluation date.

#include <ql/version.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/interpolatedhazardratecurve.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <cmath>
#include <string>
#include <vector>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015);

    // the value at a time, or what is said instead
    template <class F>
    json valueOf(const F& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
    }

    void add(ReferenceWriter& out, const std::string& name, const std::vector<json>& days,
             const std::vector<json>& values, const std::vector<Time>& times) {
        Settings::instance().evaluationDate() = today;
        const Actual365Fixed dc;
        std::vector<Handle<Quote>> jumps;
        std::vector<Date> dates;
        for (const json& v : values)
            jumps.emplace_back(v.is_null() ? ext::make_shared<SimpleQuote>() : ext::make_shared<SimpleQuote>(v.get<Real>()));
        for (const json& d : days)
            dates.push_back(today + d.get<Integer>());

        const std::vector<Date> nodes = {today, today + 3650};
        const std::vector<Rate> rates = {0.02, 0.03};
        const auto build = [&](auto make) {
            json result = json::array();
            try {
                const auto curve = make();
                for (const Time t : times)
                    result.push_back(valueOf([&] { return json(curve(t)); }));
            } catch (const std::exception& e) {
                return json(std::string(e.what()));
            }
            return result;
        };
        const json yield = build([&] {
            const auto c = ext::make_shared<InterpolatedZeroCurve<Linear>>(nodes, rates, dc, Calendar(), jumps, dates);
            return [c](Time t) { return c->discount(t); };
        });
        const json credit = build([&] {
            const auto c =
                ext::make_shared<InterpolatedHazardRateCurve<Linear>>(nodes, rates, dc, Calendar(), jumps, dates);
            return [c](Time t) { return c->survivalProbability(t); };
        });
        out.addCase(name, json{{"days", days}, {"values", values}, {"times", times}},
                    json{{"discount", yield}, {"survival", credit}});
    }
}

int main() {
    ReferenceWriter out("termstructures/jumps", QL_VERSION, "jumps_probe");
    const std::vector<Time> times = {0.0, 0.25, 1.0, 1.5, 6.0};
    add(out, "none", {}, {}, times);
    add(out, "in the past", {-30}, {0.99}, times);
    add(out, "on the reference date", {0}, {0.99}, times);
    add(out, "at the time asked for", {365}, {0.99}, times);
    add(out, "inside", {180}, {0.99}, times);
    add(out, "not sorted", {1825, 365, -5, 200}, {0.90, 0.95, 0.5, 0.97}, times);
    add(out, "turns of the year", {}, {0.99, 0.98, 0.97}, times);
    add(out, "up", {100, 400}, {0.99, 1.01}, times);
    add(out, "one", {100}, {1.0}, times);
    add(out, "zero", {100, 400}, {0.99, 0.0}, times);
    add(out, "negative", {100, 200, 400}, {0.99, 0.98, -0.25}, times);
    add(out, "empty", {400, 100}, {0.99, nullptr}, times);
    add(out, "empty in the past", {-1, 100}, {nullptr, 0.99}, times);
    add(out, "too few dates", {100}, {0.99, 0.98}, times);
    add(out, "too many dates", {100, 200}, {0.99}, times);
    std::vector<json> many(12, 0.99), days;
    many[11] = 0.0;
    for (Integer i = 0; i < 12; ++i)
        days.push_back(100 + i);
    add(out, "twelfth", days, many, times);

    // a curve that moves: jumps that it was given keep their dates, those of the turns of the year too
    for (const bool given : {true, false}) {
        Settings::instance().evaluationDate() = today;
        const std::vector<Handle<Quote>> jumps = {Handle<Quote>(ext::make_shared<SimpleQuote>(0.98)),
                                                  Handle<Quote>(ext::make_shared<SimpleQuote>(0.96))};
        const std::vector<Date> dates = given ? std::vector<Date>{today + 100, today + 40} : std::vector<Date>();
        class Hazard : public HazardRateStructure {
          public:
            Hazard(const std::vector<Handle<Quote>>& jumps, const std::vector<Date>& dates)
            : HazardRateStructure(0, NullCalendar(), Actual365Fixed(), jumps, dates) {}
            Date maxDate() const override { return Date::maxDate(); }
            Real hazardRateImpl(Time) const override { return 0.02; }
            Probability survivalProbabilityImpl(Time t) const override { return std::exp(-0.02 * t); }
        };
        const Hazard curve(jumps, dates);
        json steps = json::array();
        for (const Integer days : {0, 40, 60, 110, 500}) {
            Settings::instance().evaluationDate() = today + days;
            json serials = json::array(), survival = json::array();
            for (const Date& d : curve.jumpDates())
                serials.push_back(d.serialNumber());
            for (const Time t : times)
                survival.push_back(curve.survivalProbability(t));
            steps.push_back(json{{"days", days}, {"jump_dates", serials}, {"jump_times", curve.jumpTimes()},
                                 {"survival", survival}});
        }
        out.addCase(given ? "moving/given" : "moving/turns of the year", json{{"times", times}}, steps);
    }
    out.write();
    return 0;
}
