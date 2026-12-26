// migration-harness/cpp/probes/time/time_messages_probe.cpp
// What the dates of futures and of the ECB, schedules, day counters and time grids refuse, and what they give for
// null dates and other corner cases.

#include <ql/version.hpp>
#include <ql/settings.hpp>
#include <ql/time/asx.hpp>
#include <ql/time/calendars/jointcalendar.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <ql/time/ecb.hpp>
#include <ql/time/imm.hpp>
#include <ql/time/schedule.hpp>
#include <ql/timegrid.hpp>
#include <ql/timeseries.hpp>
#include <functional>
#include <sstream>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    template <class T>
    std::string text(const T& t) {
        std::ostringstream s;
        s << t;
        return s.str();
    }
    json serials(const Schedule& s) {
        json r = json::array();
        for (const Date& d : s.dates())
            r.push_back(d.serialNumber());
        return r;
    }
}

int main() {
    ReferenceWriter out("time/time_messages", QL_VERSION, "time_messages_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto call = [&](const std::string& name, const std::function<json()>& f) {
        json e;
        try {
            e = {{"value", f()}};
        } catch (const Error& error) {
            e = {{"message", error.what()}};
        }
        out.addCase(name, json::object(), e);
    };

    const Date none;
    call("IMM next date", [&] { return IMM::nextDate(none).serialNumber(); });
    call("IMM next code", [&] { return IMM::nextCode(none, false); });
    call("IMM date", [&] { return IMM::date("X5", none).serialNumber(); });
    call("IMM code of another date", [&] { return IMM::code(today + 1); });
    call("ASX next date", [&] { return ASX::nextDate(none).serialNumber(); });
    call("ASX next code", [&] { return ASX::nextCode(none, false); });
    call("ASX date", [&] { return ASX::date("X5", none).serialNumber(); });
    call("ASX code of another date", [&] { return ASX::code(today + 1); });
    call("ECB next date", [&] { return ECB::nextDate(none).serialNumber(); });
    call("ECB next dates", [&] { return ECB::nextDates(none).size(); });
    call("ECB next code", [&] { return ECB::nextCode(none); });
    call("ECB date", [&] { return ECB::date("NOV15", none).serialNumber(); });
    call("ECB code", [&] { return ECB::code(Date(16, September, 2015)); });
    call("ECB code of the last date", [&] { return ECB::code(*ECB::knownDates().rbegin()); });
    call("ECB code of another date", [&] { return ECB::code(today + 1); });
    call("ECB code after the last date", [&] { return ECB::code(*ECB::knownDates().rbegin() + 1); });
    call("ECB code of the first date of all", [&] { return ECB::code(Date::minDate()); });
    call("ECB dates after the last date", [&] { return ECB::nextDates(*ECB::knownDates().rbegin()).size(); });
    for (const std::string& code : {"x5", "A5", "X", "X55", "Xx", "\xc2\xb2"}) {
        call("IMM code " + code, [&] { return IMM::date(code).serialNumber(); });
        call("ASX code " + code, [&] { return ASX::date(code).serialNumber(); });
    }
    for (const std::string& code : {"nov15", "NOV1", "NOX15", "NOV1X", "DEC99"}) {
        call("ECB code " + code, [&] { return ECB::date(code).serialNumber(); });
        call("ECB code after " + code, [&] { return ECB::nextCode(code); });
    }

    // schedules
    const Date start(16, September, 2015), end(18, September, 2019);
    const std::vector<DateGeneration::Rule> rules = {
        DateGeneration::Backward, DateGeneration::Forward, DateGeneration::Zero, DateGeneration::ThirdWednesday,
        DateGeneration::ThirdWednesdayInclusive, DateGeneration::Twentieth, DateGeneration::TwentiethIMM,
        DateGeneration::OldCDS, DateGeneration::CDS, DateGeneration::CDS2015};
    for (const auto rule : rules) {
        const auto schedule = [&](const Period& tenor, bool endOfMonth, const Date& first, const Date& last) {
            return serials(Schedule(start, end, tenor, TARGET(), Following, Following, rule, endOfMonth, first, last));
        };
        const std::string name = "schedule, " + text(rule) + ", ";
        call(name + "plain", [&] { return schedule(6 * Months, false, none, none); });
        call(name + "end of month", [&] { return schedule(6 * Months, true, none, none); });
        call(name + "first date", [&] { return schedule(6 * Months, false, Date(16, December, 2015), none); });
        call(name + "other first date", [&] { return schedule(6 * Months, false, Date(17, December, 2015), none); });
        call(name + "first date too late", [&] { return schedule(6 * Months, false, end + 1, none); });
        call(name + "next to last date", [&] { return schedule(6 * Months, false, none, Date(19, June, 2019)); });
        call(name + "other next to last date", [&] { return schedule(6 * Months, false, none, Date(20, June, 2019)); });
        call(name + "next to last date too early", [&] { return schedule(6 * Months, false, none, start - 1); });
        call(name + "no tenor", [&] { return schedule(0 * Months, false, none, none); });
        call(name + "negative tenor", [&] { return schedule(-6 * Months, false, none, none); });
    }
    call("schedule, one date left", [&] {
        return serials(Schedule(Date(19, September, 2015), Date(20, September, 2015), 1 * Years, TARGET(), Following,
                                Following, DateGeneration::Backward, false));
    });
    call("schedule, one date left, forward", [&] {
        return serials(Schedule(Date(19, September, 2015), Date(20, September, 2015), 1 * Years, TARGET(), Following,
                                Following, DateGeneration::Forward, false));
    });
    call("schedule, no end", [&] {
        return serials(Schedule(start, none, 1 * Years, TARGET(), Following, Following, DateGeneration::Forward, false));
    });
    call("schedule, no start", [&] {
        return serials(Schedule(none, end, 1 * Years, TARGET(), Following, Following, DateGeneration::Forward, false));
    });
    call("schedule, end before start", [&] {
        return serials(Schedule(end, start, 1 * Years, TARGET(), Following, Following, DateGeneration::Forward, false));
    });
    const std::vector<Date> dates = {start, start + 100, start + 200, start + 300};
    call("dates, two flags", [&] {
        return serials(Schedule(dates, NullCalendar(), Unadjusted, {}, {}, {}, {}, {true, true}));
    });
    call("no dates, one flag", [&] {
        return serials(Schedule(std::vector<Date>(), NullCalendar(), Unadjusted, {}, {}, {}, {}, {true}));
    });
    const Schedule plain(dates), flagged(dates, NullCalendar(), Unadjusted, {}, {}, {}, {}, {false, true, true});
    call("next date of today", [&] { return plain.nextDate(none).serialNumber(); });
    call("previous date of today", [&] { return plain.previousDate(none).serialNumber(); });
    for (const auto& s : {std::make_pair(std::string("plain"), plain), std::make_pair(std::string("flagged"), flagged)})
        for (const Integer days : {-1, 0, 100, 150, 299, 300, 301})
            for (const bool after : {true, false})
                call(s.first + (after ? " after " : " until ") + std::to_string(days), [&]() -> json {
                    const Schedule t = after ? s.second.after(start + days) : s.second.until(start + days);
                    json flags = json::array();
                    if (t.hasIsRegular())
                        for (const bool b : t.isRegular())
                            flags.push_back(b);
                    return {serials(t), flags, t.hasTerminationDateBusinessDayConvention()};
                });

    // Actual/Actual
    const ActualActual isma(ActualActual::ISMA);
    call("ISMA, no reference period", [&] { return isma.yearFraction(start, start + 100, start, start); });
    call("ISMA, reference period inside", [&] {
        return isma.yearFraction(start, start + 400, start + 100, start + 300);
    });
    for (const Integer years : {1, 2, 3, 5}) {
        const std::vector<Date> two = {start, start + years * Years, start + 2 * years * Years};
        const ActualActual scheduled(ActualActual::ISMA, Schedule(two, NullCalendar(), Unadjusted, Unadjusted,
                                                                  years * Years, DateGeneration::Backward, false,
                                                                  {true, true}));
        call("ISMA, periods of " + std::to_string(years) + " years", [&] {
            return scheduled.yearFraction(start + 10, start + 500);
        });
        call("ISMA, outside of periods of " + std::to_string(years) + " years", [&] {
            return scheduled.yearFraction(start - 10, start + 500);
        });
    }
    const ActualActual unsorted(ActualActual::ISMA,
                                Schedule({start, start + 300, start + 200, start + 400}, NullCalendar(), Unadjusted,
                                         Unadjusted, 3 * Months, DateGeneration::Backward, false, {true, true, true}));
    call("ISMA, dates not sorted", [&] { return unsorted.yearFraction(start + 10, start + 390); });

    // time grids
    const auto grid = [](const TimeGrid& g) {
        json r = json::object();
        r["times"] = std::vector<Time>(g.begin(), g.end());
        json dt = json::array();
        for (Size i = 0; i + 1 < g.size(); ++i)
            dt.push_back(g.dt(i));
        r["dt"] = dt;
        r["mandatory"] = g.mandatoryTimes();
        return r;
    };
    typedef std::vector<Time> Times;
    const std::vector<std::pair<std::string, Times>> lists = {
        {"none", {}}, {"zero", {0.0}}, {"negative", {1.0, -0.5}}, {"one", {2.0}}, {"three", {2.0, 0.5, 1.1}},
        {"with zero", {0.0, 1.0, 1.0, 3.0}}};
    for (const auto& l : lists) {
        call("grid, " + l.first, [&] { return grid(TimeGrid(l.second.begin(), l.second.end())); });
        for (const Size steps : {0, 1, 7})
            call("grid, " + l.first + ", " + std::to_string(steps) + " steps",
                 [&] { return grid(TimeGrid(l.second.begin(), l.second.end(), steps)); });
    }
    call("regular grid, no time", [&] { return grid(TimeGrid(0.0, 5)); });
    call("regular grid", [&] { return grid(TimeGrid(2.0, 5)); });
    call("regular grid, no steps", [&] { return grid(TimeGrid(2.0, 0)); });

    for (const Frequency f : {NoFrequency, Once, Annual, Semiannual, EveryFourthMonth, Quarterly, Bimonthly, Monthly,
                              EveryFourthWeek, Biweekly, Weekly, Daily, OtherFrequency})
        call("frequency " + std::to_string(Integer(f)), [&] { return text(f); });
    call("rules", [&] {
        json r = json::array();
        for (int i = DateGeneration::Backward; i <= DateGeneration::CDS2015; ++i)
            r.push_back(text(DateGeneration::Rule(i)));
        return r;
    });
    call("units", [&] {
        json r = json::array();
        for (int i = Days; i <= Microseconds; ++i)
            r.push_back(text(TimeUnit(i)));
        return r;
    });
    call("weekdays", [&] {
        json r = json::array();
        for (int i = Sunday; i <= Saturday; ++i)
            r.push_back(text(Weekday(i)));
        return r;
    });
    call("months", [&] {
        json r = json::array();
        for (int i = January; i <= December; ++i)
            r.push_back(text(Month(i)));
        return r;
    });
    call("first date of an empty series", [&] { return TimeSeries<Real>().firstDate().serialNumber(); });
    call("last date of an empty series", [&] { return TimeSeries<Real>().lastDate().serialNumber(); });
    call("joint calendar", [&] { return JointCalendar(TARGET(), UnitedStates(UnitedStates::Settlement), JoinBusinessDays).name(); });

    out.write();
    return 0;
}
