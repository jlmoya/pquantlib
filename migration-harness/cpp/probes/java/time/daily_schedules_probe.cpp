// migration-harness/cpp/probes/java/time/daily_schedules_probe.cpp
//
// Schedules with a tenor in days over many years, and how the null calendar counts days.

#include <ql/version.hpp>
#include "../common.hpp"

#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/schedule.hpp>

#include <string>
#include <vector>

using namespace jqml_harness;
using namespace QuantLib;

int main() {
    ReferenceWriter out("time/daily/schedules", QL_VERSION, "daily_schedules_probe");

    const Date start(16, September, 2015), end(17, September, 2045);
    const std::vector<std::pair<std::string, DateGeneration::Rule>> rules = {
        {"Backward", DateGeneration::Backward}, {"Forward", DateGeneration::Forward},
        {"Twentieth", DateGeneration::Twentieth}, {"CDS2015", DateGeneration::CDS2015}};
    for (const auto& rule : rules) {
        for (Integer days : {1, 10}) {
            for (BusinessDayConvention convention : {Following, Unadjusted}) {
                const Schedule schedule(start, end, days * Days, TARGET(), convention, convention, rule.second, false);
                long long checksum = 0, irregular = 0;
                for (const Date& d : schedule.dates())
                    checksum = (checksum * 31 + d.serialNumber()) % 1000000007LL;
                for (bool regular : schedule.isRegular())
                    irregular += regular ? 0 : 1;
                out.addCase(rule.first + ", " + std::to_string(days) + " days, " +
                                (convention == Following ? "adjusted" : "unadjusted"),
                            json{{"rule", rule.first}, {"days", days}, {"adjusted", convention == Following}},
                            json{{"size", schedule.size()}, {"second", schedule.date(1).serialNumber()},
                                 {"last but one", schedule.date(schedule.size() - 2).serialNumber()},
                                 {"checksum", checksum}, {"irregular", irregular}});
            }
        }
    }

    for (bool holiday : {false, true}) {
        Calendar calendar = NullCalendar();
        if (holiday) {
            calendar.addHoliday(start + 3);
            calendar.addHoliday(start - 3);
        }
        for (Integer days : {-100000, -4, -3, -2, 0, 2, 3, 4, 100000}) {
            json expected;
            try {
                expected = calendar.advance(start, days, Days).serialNumber();
            } catch (std::exception& e) {
                expected = std::string(e.what());
            }
            out.addCase(std::string(holiday ? "with holidays, " : "null calendar, ") + std::to_string(days) + " days",
                        json{{"holidays", holiday}, {"days", days}}, expected);
        }
    }
    out.write();
    return 0;
}
