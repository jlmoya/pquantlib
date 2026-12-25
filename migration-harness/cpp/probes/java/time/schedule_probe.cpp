// migration-harness/cpp/probes/time/schedule_probe.cpp
//
// Dates and regular periods of rule-based schedules, with stubs, end-of-month dates and arguments C++ refuses.

#include <ql/version.hpp>
#include "../common.hpp"

#include <ql/settings.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/schedule.hpp>
#include <ql/utilities/dataformatters.hpp>

#include <sstream>
#include <string>
#include <vector>

using namespace jqml_harness;
using namespace QuantLib;

namespace {

    std::string iso(const Date& d) {
        std::ostringstream s;
        if (d != Date())
            s << io::iso_date(d);
        return s.str();
    }

}

int main() {
    ReferenceWriter out("time/schedule", QL_VERSION, "schedule_probe");
    Settings::instance().evaluationDate() = Date(15, January, 2018);

    const std::vector<std::pair<std::string, DateGeneration::Rule>> rules = {
        {"Backward", DateGeneration::Backward},
        {"Forward", DateGeneration::Forward},
        {"Zero", DateGeneration::Zero},
        {"ThirdWednesday", DateGeneration::ThirdWednesday},
        {"ThirdWednesdayInclusive", DateGeneration::ThirdWednesdayInclusive},
        {"Twentieth", DateGeneration::Twentieth},
        {"TwentiethIMM", DateGeneration::TwentiethIMM},
        {"OldCDS", DateGeneration::OldCDS},
        {"CDS", DateGeneration::CDS},
        {"CDS2015", DateGeneration::CDS2015}};
    const Date termination(29, May, 2020);
    const Date firstWednesday(21, March, 2018), lastWednesday(18, December, 2019);

    int k = 0;
    for (const auto& rule : rules) {
        for (const Date& effective : {Date(30, September, 2017), Date(28, February, 2018), Date()}) {
            // Only the backward rule finds a start date by itself.
            if (effective == Date() && rule.first != "Backward" && rule.first != "Forward")
                continue;
            for (const Period& tenor : {6 * Months, 6 * Weeks, 0 * Days}) {
                for (bool endOfMonth : {false, true}) {
                    const Date start = effective == Date() ? Date(31, May, 2018) : effective;
                    const std::vector<std::pair<Date, Date>> stubs = {
                        {Date(), Date()},
                        {firstWednesday, Date()},
                        {Date(), lastWednesday},
                        {firstWednesday, lastWednesday},
                        {start, termination},
                        {Date::endOfMonth(start + 6 * Months), Date(29, November, 2019)}};
                    for (const auto& stub : stubs) {
                        const BusinessDayConvention convention = k % 3 == 0 ? Unadjusted : ModifiedFollowing;
                        json expected;
                        try {
                            const Schedule schedule(effective, termination, tenor, TARGET(), convention, convention,
                                                    rule.second, endOfMonth, stub.first, stub.second);
                            std::string dates, regular;
                            for (const Date& d : schedule.dates())
                                dates += (dates.empty() ? "" : " ") + iso(d);
                            for (bool r : schedule.isRegular())
                                regular += r ? "1" : "0";
                            expected = json{{"dates", dates}, {"regular", regular}};
                        } catch (std::exception& e) {
                            expected = json{{"error", std::string(e.what()).substr(0, 60)}};
                        }
                        out.addCase("case_" + std::to_string(k++),
                                    json{{"effective", iso(effective)}, {"termination", iso(termination)},
                                         {"tenor", tenor.length()},
                                         {"unit", tenor.units() == Months ? "Months" :
                                                  tenor.units() == Weeks ? "Weeks" : "Days"},
                                         {"rule", rule.first}, {"endOfMonth", endOfMonth},
                                         {"adjusted", convention != Unadjusted},
                                         {"first", iso(stub.first)}, {"nextToLast", iso(stub.second)}},
                                    expected);
                    }
                }
            }
        }
    }
    out.write();
    return 0;
}
