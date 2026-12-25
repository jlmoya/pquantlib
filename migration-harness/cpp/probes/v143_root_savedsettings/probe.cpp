// migration-harness/cpp/probes/v143_root_savedsettings/probe.cpp
//
// The evaluation date that a SavedSettings (ql/settings.cpp) leaves behind, and how often its observers hear of it.
// Dates that depend on the day of the run are written as "unset" and "today".
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/root/savedsettings.json.

#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <ql/patterns/observable.hpp>
#include <ql/settings.hpp>

using namespace QuantLib;

namespace {

    class Counter : public Observer {
      public:
        void update() override { ++count; }
        int count = 0;
    };

    void set(const std::string& what) {
        const std::map<std::string, Date> dates = {{"unset", Date()},
                                                   {"today", Date::todaysDate()},
                                                   {"2030-12-02", Date(2, December, 2030)},
                                                   {"2031-06-03", Date(3, June, 2031)}};
        if (what == "anchor")
            Settings::instance().anchorEvaluationDate();
        else if (what == "reset")
            Settings::instance().resetEvaluationDate();
        else if (what != "nothing")
            Settings::instance().evaluationDate() = dates.at(what);
    }

    std::string state() {
        const Date d = Settings::instance().evaluationDate().value();
        if (d == Date())
            return "unset";
        if (d == Date::todaysDate())
            return "today";
        return d == Date(2, December, 2030) ? "2030-12-02" : "2031-06-03";
    }

}

int main() {
    std::cout << "{\n  \"cases\": [";
    bool first = true;
    for (const std::string before : {"unset", "today", "2030-12-02"}) {
        for (const std::string inside : {"nothing", "unset", "today", "2031-06-03", "anchor", "reset"}) {
            Settings::instance().evaluationDate() = Date();
            set(before);
            Counter counter;
            counter.registerWith(Settings::instance().evaluationDate());
            int changes = 0;
            {
                SavedSettings saved;
                set(inside);
                changes = counter.count;
            }
            std::cout << (first ? "" : ",") << "\n    {\"before\": \"" << before << "\", \"inside\": \"" << inside
                      << "\", \"after\": \"" << state() << "\", \"notified_inside\": " << changes
                      << ", \"notified_by_restore\": " << counter.count - changes << "}";
            first = false;
        }
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
