// migration-harness/cpp/probes/v143_time_timegrid/probe.cpp
//
// The three constructors of TimeGrid (ql/timegrid.{hpp,cpp}, v1.43) where the
// number of steps between two mandatory times is rounded: halves go away from
// zero, and with no steps the smallest distance, the first time included, sets
// the step.
//
// Emits JSON on stdout, stored as references/v143/time/timegrid.json.

#include <iostream>
#include <vector>

#include <ql/timegrid.hpp>

#include <nlohmann/json.hpp>

using namespace QuantLib;
using json = nlohmann::json;

namespace {

    json grid(const TimeGrid& g) {
        std::vector<Real> dt;
        for (Size i = 0; i + 1 < g.size(); ++i)
            dt.push_back(g.dt(i));
        return {{"times", std::vector<Real>(g.begin(), g.end())}, {"dt", dt}, {"mandatory", g.mandatoryTimes()}};
    }

}

int main() {
    json out;

    json regular = json::array();
    for (const auto& [end, steps] : std::vector<std::pair<Time, Size>>{{1.0, 3}, {0.7, 7}, {2.3, 11}}) {
        json c = grid(TimeGrid(end, steps));
        c["end"] = end;
        c["steps"] = steps;
        regular.push_back(c);
    }
    out["regular"] = regular;

    const std::vector<std::vector<Time>> times = {
        {2.5, 10.0}, {0.5, 1.0, 3.5, 10.0}, {0.0, 0.25, 1.0}, {0.1, 1.0, 1.7}, {3.0}, {1.7, 0.4, 0.4, 2.9}};
    json mandatory = json::array();
    for (const auto& t : times) {
        for (const Size steps : {0, 1, 2, 5, 10, 20, 37}) {
            json c = grid(TimeGrid(t.begin(), t.end(), steps));
            c["input"] = t;
            c["steps"] = steps;
            mandatory.push_back(c);
        }
        json c = grid(TimeGrid(t.begin(), t.end()));
        c["input"] = t;
        c["steps"] = nullptr;
        mandatory.push_back(c);
    }
    out["mandatory"] = mandatory;

    std::cout << out.dump(1) << '\n';
    return 0;
}
