// migration-harness/cpp/probes/instruments/cat_risk_probe.cpp
// Simulated catastrophes: the paths up to the first event, which do not depend on the library of C++, and the refusals.

#include <ql/version.hpp>
#include <ql/experimental/catbonds/catrisk.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("instruments/cat_risk", QL_VERSION, "cat_risk_probe");
    const Date start(16, September, 2015);
    for (const auto& [years, end] : std::vector<std::pair<Real, Date>>{{0.5, Date(16, September, 2016)}, {1.0, Date(16, September, 2016)},
                                                                       {10.0, Date(16, September, 2016)}, {100.0, Date(16, September, 2018)},
                                                                       {500.0, Date(1, March, 2016)}, {10000.0, Date(16, September, 2016)}}) {
        const auto simulation = BetaRisk(100.0, years, 10.0, 15.0).newSimulation(start, end);
        std::vector<std::pair<Date, Real>> path;
        Size paths = 0;
        while (simulation->nextPath(path) && path.empty())
            ++paths;
        out.addCase("first event", {{"years", years}, {"end", end.serialNumber()}}, {paths, path.front().first.serialNumber()});
    }
    for (const auto& [name, maxLoss, mean, stdDev] : std::vector<std::tuple<std::string, Real, Real, Real>>{
             {"mean of the maximum", 100.0, 100.0, 15.0}, {"mean above the maximum", 100.0, 123456.7, 15.0}, {"wide", 100.0, 10.0, 30.0}, {"wider", 100.0, 10.0, 1234567.8}}) {
        json result;
        try {
            BetaRisk(maxLoss, 1.0, mean, stdDev);
        } catch (const std::exception& e) {
            result = e.what();
        }
        out.addCase("refusal", {{"case", name}, {"maximum", maxLoss}, {"mean", mean}, {"deviation", stdDev}}, result);
    }
    out.write();
    return 0;
}
