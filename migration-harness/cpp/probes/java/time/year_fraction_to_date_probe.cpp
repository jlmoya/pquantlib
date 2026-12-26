// migration-harness/cpp/probes/time/year_fraction_to_date_probe.cpp
// The dates that yearFractionToDate finds for the year fractions of dates and for times between two dates, half way
// too, and for times a few hundred epsilons away from them.

#include <ql/version.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual364.hpp>
#include <ql/time/daycounters/actual36525.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/actual366.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <ql/time/daycounters/business252.hpp>
#include <ql/time/daycounters/simpledaycounter.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/time/daycounters/thirty365.hpp>
#include <ql/time/daycounters/yearfractiontodate.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("time/year_fraction_to_date", QL_VERSION, "year_fraction_to_date_probe");
    const std::vector<std::pair<std::string, DayCounter>> counters = {
        {"Actual365Fixed", Actual365Fixed()},
        {"Actual365Fixed, no leap", Actual365Fixed(Actual365Fixed::NoLeap)},
        {"Actual360", Actual360()},
        {"Actual360, last day", Actual360(true)},
        {"Actual36525", Actual36525()},
        {"Actual364", Actual364()},
        {"Actual366, last day", Actual366(true)},
        {"ActualActual, ISDA", ActualActual(ActualActual::ISDA)},
        {"ActualActual, ISMA", ActualActual(ActualActual::ISMA)},
        {"ActualActual, AFB", ActualActual(ActualActual::AFB)},
        {"Business252", Business252()},
        {"Thirty360, USA", Thirty360(Thirty360::USA)},
        {"Thirty360, BondBasis", Thirty360(Thirty360::BondBasis)},
        {"Thirty360, European", Thirty360(Thirty360::European)},
        {"Thirty360, Italian", Thirty360(Thirty360::Italian)},
        {"Thirty360, German", Thirty360(Thirty360::German)},
        {"Thirty365", Thirty365()},
        {"SimpleDayCounter", SimpleDayCounter()}};
    const std::vector<Integer> epsilons = {-600, -400, -200, -60, 0, 60, 200, 400, 600};
    const std::vector<Real> parts = {0.0, 0.25, 0.5, 0.8};
    std::vector<Integer> days;
    for (Integer i = -60; i < 1200; i += (i < 100 ? 7 : 137))
        days.push_back(i);
    const Date reference(31, January, 2023);

    for (const auto& c : counters) {
        std::string found;
        for (const Integer i : days) {
            const Time t = c.second.yearFraction(reference, reference + i);
            const Time next = c.second.yearFraction(reference, reference + (i + 1));
            for (const Real p : parts)
                for (const Integer e : epsilons) {
                    const Time time = t + p * (next - t) + e * QL_EPSILON;
                    found += std::to_string(yearFractionToDate(c.second, reference, time) - reference) + " ";
                }
        }
        out.addCase(c.first, {{"reference", reference.serialNumber()}, {"days", days}, {"epsilons", epsilons}, {"parts", parts}},
                    found);
    }
    // In the default build it returns its argument.
    out.addCase("round to the start of the day", json::object(), roundToDayStart(reference).serialNumber());

    out.write();
    return 0;
}
