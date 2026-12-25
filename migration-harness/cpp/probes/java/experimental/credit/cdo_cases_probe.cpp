// migration-harness/cpp/probes/java/experimental/credit/cdo_cases_probe.cpp
// QuantLib::CDO on baskets with different names, before and after the start of the premium and at its end.

#include <ql/version.hpp>
#include <ql/experimental/credit/cdo.hpp>
#include <ql/experimental/credit/onefactorgaussiancopula.hpp>
#include <ql/experimental/credit/onefactorstudentcopula.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("experimental/credit/cdo_cases", QL_VERSION, "cdo_cases_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;

    struct Case {
        std::string name;
        Integer startMonths, endMonths; // from today
        Real attachment, detachment;
        std::vector<Real> nominals;
        bool seller;
        Real premium, upfront;
        Size buckets;
        Period step;
    };
    const Period decade(10, Years);
    const std::vector<Case> cases = {
        {"later start", 1, 25, 0.0, 0.2, {100.0, 50.0, 75.0}, true, 0.05, 0.01, 40, decade},
        {"start today", 0, 24, 0.1, 0.4, {100.0, 50.0, 75.0}, false, 0.05, 0.01, 40, decade},
        {"running", -9, 15, 0.1, 0.4, {100.0, 50.0}, true, 0.05, 0.01, 40, Period(1, Months)},
        {"running, bought", -9, 15, 0.0, 1.0, {100.0}, false, 0.05, 0.01, 40, Period(45, Days)},
        {"no premium", 0, 12, 0.0, 0.3, {100.0}, true, 0.0, 0.0, 20, decade},
        {"last date today", -24, 0, 0.0, 0.3, {100.0}, true, 0.05, 0.0, 20, decade},
        {"ended", -24, -1, 0.0, 0.3, {100.0}, true, 0.05, 0.0, 20, decade},
    };
    for (const bool student : {false, true})
        for (const Case& c : cases) {
            const auto correlation = ext::make_shared<SimpleQuote>(0.3);
            const Handle<Quote> quote(correlation);
            const Handle<OneFactorCopula> copula(
                student ? ext::shared_ptr<OneFactorCopula>(ext::make_shared<OneFactorStudentCopula>(quote, 5, 7, 10, 50))
                        : ext::shared_ptr<OneFactorCopula>(ext::make_shared<OneFactorGaussianCopula>(quote)));
            std::vector<Handle<DefaultProbabilityTermStructure>> basket;
            for (const Real rate : {0.01, 0.03, 0.02, 0.05})
                basket.emplace_back(ext::make_shared<FlatHazardRate>(today, rate, Actual365Fixed()));
            const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
            const Schedule schedule = MakeSchedule()
                                          .from(today + c.startMonths * Months)
                                          .to(today + c.endMonths * Months)
                                          .withTenor(3 * Months)
                                          .withCalendar(TARGET());
            CDO cdo(c.attachment, c.detachment, c.nominals, basket, copula, c.seller, schedule, c.premium, Actual360(), 0.4,
                    c.upfront, curve, c.buckets, c.step);
            json results = json::array();
            for (const Real rho : {0.3, 0.7}) {
                correlation->setValue(rho);
                json result = {{"expired", cdo.isExpired()},   {"npv", cdo.NPV()},
                               {"premium", cdo.premiumValue()}, {"protection", cdo.protectionValue()},
                               {"error", cdo.error()},          {"nominals", cdo.nominals()},
                               {"nominal", cdo.nominal()},      {"size", cdo.size()},
                               {"fair premium", cdo.fairPremium()}}; // C++ adds to lgd() without a first value
                if (cdo.isExpired())
                    for (const char* key : {"premium", "protection", "error", "fair premium"})
                        result.erase(key); // never set in C++
                results.push_back(result);
            }
            out.addCase(c.name,
                        {{"student", student},
                         {"start", c.startMonths},
                         {"end", c.endMonths},
                         {"attachment", c.attachment},
                         {"detachment", c.detachment},
                         {"nominals", c.nominals},
                         {"seller", c.seller},
                         {"premium", c.premium},
                         {"upfront", c.upfront},
                         {"buckets", c.buckets},
                         {"step", {c.step.length(), (int)c.step.units()}}},
                        results);
        }
    out.write();
    return 0;
}
