// Whether a default event has occurred: with and without a reference date, and with the settings for events on that date.
// And its settlement: the date, the recovery rates, and what is refused.

#include <ql/version.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/experimental/credit/defaultevent.hpp>
#include <ql/settings.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/experimental/credit/default/event", QL_VERSION, "default_event_probe");
    const Date day(15, January, 2024);
    const DefaultEvent event(day, DefaultType(AtomicDefault::Bankruptcy, Restructuring::NoRestructuring), EURCurrency(), SeniorSec);
    for (const Integer today : {-1, 0, 1})
        for (const bool included : {false, true}) {
            Settings::instance().evaluationDate() = day + today;
            Settings::instance().includeReferenceDateEvents() = included;
            json occurred = json::array();
            for (const auto& includeRefDate : {std::optional<bool>(), std::optional<bool>(false), std::optional<bool>(true)}) {
                json row = json::array({event.hasOccurred(Date(), includeRefDate)});
                for (const Integer ref : {-1, 0, 1})
                    row.push_back(event.hasOccurred(day + ref, includeRefDate));
                occurred.push_back(row);
            }
            out.addCase("today " + std::to_string(today) + (included ? " included" : ""),
                        {{"today", today}, {"included", included}}, occurred);
        }

    Settings::instance().evaluationDate() = day;
    Settings::instance().includeReferenceDateEvents() = false;
    const std::vector<Seniority> seniorities = {SecDom, SnrFor, SubLT2, JrSubT2, PrefT1};
    const auto rate = [](Real r) { return r == Null<Real>() ? json(nullptr) : json(r); };
    const auto add = [&](const std::string& name, const std::function<DefaultEvent()>& make) {
        json expected;
        try {
            const DefaultEvent e = make();
            json recoveries = json::array(), settled = json::array();
            for (const Seniority s : seniorities) {
                recoveries.push_back(rate(e.recoveryRate(s)));
                settled.push_back(rate(e.settlement().recoveryRate(s)));
            }
            expected = {{"settled", e.hasSettled()},
                        {"date", e.settlement().date().serialNumber()},
                        {"occurred", e.settlement().hasOccurred(day)},
                        {"recovery rates", recoveries},
                        {"recovery rates of the settlement", settled}};
        } catch (const std::exception& e) {
            expected = e.what();
        }
        out.addCase(name, json::object(), expected);
    };
    typedef std::map<Seniority, Real> Rates;
    const DefaultType bankruptcy(AtomicDefault::Bankruptcy, Restructuring::NoRestructuring);
    const Rates two = {{SnrFor, 0.3}, {SubLT2, 0.1}}, without = {{SubLT2, 0.1}}, none = {{NoSeniority, 0.3}};
    const Rates all = {{SecDom, 0.6}, {SnrFor, 0.3}, {SubLT2, 0.2}, {JrSubT2, 0.1}, {PrefT1, 0.05}};
    for (const Integer days : {-5, 5, 10000}) {
        const Date settled = days == 10000 ? Date() : day + days;
        const std::string when = days < 0 ? ", settled before" : days == 5 ? ", settled" : ", not settled";
        for (const auto& i : std::vector<std::pair<std::string, Rates>>{
                 {"no rates", {}}, {"two rates", two}, {"without the seniority", without}, {"no seniority", none}, {"all rates", all}}) {
            add("default, " + i.first + when, [&] { return DefaultEvent(day, bankruptcy, EURCurrency(), SnrFor, settled, i.second); });
            add("failure to pay, " + i.first + when, [&] { return FailureToPayEvent(day, EURCurrency(), SnrFor, 1.0, settled, i.second); });
            add("bankruptcy, " + i.first + when, [&] { return BankruptcyEvent(day, EURCurrency(), SnrFor, settled, i.second); });
        }
        for (const Seniority s : {SnrFor, NoSeniority}) {
            const std::string name = std::string(s == SnrFor ? "one rate" : "one rate for all") + when;
            add("default, " + name, [&] { return DefaultEvent(day, bankruptcy, EURCurrency(), s, settled, 0.45); });
            add("failure to pay, " + name, [&] { return FailureToPayEvent(day, EURCurrency(), s, 1.0, settled, 0.45); });
            add("bankruptcy, " + name, [&] { return BankruptcyEvent(day, EURCurrency(), s, settled, 0.45); });
        }
    }
    add("default, without settlement", [&] { return DefaultEvent(day, bankruptcy, EURCurrency(), SnrFor); });
    add("default, recovery without a seniority", [&] {
        const DefaultEvent e(day, bankruptcy, EURCurrency(), SnrFor, day, 0.4);
        e.recoveryRate(NoSeniority);
        return e;
    });
    out.write();
    return 0;
}
