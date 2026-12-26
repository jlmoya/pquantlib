// Whether a default event has occurred: with and without a reference date, and with the settings for events on that date.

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
    out.write();
    return 0;
}
