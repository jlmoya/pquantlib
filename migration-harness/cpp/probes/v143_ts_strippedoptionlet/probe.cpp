// migration-harness/cpp/probes/v143_ts_strippedoptionlet/probe.cpp
//
// Pins the date from which StrippedOptionlet measures its fixing times: the
// evaluation date moved by the settlement days, on the given calendar. The
// adapter interpolates on those times but measures a date from its own
// reference date, so the two must agree for a date to land on its own row.
//
// The evaluation date is Friday 12 January 2024, so that two settlement days
// cross a weekend. A first option date that is not after it is refused.
//
// Emits JSON on stdout; stored as references/v143/ts/strippedoptionlet.json.

#include <iomanip>
#include <iostream>
#include <vector>

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionlet.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionletadapter.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

ext::shared_ptr<StrippedOptionlet> stripped(Natural settlementDays,
                                            const std::vector<Date>& dates) {
    std::vector<std::vector<Handle<Quote>>> vols(dates.size());
    for (Size i = 0; i < dates.size(); ++i)
        for (Size j = 0; j < 3; ++j)
            vols[i].emplace_back(
                ext::make_shared<SimpleQuote>(0.22 - 0.02 * Real(i) - 0.02 * Real(j)));
    return ext::make_shared<StrippedOptionlet>(settlementDays, TARGET(), ModifiedFollowing,
                                               ext::make_shared<Euribor3M>(), dates,
                                               std::vector<Rate>{0.02, 0.04, 0.06}, vols,
                                               Actual365Fixed());
}

} // namespace

int main() {
    const Date today(12, January, 2024);
    Settings::instance().evaluationDate() = today;
    const std::vector<Date> dates = {Date(13, January, 2025), Date(12, January, 2026),
                                     Date(12, January, 2027)};

    std::cout << std::setprecision(17) << "{\n";
    for (Natural days : {0, 2}) {
        const auto s = stripped(days, dates);
        StrippedOptionletAdapter adapter(s);
        std::cout << "  \"settlement_days_" << days << "\": {\n    \"fixing_times\": [";
        for (Size i = 0; i < dates.size(); ++i)
            std::cout << (i ? ", " : "") << s->optionletFixingTimes()[i];
        std::cout << "],\n    \"reference_date\": " << adapter.referenceDate().serialNumber()
                  << ",\n    \"volatility\": [";
        const Date queries[] = {dates[0], Date(14, July, 2025), dates[1], Date(1, March, 2026)};
        bool first = true;
        for (const Date& d : queries)
            for (Rate k : {0.025, 0.04}) {
                std::cout << (first ? "" : ", ") << "[" << d.serialNumber() << ", " << k << ", "
                          << adapter.volatility(d, k) << "]";
                first = false;
            }
        std::cout << "]\n  },\n";
    }
    std::cout << "  \"first_date_today\": ";
    try {
        stripped(0, {today, dates[1]});
        std::cout << "\"ok\"";
    } catch (const std::exception& e) {
        std::cout << "\"" << e.what() << "\"";
    }
    std::cout << "\n}\n";
    return 0;
}
