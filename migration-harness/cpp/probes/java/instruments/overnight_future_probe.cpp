// migration-harness/cpp/probes/java/instruments/overnight_future_probe.cpp
//
// An overnight index future before, in and after its reference period, with and without a forecast curve, and with a
// fixing that is missing: its value, or why it has none.

#include <ql/version.hpp>
#include "../common.hpp"

#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/indexmanager.hpp>
#include <ql/instruments/overnightindexfuture.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <string>
#include <utility>
#include <vector>

using namespace jqml_harness;
using namespace QuantLib;

int main() {
    ReferenceWriter out("java/instruments/overnight_future", QL_VERSION, "overnight_future_probe");

    // Saturday, so that the first fixing is that of the day before
    const Date start(15, August, 2015), end(16, September, 2015);
    const std::vector<std::pair<std::string, Date> > today = {{"before", Date(3, August, 2015)},
                                                              {"in", Date(2, September, 2015)},
                                                              {"last day", Date(15, September, 2015)},
                                                              {"after", Date(16, September, 2015)}};
    const std::vector<std::pair<std::string, RateAveraging::Type> > averages = {{"simple", RateAveraging::Simple},
                                                                                {"compound", RateAveraging::Compound}};
    for (const auto& [when, date] : today) {
        for (const auto& [average, averaging] : averages) {
            for (const std::string fixings : {"all", "until yesterday", "one is missing"}) {
                for (bool curve : {true, false}) {
                    IndexManager::instance().clearHistories();
                    Settings::instance().evaluationDate() = date;
                    Handle<YieldTermStructure> forecast;
                    if (curve)
                        forecast = Handle<YieldTermStructure>(
                            ext::make_shared<FlatForward>(Date(3, August, 2015), 0.03, Actual365Fixed()));
                    const auto sofr = ext::make_shared<Sofr>(forecast);
                    const Calendar calendar = sofr->fixingCalendar();
                    const Date last = fixings == "until yesterday" ? date - 1 : date;
                    for (Date d = Date(14, August, 2015); d <= last; ++d) {
                        const bool missing = fixings == "one is missing" && d == Date(20, August, 2015);
                        if (calendar.isBusinessDay(d) && !missing)
                            sofr->addFixing(d, 0.02 + 0.0001 * (d - Date(14, August, 2015)));
                    }
                    json result;
                    try {
                        // rate() is private, and an expired instrument has no value
                        OvernightIndexFuture future(sofr, start, end, Handle<Quote>(), averaging);
                        const bool expired = future.isExpired();
                        const Real npv = future.NPV();
                        result = json{{"expired", expired}, {"npv", npv}};
                    } catch (const std::exception& e) {
                        result = e.what();
                    }
                    out.addCase(when + "/" + average + "/" + fixings + "/" + (curve ? "with" : "without") + " a curve",
                                json{{"today", date.serialNumber()},
                                     {"averaging", static_cast<int>(averaging)},
                                     {"fixings", fixings},
                                     {"curve", curve}},
                                result);
                }
            }
        }
    }
    out.write();
    return 0;
}
