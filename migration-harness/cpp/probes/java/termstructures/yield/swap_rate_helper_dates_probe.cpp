// migration-harness/cpp/probes/termstructures/yield/swap_rate_helper_dates_probe.cpp
// Reference values for the dates of a SwapRateHelper, for every evaluation date in 2026 and 2027. The last floating
// coupon can need a discount factor after the swap's maturity; whether it does depends on the evaluation date. Dates are serial
// numbers, one evaluation date per string.

#include <ql/version.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/gbplibor.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <sstream>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("termstructures/yield/swap_rate_helper_dates", QL_VERSION, "swap_rate_helper_dates_probe");

    struct Config {
        std::string index;
        ext::shared_ptr<IborIndex> ibor;
        std::string calendarName;
        Calendar calendar;
        std::vector<int> years;
    };
    const std::vector<Config> configs = {
        {"Euribor6M", ext::make_shared<Euribor6M>(), "TARGET", TARGET(), {1, 10, 30}},
        {"USDLibor3M", ext::make_shared<USDLibor>(3 * Months), "USGovernmentBond",
         UnitedStates(UnitedStates::GovernmentBond), {5, 50}},
        {"GBPLibor6M", ext::make_shared<GBPLibor>(6 * Months), "UKExchange", UnitedKingdom(UnitedKingdom::Exchange),
         {10}},
    };

    for (bool par : {true, false}) {
        if (par)
            IborCoupon::Settings::instance().createAtParCoupons();
        else
            IborCoupon::Settings::instance().createIndexedCoupons();
        for (const auto& c : configs)
            for (int years : c.years) {
                json rows = json::array();
                for (Date d(1, January, 2026); d <= Date(31, December, 2027); ++d) {
                    Settings::instance().evaluationDate() = d;
                    SwapRateHelper helper(0.03, years * Years, c.calendar, Annual, ModifiedFollowing,
                                          Thirty360(Thirty360::BondBasis), c.ibor);
                    std::ostringstream row;
                    row << d.serialNumber() << ' ' << helper.earliestDate().serialNumber() << ' '
                        << helper.maturityDate().serialNumber() << ' ' << helper.latestRelevantDate().serialNumber()
                        << ' ' << helper.pillarDate().serialNumber();
                    rows.push_back(row.str());
                }
                out.addCase(c.index + "/" + std::to_string(years) + "Y" + (par ? "/par" : "/indexed"),
                            json{{"index", c.index},
                                 {"calendar", c.calendarName},
                                 {"years", years},
                                 {"par", par},
                                 {"columns", "evaluationDate earliestDate maturityDate latestRelevantDate pillarDate"}},
                            json{{"rows", rows}});
            }
    }
    out.write();
    return 0;
}
