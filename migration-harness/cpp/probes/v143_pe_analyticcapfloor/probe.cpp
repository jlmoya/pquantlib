// migration-harness/cpp/probes/v143_pe_analyticcapfloor/probe.cpp
//
// AnalyticCapFloorEngine with a coupon that is paid on the reference date: the settings decide whether it counts, and
// the one about today's cash flows only where the reference date is the evaluation date.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/pe/analyticcapfloor.json.

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/makecapfloor.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/models/shortrate/onefactormodels/vasicek.hpp>
#include <ql/pricingengines/capfloor/analyticcapfloorengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <iostream>
#include <nlohmann/json.hpp>

using namespace QuantLib;
using json = nlohmann::json;

int main() {
    const Date effective(18, January, 2024), payment(18, July, 2024);
    json cases = json::array();
    for (const Date& today : {payment, payment - 1, payment + 1})
        for (const Date& reference : {payment, payment - 1})
            for (bool events : {false, true})
                for (int todays : {-1, 0, 1}) {
                    Settings::instance().evaluationDate() = today;
                    Settings::instance().includeReferenceDateEvents() = events;
                    Settings::instance().includeTodaysCashFlows() =
                        todays < 0 ? ext::optional<bool>() : ext::optional<bool>(todays == 1);
                    const Handle<YieldTermStructure> curve(
                        ext::make_shared<FlatForward>(reference, 0.031, Actual365Fixed()));
                    const auto index = ext::make_shared<Euribor6M>(curve);
                    index->clearFixings();
                    index->addFixing(Date(16, January, 2024), 0.039);
                    index->addFixing(Date(16, July, 2024), 0.022);
                    const ext::shared_ptr<CapFloor> cap =
                        MakeCapFloor(CapFloor::Cap, 2 * Years, index, 0.03).withEffectiveDate(effective, false);
                    const Leg leg = cap->floatingLeg();
                    json values = json::object();
                    for (const bool hullWhite : {true, false}) {
                        const auto engine =
                            hullWhite ? ext::make_shared<AnalyticCapFloorEngine>(
                                            ext::make_shared<HullWhite>(curve, 0.1, 0.01)) :
                                        ext::make_shared<AnalyticCapFloorEngine>(
                                            ext::make_shared<Vasicek>(0.03, 0.1, 0.035, 0.01), curve);
                        const std::vector<std::pair<std::string, ext::shared_ptr<CapFloor>>> instruments{
                            {"cap", ext::make_shared<Cap>(leg, std::vector<Rate>{0.03})},
                            {"floor", ext::make_shared<Floor>(leg, std::vector<Rate>{0.041})},
                            {"collar", ext::make_shared<Collar>(leg, std::vector<Rate>{0.03}, std::vector<Rate>{0.025})}};
                        for (const auto& i : instruments) {
                            i.second->setPricingEngine(engine);
                            values[std::string(hullWhite ? "hull_white" : "vasicek") + "_" + i.first] = i.second->NPV();
                        }
                    }
                    cases.push_back({{"evaluation_date", today.serialNumber()},
                                     {"reference_date", reference.serialNumber()},
                                     {"include_reference_date_events", events},
                                     {"include_todays_cash_flows", todays < 0 ? json(nullptr) : json(todays == 1)},
                                     {"values", values}});
                }
    std::cout.precision(17);
    std::cout << json{{"cases", cases}}.dump(1) << "\n";
}
