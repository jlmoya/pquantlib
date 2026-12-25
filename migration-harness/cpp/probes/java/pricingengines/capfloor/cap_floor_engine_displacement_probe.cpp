// migration-harness/cpp/probes/pricingengines/capfloor/cap_floor_engine_displacement_probe.cpp
// BlackCapFloorEngine and BachelierCapFloorEngine on a volatility structure with its own type and displacement.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/makecapfloor.hpp>
#include <ql/pricingengines/capfloor/bacheliercapfloorengine.hpp>
#include <ql/pricingengines/capfloor/blackcapfloorengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionlet.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionletadapter.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/capfloor/cap_floor_engine_displacement", QL_VERSION,
                        "cap_floor_engine_displacement_probe");
    const Date today(15, February, 2027);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto index = ext::make_shared<Euribor6M>(curve);

    // volatilities by year (rows) and strike (columns)
    const std::vector<Rate> strikes{0.01, 0.03, 0.05};
    const std::vector<std::vector<Real>> vols{{0.22, 0.20, 0.21}, {0.20, 0.18, 0.19}, {0.17, 0.16, 0.18}};

    struct Case { std::string name; VolatilityType type; Real displacement, given, scale; bool black; };
    const Real none = Null<Real>();
    for (const Case& c : std::vector<Case>{{"black/unshifted", ShiftedLognormal, 0.0, none, 1.0, true},
                                           {"black/shifted", ShiftedLognormal, 0.03, none, 1.0, true},
                                           {"black/shifted_and_given", ShiftedLognormal, 0.03, 0.03, 1.0, true},
                                           {"black/other_displacement", ShiftedLognormal, 0.03, 0.02, 1.0, true},
                                           {"black/zero_displacement", ShiftedLognormal, 0.03, 0.0, 1.0, true},
                                           {"black/normal", Normal, 0.0, none, 0.03, true},
                                           {"bachelier/normal", Normal, 0.0, none, 0.03, false},
                                           {"bachelier/lognormal", ShiftedLognormal, 0.0, none, 1.0, false}}) {
        std::vector<Date> dates;
        std::vector<std::vector<Handle<Quote>>> quotes;
        for (Size i = 0; i < vols.size(); ++i) {
            dates.push_back(TARGET().adjust(today + (2 * i + 1) * Years));
            quotes.emplace_back();
            for (Real v : vols[i])
                quotes.back().emplace_back(ext::make_shared<SimpleQuote>(v * c.scale));
        }
        const auto adapter = ext::make_shared<StrippedOptionletAdapter>(ext::make_shared<StrippedOptionlet>(
            0, TARGET(), Following, index, dates, strikes, quotes, Actual365Fixed(), c.type, c.displacement));
        adapter->enableExtrapolation();
        const Handle<OptionletVolatilityStructure> vol(adapter);

        json expected{{"error", ""}};
        try {
            ext::shared_ptr<PricingEngine> engine;
            if (c.black) {
                const auto black = ext::make_shared<BlackCapFloorEngine>(curve, vol, c.given);
                expected["displacement"] = black->displacement();
                engine = black;
            } else
                engine = ext::make_shared<BachelierCapFloorEngine>(curve, vol);
            const ext::shared_ptr<CapFloor> model = MakeCapFloor(CapFloor::Cap, 5 * Years, index, 0.035, 0 * Days);
            const Leg leg = model->floatingLeg();
            json results = json::object();
            for (const auto& instrument : std::vector<std::pair<std::string, ext::shared_ptr<CapFloor>>>{
                     {"cap", ext::make_shared<Cap>(leg, std::vector<Rate>{0.035})},
                     {"floor", ext::make_shared<Floor>(leg, std::vector<Rate>{0.02})},
                     {"collar", ext::make_shared<Collar>(leg, std::vector<Rate>{0.035}, std::vector<Rate>{0.02})}}) {
                instrument.second->setPricingEngine(engine);
                results[instrument.first] =
                    json{{"npv", instrument.second->NPV()},
                         {"vega", instrument.second->result<Real>("vega")},
                         {"deltas", instrument.second->result<std::vector<Real>>("optionletsDelta")}};
            }
            expected["results"] = results;
        } catch (const std::exception& e) {
            expected["error"] = e.what();
        }
        json inputs{{"strikes", strikes}, {"volatilities", vols}, {"scale", c.scale}, {"normal", c.type == Normal},
                    {"displacement", c.displacement}};
        inputs["given"] = c.given == none ? json(nullptr) : json(c.given);
        out.addCase(c.name, inputs, expected);
    }
    out.write();
    return 0;
}
