// migration-harness/cpp/probes/termstructures/optionlet_stripper_corners_probe.cpp
// OptionletStripper1 on a surface whose reference date is the evaluation date, the fixing date of the first optionlet,
// or later, so that some optionlets have no time left.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolsurface.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper1.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("termstructures/optionlet_stripper_corners", QL_VERSION, "optionlet_stripper_corners_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, dc));
    const auto index = ext::make_shared<Euribor6M>(curve);
    const std::vector<Period> tenors = {1 * Years, 2 * Years, 3 * Years};
    const std::vector<Rate> strikes = {0.01, 0.03, 0.05};
    const Date first(16, March, 2016);
    for (const Date& reference : {today, first, today + 1 * Years})
        for (const VolatilityType type : {ShiftedLognormal, Normal})
            for (const bool dontThrow : {false, true}) {
                Matrix vols(3, 3, type == Normal ? 0.006 : 0.2);
                for (Size i = 0; i < 3; ++i)
                    for (Size j = 0; j < 3; ++j)
                        vols[i][j] *= 1.0 + 0.05 * Real(i) - 0.04 * Real(j);
                const auto surface = ext::make_shared<CapFloorTermVolSurface>(reference, TARGET(), Following, tenors,
                                                                              strikes, vols, dc);
                OptionletStripper1 stripper(surface, index, Null<Rate>(), 1.0e-10, 100, Handle<YieldTermStructure>(),
                                            type, 0.0, dontThrow);
                const std::string name = std::to_string(reference.serialNumber()) +
                                         (type == Normal ? " normal" : " lognormal") +
                                         (dontThrow ? " without refusal" : "");
                json e = json::object();
                try {
                    e["times"] = stripper.optionletFixingTimes();
                    e["atm"] = stripper.atmOptionletRates();
                    e["switchStrike"] = stripper.switchStrike();
                    json v = json::array();
                    for (Size i = 0; i < stripper.optionletMaturities(); ++i)
                        v.push_back(stripper.optionletVolatilities(i));
                    e["volatilities"] = v;
                } catch (const Error& error) {
                    e = {{"message", error.what()}};
                }
                out.addCase(name, json::object(), e);
            }
    out.write();
    return 0;
}
