// migration-harness/cpp/probes/v143_ts_strippersettlement/probe.cpp
//
// Pins what the optionlet strippers do with the settlement days of their
// term-vol surface.
//
// OptionletStripper::settlementDays() forwards to the surface, and a surface
// built on a fixed reference date has none, so the call throws. That makes
// StrippedOptionletAdapter, which reads it in its constructor, and with it
// OptionletStripper2 unusable on such a surface. OptionletStripper2 itself is
// constructed without complaint; the first calculation throws.
//
// A value is an integer, "ok", or the message of the exception.
//
// Emits JSON on stdout; stored as references/v143/ts/strippersettlement.json.

#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/math/matrix.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolcurve.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolsurface.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper1.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper2.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionletadapter.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

std::string outcome(const std::function<std::string()>& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        return "\"" + std::string(e.what()) + "\"";
    }
}

} // namespace

int main() {
    const Date eval(15, January, 2024);
    Settings::instance().evaluationDate() = eval;
    const DayCounter dc = Actual365Fixed();
    const Calendar cal = TARGET();
    const BusinessDayConvention bdc = ModifiedFollowing;
    const std::vector<Period> tenors = {1 * Years, 2 * Years, 3 * Years, 5 * Years};
    const std::vector<Rate> strikes = {0.02, 0.04, 0.06};
    const Matrix vols(4, 3, 0.18);
    const std::vector<Period> atmTenors = {1 * Years, 2 * Years, 3 * Years};
    const std::vector<Volatility> atmVols(3, 0.18);

    Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(eval, 0.03, dc));
    auto index = ext::make_shared<Euribor>(3 * Months, curve);

    std::cout << "{\n";
    bool first = true;
    // -1 stands for the constructor that takes a reference date.
    for (Integer days : {-1, 0, 2}) {
        auto surface = days < 0 ? ext::make_shared<CapFloorTermVolSurface>(
                                      eval, cal, bdc, tenors, strikes, vols, dc) :
                                  ext::make_shared<CapFloorTermVolSurface>(
                                      Natural(days), cal, bdc, tenors, strikes, vols, dc);
        auto atm = days < 0 ? ext::make_shared<CapFloorTermVolCurve>(
                                  eval, cal, bdc, atmTenors, atmVols, dc) :
                              ext::make_shared<CapFloorTermVolCurve>(
                                  Natural(days), cal, bdc, atmTenors, atmVols, dc);
        auto stripper1 = ext::make_shared<OptionletStripper1>(surface, index);
        ext::shared_ptr<OptionletStripper2> stripper2;

        std::cout << (first ? "" : ",\n") << "  \""
                  << (days < 0 ? "reference_date" : "settlement_days_" + std::to_string(days))
                  << "\": {\n";
        std::cout << "    \"stripper1_settlement_days\": "
                  << outcome([&] { return std::to_string(stripper1->settlementDays()); }) << ",\n";
        std::cout << "    \"adapter\": " << outcome([&] {
            StrippedOptionletAdapter adapter(stripper1);
            return std::string("\"ok\"");
        }) << ",\n";
        std::cout << "    \"stripper2_construction\": " << outcome([&] {
            stripper2 =
                ext::make_shared<OptionletStripper2>(stripper1, Handle<CapFloorTermVolCurve>(atm));
            return std::string("\"ok\"");
        }) << ",\n";
        std::cout << "    \"stripper2_settlement_days\": "
                  << outcome([&] { return std::to_string(stripper2->settlementDays()); }) << ",\n";
        std::cout << "    \"stripper2_calculation\": " << outcome([&] {
            stripper2->atmCapFloorStrikes();
            return std::string("\"ok\"");
        }) << "\n  }";
        first = false;
    }
    std::cout << "\n}\n";
    return 0;
}
