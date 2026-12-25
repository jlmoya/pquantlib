// migration-harness/cpp/probes/termstructures/volatility/rate_messages_probe.cpp
// The errors of volatility classes that print a rate as a percentage.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolsurface.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionlet.hpp>
#include <ql/termstructures/volatility/sabr.hpp>
#include <ql/termstructures/volatility/sabrsmilesection.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("termstructures/volatility/rate_messages", QL_VERSION, "rate_messages_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase(name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    refused("sabr strike", [] { sabrVolatility(-0.0123456789, 0.03, 1.0, 0.1, 0.5, 0.4, -0.2); });
    refused("sabr forward", [] { sabrVolatility(0.03, 0.0, 1.0, 0.1, 0.5, 0.4, -0.2); });
    refused("sabr expiry", [] { sabrVolatility(0.03, 0.03, -0.123456789, 0.1, 0.5, 0.4, -0.2); });
    refused("shifted sabr strike", [] { shiftedSabrVolatility(-0.02, 0.03, 1.0, 0.1, 0.5, 0.4, -0.2, 0.01); });
    refused("shifted sabr forward", [] { shiftedSabrVolatility(0.03, -0.02, 1.0, 0.1, 0.5, 0.4, -0.2, 0.01); });
    refused("sabr section by time", [] { SabrSmileSection(1.0, -0.02, {0.1, 0.5, 0.4, -0.2}, 0.01); });
    refused("sabr section by date", [&] {
        SabrSmileSection(today + 365, -0.02, {0.1, 0.5, 0.4, -0.2}, today, Actual365Fixed(), 0.01);
    });
    refused("cap surface strikes", [] {
        CapFloorTermVolSurface(0, TARGET(), Following, {1 * Years, 2 * Years}, {0.02, 0.035, 0.03}, Matrix(2, 3, 0.2));
    });
    refused("optionlet strikes", [&] {
        const Handle<Quote> v(ext::make_shared<SimpleQuote>(0.2));
        StrippedOptionlet(0, TARGET(), Following, ext::make_shared<Euribor6M>(), {today + 180, today + 360},
                          {{0.02, 0.035, 0.04}, {0.02, 0.05, 0.03}}, {{v, v, v}, {v, v, v}}, Actual365Fixed());
    });
    out.write();
    return 0;
}
