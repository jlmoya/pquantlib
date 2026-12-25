// migration-harness/cpp/probes/v143_inst_capfloorimplied/probe.cpp
//
// CapFloor::atmRate and CapFloor::impliedVolatility. The solver stops at its accuracy, so the last digits of a result
// come from the path it took.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/inst/capfloorimplied.json.

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/makecapfloor.hpp>
#include <ql/pricingengines/capfloor/bacheliercapfloorengine.hpp>
#include <ql/pricingengines/capfloor/blackcapfloorengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <iostream>
#include <nlohmann/json.hpp>

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    template <class F>
    json value(const F& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }
}

int main() {
    const Date today(15, January, 2024);
    Settings::instance().evaluationDate() = today;
    // the second curve starts after the first coupon
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.031, Actual365Fixed()));
    const Handle<YieldTermStructure> later(ext::make_shared<FlatForward>(today + 200, 0.035, Actual365Fixed()));
    const auto index = ext::make_shared<Euribor6M>(curve);
    const ext::shared_ptr<CapFloor> cap =
        MakeCapFloor(CapFloor::Cap, 3 * Years, index, 0.03).withEffectiveDate(today + 3, false).withNominal(100.0);
    const Leg leg = cap->floatingLeg();

    json cases = json::array();
    for (Rate strike : {0.01, 0.031, 0.06})
        for (Volatility vol : {0.05, 0.2, 0.9})
            for (Real displacement : {0.0, 0.02})
                for (bool normal : {false, true})
                    for (const auto type : {CapFloor::Cap, CapFloor::Floor, CapFloor::Collar}) {
                        const Volatility v = normal ? vol * 0.03 : vol;
                        const CapFloor c(type, leg, {strike}, {strike - 0.004});
                        const VolatilityType volType = normal ? Normal : ShiftedLognormal;
                        ext::shared_ptr<PricingEngine> engine;
                        if (normal)
                            engine = ext::make_shared<BachelierCapFloorEngine>(curve, v);
                        else
                            engine = ext::make_shared<BlackCapFloorEngine>(curve, v, Actual365Fixed(), displacement);
                        CapFloor priced(c);
                        priced.setPricingEngine(engine);
                        const Real target = priced.NPV();
                        const Volatility guess = normal ? 0.01 : 0.3;
                        json tight = value([&] {
                            return c.impliedVolatility(target, curve, guess, 1.0e-10, 100, 1.0e-7, 4.0, volType,
                                                       displacement);
                        });
                        json loose = value([&] {
                            return c.impliedVolatility(target, curve, guess, 1.0e-4, 20, 1.0e-4, 3.0, volType,
                                                       displacement);
                        });
                        json evaluations = value([&] {
                            return c.impliedVolatility(target, curve, guess, 1.0e-10, 4, 1.0e-7, 4.0, volType,
                                                       displacement);
                        });
                        json defaults = value([&] { return c.impliedVolatility(target, curve, 0.3); });
                        cases.push_back({{"type", Integer(type)},
                                         {"strike", strike},
                                         {"displacement", displacement},
                                         {"normal", normal},
                                         {"target", target},
                                         {"guess", guess},
                                         {"tight", tight},
                                         {"loose", loose},
                                         {"four_evaluations", evaluations},
                                         {"defaults", defaults}});
                    }

    const CapFloor c(CapFloor::Cap, leg, {0.03});
    json atm{{"same_curve", c.atmRate(**curve)}, {"later_curve", c.atmRate(**later)},
             {"unreachable", value([&] { return c.impliedVolatility(1000.0, curve, 0.2); })}};
    Settings::instance().evaluationDate() = Date(15, January, 2030);
    atm["expired"] = value([&] { return c.impliedVolatility(1.0, curve, 0.2); });

    std::cout.precision(17);
    std::cout << json{{"cases", cases}, {"single", atm}}.dump(1) << "\n";
}
