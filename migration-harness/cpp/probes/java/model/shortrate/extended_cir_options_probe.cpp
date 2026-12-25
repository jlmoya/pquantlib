// migration-harness/cpp/probes/model/shortrate/extended_cir_options_probe.cpp
// ExtendedCoxIngersollRoss: discount bonds, options on them, and swaptions priced by an engine that takes the curve
// from the model.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/models/shortrate/calibrationhelpers/swaptionhelper.hpp>
#include <ql/models/shortrate/onefactormodels/extendedcoxingersollross.hpp>
#include <ql/pricingengines/swaption/jamshidianswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("model/shortrate/extended_cir_options", QL_VERSION, "extended_cir_options_probe");
    const Date today(15, February, 2027);
    Settings::instance().evaluationDate() = today;

    struct Model { std::string name; Rate z1, z2; Real theta, k, sigma, x0; };
    for (const Model& m : std::vector<Model>{{"flat", 0.05, 0.05, 0.05, 0.5, 0.10, 0.05},
                                             {"steep", 0.01, 0.06, 0.04, 0.3, 0.08, 0.02},
                                             {"falling", 0.07, 0.03, 0.10, 0.1, 0.12, 0.05}}) {
        const Handle<YieldTermStructure> curve(ext::make_shared<ZeroCurve>(
            std::vector<Date>{today, today + 20 * Years}, std::vector<Rate>{m.z1, m.z2}, Actual365Fixed()));
        const auto model = ext::make_shared<ExtendedCoxIngersollRoss>(curve, m.theta, m.k, m.sigma, m.x0);
        const json inputs{{"z1", m.z1}, {"z2", m.z2}, {"theta", m.theta}, {"k", m.k}, {"sigma", m.sigma},
                          {"x0", m.x0}};
        json options = json::array();
        for (Time t : {0.0, 0.5, 2.0, 7.0})
            for (Time length : {0.25, 1.0, 10.0})
                for (Real moneyness : {0.9, 1.0, 1.05}) {
                    const Time s = t + length;
                    const Real strike = moneyness * curve->discount(s) / curve->discount(t);
                    options.push_back({{"t", t},
                                       {"s", s},
                                       {"strike", strike},
                                       {"bond", model->discountBond(t, s, 0.03)},
                                       {"call", model->discountBondOption(Option::Call, strike, t, s)},
                                       {"put", model->discountBondOption(Option::Put, strike, t, s)}});
                }
        out.addCase("options/" + m.name, inputs, json{{"options", options}});

        json swaptions = json::array();
        const auto index = ext::make_shared<Euribor6M>(curve);
        for (Integer start : {1, 5})
            for (Integer length : {1, 10}) {
                SwaptionHelper h(start * Years, length * Years, Handle<Quote>(ext::make_shared<SimpleQuote>(0.20)),
                                 index, 1 * Years, Thirty360(Thirty360::BondBasis), Actual360(), curve);
                h.setPricingEngine(ext::make_shared<JamshidianSwaptionEngine>(model));
                swaptions.push_back({{"start", start}, {"length", length}, {"value", h.modelValue()}});
            }
        out.addCase("swaptions/" + m.name, inputs, json{{"swaptions", swaptions}});
    }
    out.write();
    return 0;
}
