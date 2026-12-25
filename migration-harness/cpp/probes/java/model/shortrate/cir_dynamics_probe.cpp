// migration-harness/cpp/probes/model/shortrate/cir_dynamics_probe.cpp
// Short-rate dynamics and trees of the Cox-Ingersoll-Ross models, and swaptions and caps priced on those trees.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/makecapfloor.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/exercise.hpp>
#include <ql/models/shortrate/onefactormodels/coxingersollross.hpp>
#include <ql/models/shortrate/onefactormodels/extendedcoxingersollross.hpp>
#include <ql/pricingengines/capfloor/treecapfloorengine.hpp>
#include <ql/pricingengines/swaption/treeswaptionengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("model/shortrate/cir_dynamics", QL_VERSION, "cir_dynamics_probe");
    const Date today(15, February, 2027);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<ZeroCurve>(
        std::vector<Date>{today, today + 20 * Years}, std::vector<Rate>{0.03, 0.06}, Actual365Fixed()));
    const auto index = ext::make_shared<Euribor6M>(curve);

    struct Model { std::string name; Real theta, k, sigma, x0; };
    // the tree of the last one reaches zero, where the nodes are kept positive
    for (const Model& m : std::vector<Model>{{"calm", 0.05, 0.5, 0.05, 0.05}, {"wild", 0.06, 0.2, 0.15, 0.02}})
        for (bool extended : {false, true}) {
            ext::shared_ptr<CoxIngersollRoss> model;
            if (extended)
                model = ext::make_shared<ExtendedCoxIngersollRoss>(curve, m.theta, m.k, m.sigma, m.x0);
            else
                model = ext::make_shared<CoxIngersollRoss>(m.x0, m.theta, m.k, m.sigma);

            const auto dynamics = model->dynamics();
            const auto process = dynamics->process();
            json points = json::array();
            for (Time t : {0.0, 1.5})
                for (Real x : {0.01, 0.05, 0.20})
                    points.push_back({{"t", t},
                                      {"x", x},
                                      {"variable", dynamics->variable(t, x)},
                                      {"short_rate", dynamics->shortRate(t, x)},
                                      {"drift", process->drift(t, x)},
                                      {"diffusion", process->diffusion(t, x)},
                                      {"expectation", process->expectation(t, x, 0.25)},
                                      {"variance", process->variance(t, x, 0.25)}});

            const TimeGrid grid(3.0, 6);
            const auto tree = ext::dynamic_pointer_cast<OneFactorModel::ShortRateTree>(model->tree(grid));
            json nodes = json::array();
            for (Size i = 0; i + 1 < grid.size(); ++i)
                for (Size j = 0; j < tree->size(i); ++j)
                    nodes.push_back({{"i", i}, {"j", j}, {"underlying", tree->underlying(i, j)},
                                     {"discount", tree->discount(i, j)}});

            const ext::shared_ptr<VanillaSwap> swap =
                MakeVanillaSwap(4 * Years, index, 0.045, 1 * Years)
                    .withFixedLegDayCount(Thirty360(Thirty360::BondBasis));
            Swaption swaption(swap, ext::make_shared<EuropeanExercise>(today + 1 * Years));
            swaption.setPricingEngine(ext::make_shared<TreeSwaptionEngine>(model, 50, curve));
            const ext::shared_ptr<CapFloor> cap =
                MakeCapFloor(CapFloor::Cap, 3 * Years, index, 0.05)
                    .withPricingEngine(ext::make_shared<TreeCapFloorEngine>(model, 50, curve));

            out.addCase(m.name + (extended ? "/extended" : "/plain"),
                        json{{"theta", m.theta}, {"k", m.k}, {"sigma", m.sigma}, {"x0", m.x0}, {"extended", extended}},
                        json{{"x0", process->x0()},
                             {"discount", model->discount(2.0)},
                             {"points", points},
                             {"nodes", nodes},
                             {"swaption", swaption.NPV()},
                             {"cap", cap->NPV()}});
        }
    out.write();
    return 0;
}
