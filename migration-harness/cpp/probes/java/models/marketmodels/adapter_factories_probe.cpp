// migration-harness/cpp/probes/java/models/marketmodels/adapter_factories_probe.cpp
// FwdToCotSwapAdapterFactory and CotSwapToFwdAdapterFactory around a FlatVolFactory: the models they create, and how
// often they notify when the quote below the curve changes.

#include "../../common.hpp"
#include <ql/models/marketmodels/evolutiondescription.hpp>
#include <ql/models/marketmodels/models/cotswaptofwdadapter.hpp>
#include <ql/models/marketmodels/models/flatvol.hpp>
#include <ql/models/marketmodels/models/fwdtocotswapadapter.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using jqml_harness::json;

namespace {
    struct Counter : public Observer {
        int notified = 0;
        void update() override { ++notified; }
        int take() {
            const int n = notified;
            notified = 0;
            return n;
        }
    };

    json model(const MarketModelFactory& factory, const EvolutionDescription& evolution) {
        const auto m = factory.create(evolution, 2);
        json roots = json::array();
        for (Size i = 0; i < m->numberOfSteps(); ++i) {
            json rows = json::array();
            const Matrix& a = m->pseudoRoot(i);
            for (Size r = 0; r < a.rows(); ++r)
                rows.push_back(std::vector<Real>(a.row_begin(r), a.row_end(r)));
            roots.push_back(rows);
        }
        return {{"initial_rates", m->initialRates()}, {"displacements", m->displacements()}, {"pseudo_roots", roots}};
    }
}

int main() {
    jqml_harness::ReferenceWriter out("models/marketmodels/adapter/factories", QL_VERSION, "adapter_factories_probe");
    const Date today(16, September, 2015);
    const auto quote = ext::make_shared<SimpleQuote>(0.04);
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, Handle<Quote>(quote), Actual365Fixed()));
    const EvolutionDescription evolution({0.5, 1.0, 1.5, 2.0});
    const ext::shared_ptr<MarketModelFactory> flat = ext::make_shared<FlatVolFactory>(
        0.5, 0.2, std::vector<Time>{0.0, 1.0, 3.0}, std::vector<Volatility>{0.25, 0.22, 0.18}, curve, 0.01);
    const std::vector<std::pair<std::string, ext::shared_ptr<MarketModelFactory>>> factories{
        {"forward rates", flat},
        {"coterminal swap rates", ext::make_shared<FwdToCotSwapAdapterFactory>(flat)},
        {"forward rates again", ext::make_shared<CotSwapToFwdAdapterFactory>(ext::make_shared<FwdToCotSwapAdapterFactory>(flat))}};
    for (const auto& f : factories) {
        Counter counter;
        counter.registerWith(f.second);
        json expected = {{"first", model(*f.second, evolution)}};
        quote->setValue(0.05);
        expected["notified"] = counter.take();
        expected["second"] = model(*f.second, evolution);
        quote->setValue(0.04);
        out.addCase(f.first, json::object(), expected);
    }
    out.write();
    return 0;
}
