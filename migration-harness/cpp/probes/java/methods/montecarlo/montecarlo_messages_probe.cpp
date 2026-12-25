// migration-harness/cpp/probes/java/methods/montecarlo/montecarlo_messages_probe.cpp
// Refusals of the Monte Carlo classes, Brownian bridges on repeated and unsorted times, and a calibration without paths.

#include <ql/version.hpp>
#include <ql/instruments/payoffs.hpp>
#include <ql/math/randomnumbers/rngtraits.hpp>
#include <ql/methods/finitedifferences/tridiagonaloperator.hpp>
#include <ql/methods/finitedifferences/utilities/smilesectionrndcalculator.hpp>
#include <ql/methods/montecarlo/brownianbridge.hpp>
#include <ql/methods/montecarlo/longstaffschwartzpathpricer.hpp>
#include <ql/methods/montecarlo/lsmbasissystem.hpp>
#include <ql/methods/montecarlo/multipathgenerator.hpp>
#include <ql/methods/montecarlo/parametricexercise.hpp>
#include <ql/methods/montecarlo/pathgenerator.hpp>
#include <ql/pricingengines/vanilla/mcamericanengine.hpp>
#include <ql/processes/ornsteinuhlenbeckprocess.hpp>
#include <ql/processes/stochasticprocessarray.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    std::string message(const std::function<void()>& f) {
        try {
            f();
        } catch (const std::exception& e) {
            return e.what();
        }
        return "none";
    }

    void bridges(ReferenceWriter& out) {
        const std::vector<Real> variates = {0.3, -1.2, 0.7, 1.9, -0.4};
        for (const auto& times : std::vector<std::vector<Time>>{{0.5, 1.0, 1.5, 3.0, 4.0}, {1.0, 1.0, 1.0, 1.0, 1.0}, {0.5, 1.0, 1.0, 2.0, 2.0},
                                                                {1.0, 0.5, 2.0, 1.5, 3.0}, {0.0, 1.0, 2.0, 3.0, 4.0}, {-1.0, 1.0, 2.0, 3.0, 4.0}}) {
            const BrownianBridge bridge(times);
            std::vector<Real> path(5);
            bridge.transform(variates.begin(), variates.end(), path.begin());
            out.addCase("brownian bridge", {{"times", times}, {"variates", variates}},
                        {{"left", bridge.leftWeight()}, {"right", bridge.rightWeight()}, {"deviation", bridge.stdDeviation()}, {"path", path}});
        }
    }
}

int main() {
    ReferenceWriter out("methods/montecarlo/montecarlo_messages", QL_VERSION, "montecarlo_messages_probe");
    bridges(out);

    typedef PseudoRandom::rsg_type Generator;
    const auto generator = [](Size n) { return PseudoRandom::make_sequence_generator(n, 42); };
    const auto process = ext::make_shared<OrnsteinUhlenbeckProcess>(0.1, 0.2);
    Matrix correlation(2, 2, 0.5);
    correlation[0][0] = correlation[1][1] = 1.0;
    const auto two = ext::make_shared<StochasticProcessArray>(std::vector<ext::shared_ptr<StochasticProcess1D>>{process, process}, correlation);
    const TimeGrid grid(1.0, 4);
    const std::vector<Real> three(3, 0.1);
    std::vector<Real> path(4);
    out.addCase("messages", json::object(),
                {{"bridge", message([&] { BrownianBridge(4).transform(three.begin(), three.end(), path.begin()); })},
                 {"assets", message([&] { MultiPath(0, grid); })},
                 {"path", message([&] { Path(grid, Array(3)); })},
                 {"generator, length", message([&] { PathGenerator<Generator>(process, 1.0, 4, generator(3), false); })},
                 {"generator, grid", message([&] { PathGenerator<Generator>(process, grid, generator(3), false); })},
                 {"several assets", message([&] { MultiPathGenerator<Generator>(two, grid, generator(7)); })},
                 {"several assets, bridge", message([&] { MultiPathGenerator<Generator>(two, grid, generator(8), true).next(); })},
                 {"dimension", message([&] { generator(0); })},
                 {"basis", message([&] { LsmBasisSystem::multiPathBasisSystem(0, 2, LsmBasisSystem::Monomial); })}});

    {
        const Array one(1, 1.0), pair(2, 1.0), triple(3, 1.0), zero(3, 0.0);
        const TridiagonalOperator op(pair, triple, pair), empty(0), singular(pair, zero, pair);
        TridiagonalOperator changed(op);
        Array ones(3, 1.0);
        out.addCase("tridiagonal operator", json::object(),
                    {message([&] { TridiagonalOperator(1); }), message([&] { TridiagonalOperator(one, triple, pair); }),
                     message([&] { TridiagonalOperator(pair, triple, one); }), message([&] { empty.applyTo(pair); }),
                     message([&] { op.applyTo(pair); }), message([&] { empty.solveFor(pair); }), message([&] { op.solveFor(pair); }),
                     message([&] { singular.solveFor(triple); }), message([&] { op.solveFor(triple); }), message([&] { empty.SOR(pair, 1e-8); }),
                     message([&] { op.SOR(pair, 1e-8); }), message([&] { changed.setMidRow(0, 1.0, 1.0, 1.0); }),
                     message([&] { changed.setMidRow(2, 1.0, 1.0, 1.0); })});
    }

    {
        const FlatSmileSection smile(1.0, 0.2, Actual365Fixed());
        const auto shared = ext::make_shared<FlatSmileSection>(1.0, 0.2, Actual365Fixed());
        out.addCase("smile section", json::object(),
                    {message([&] { SmileSectionRNDCalculator(shared, 3, 5.0); }), message([&] { SmileSectionRNDCalculator(shared, 100, -1.5); }),
                     message([&] { SmileSectionRNDCalculator(shared).invcdf(0.5); }), message([&] { SmileSectionRNDCalculator(shared).invcdf(0.5, 1.25); })});
    }

    {
        const auto payoff = ext::make_shared<PlainVanillaPayoff>(Option::Put, 1.0);
        const auto pricer = ext::make_shared<AmericanPathPricer>(payoff, 2, LsmBasisSystem::Monomial);
        const ext::shared_ptr<YieldTermStructure> curve = ext::make_shared<FlatForward>(Date(16, September, 2015), 0.05, Actual365Fixed());
        LongstaffSchwartzPathPricer<Path> longstaff(grid, pricer, curve);
        longstaff.calibrate();
        Array values(5);
        json prices = json::array();
        for (const auto& v : std::vector<std::vector<Real>>{{1.0, 0.9, 0.8, 0.85, 0.7}, {1.0, 1.1, 1.2, 1.1, 1.3}, {1.0, 1.1, 1.2, 1.1, 0.5}}) {
            std::copy(v.begin(), v.end(), values.begin());
            prices.push_back(longstaff(Path(grid, values)));
        }
        out.addCase("calibration without paths", json::object(), {{"prices", prices}, {"probability", longstaff.exerciseProbability()}});
    }
    out.write();
    return 0;
}
