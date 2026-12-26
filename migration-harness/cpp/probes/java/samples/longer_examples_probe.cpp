// migration-harness/cpp/probes/java/samples/longer_examples_probe.cpp
// What the examples of QuantLib print that calculate for longer, line by line; example_outputs_probe.cpp has the others.
// The sources are those of the submodule, unchanged; each one gets a namespace of its own. The headers which they include
// are read before, so that nothing of them falls into the namespace.
//
// Three examples simulate so much that a port in Python needs minutes or hours. For these, names declared in the namespace
// hide those of QuantLib and make the simulations smaller. The lines are those of a program with the smaller numbers.

#include <ql/quantlib.hpp>
#include <ql/version.hpp>
#include <algorithm>
#include <cmath>
#include <ctime>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>
#include "../common.hpp"

#define main example
namespace cds {
#include <Examples/CDS/CDS.cpp>
}
// This one starts from the date of today. Here that is always 16 September 2015.
namespace fitted_bond_curve {
struct Date : QuantLib::Date {
    using QuantLib::Date::Date;
    Date(const QuantLib::Date& d) : QuantLib::Date(d) {}
    static Date todaysDate() { return Date(16, QuantLib::September, 2015); }
};
#include <Examples/FittedBondCurve/FittedBondCurve.cpp>
}
// This one ends without a return statement, which only main() may do. The loop returns 0 after the try block.
#define try for (bool first = true;; first = false) if (!first) return 0; else try
namespace gaussian1d_models {
#include <Examples/Gaussian1dModels/Gaussian1dModels.cpp>
}
#undef try
// This one gives no seed to the firefly algorithm, so that its result changes from run to run; here it is the seed of all
// the others. In 30 dimensions the particle swarm is random too, since Sobol numbers of more than 32 dimensions need some
// random numbers to start with, and the evolution takes minutes in Python: smaller() is main() for 3 and 10 dimensions.
namespace global_optimizer {
struct FireflyAlgorithm : QuantLib::FireflyAlgorithm {
    FireflyAlgorithm(QuantLib::Size agents, QuantLib::ext::shared_ptr<Intensity> intensity,
                     QuantLib::ext::shared_ptr<RandomWalk> randomWalk, QuantLib::Size evolving)
    : QuantLib::FireflyAlgorithm(agents, std::move(intensity), std::move(randomWalk), evolving, 1.0, 0.5, 127) {}
};
#include <Examples/GlobalOptimizer/GlobalOptimizer.cpp>

void title(const char* text) {
    std::cout << std::string(64, '+') << "\n" << text << "\n" << std::string(64, '-') << std::endl;
}

int smaller() {
    std::cout << std::endl;
    title("Firefly Algorithm Test");
    testFirefly();
    title("Hybrid Simulated Annealing Test");
    testGaussianSA(3, 500, 200, 1000.0, 0.1, GaussianSimulatedAnnealing::ResetToBestPoint, 150,
                   GaussianSimulatedAnnealing::EveryNewPoint);
    testGaussianSA(10, 500, 200, 1000.0, 0.001, GaussianSimulatedAnnealing::ResetToBestPoint, 1500,
                   GaussianSimulatedAnnealing::EveryNewPoint);
    title("Particle Swarm Optimization Test");
    testPSO(3);
    testPSO(10);
    title("Simulated Annealing Test");
    testSimulatedAnnealing(3, 10000, 4000);
    testSimulatedAnnealing(10, 10000, 4000);
    title("Differential Evolution Test");
    testDifferentialEvolution(3, 50);
    testDifferentialEvolution(10, 150);
    return 0;
}
}
namespace multicurve_bootstrapping {
#include <Examples/MulticurveBootstrapping/MulticurveBootstrapping.cpp>
}

// A number of simulations in place of 100000; every other number stays.
const std::size_t simulations = 1000;
struct Reduced {
    std::size_t n = 0;
    Reduced() = default;
    Reduced(std::size_t n) : n(n == 100000 ? simulations : n) {}
    operator std::size_t&() { return n; }
    operator std::size_t() const { return n; }
};
namespace basket_losses {
typedef Reduced Size;
#include <Examples/BasketLosses/BasketLosses.cpp>
}
namespace latent_model {
typedef Reduced Size;
#include <Examples/LatentModel/LatentModel.cpp>
}

// The numbers of paths that take the place of those of the example.
namespace market_models {
const std::size_t outer = 8, inner = 15;
std::size_t fewer(std::size_t paths) { return std::min<std::size_t>(paths / 128, 512); }
std::size_t fewerForVegas(std::size_t paths) { return std::min<std::size_t>(paths / 128, 128); }

void collectFewerData(QuantLib::MarketModelEvolver& evolver, QuantLib::MarketModelMultiProduct& product,
                      QuantLib::MarketModelNodeDataProvider& basis, QuantLib::MarketModelExerciseValue& rebate,
                      QuantLib::MarketModelExerciseValue& control, std::size_t paths,
                      std::vector<std::vector<QuantLib::NodeData>>& data) {
    QuantLib::collectNodeData(evolver, product, basis, rebate, control, fewer(paths), data);
}

struct AccountingEngine : QuantLib::AccountingEngine {
    using QuantLib::AccountingEngine::AccountingEngine;
    void multiplePathValues(QuantLib::SequenceStatisticsInc& stats, std::size_t paths) {
        QuantLib::AccountingEngine::multiplePathValues(stats, fewer(paths));
    }
};

struct PathwiseVegasOuterAccountingEngine : QuantLib::PathwiseVegasOuterAccountingEngine {
    using QuantLib::PathwiseVegasOuterAccountingEngine::PathwiseVegasOuterAccountingEngine;
    void multiplePathValues(std::vector<double>& means, std::vector<double>& errors, std::size_t paths) {
        QuantLib::PathwiseVegasOuterAccountingEngine::multiplePathValues(means, errors, fewerForVegas(paths));
    }
};

struct UpperBoundEngine : QuantLib::UpperBoundEngine {
    using QuantLib::UpperBoundEngine::UpperBoundEngine;
    void multiplePathValues(QuantLib::Statistics& stats, std::size_t, std::size_t) {
        QuantLib::UpperBoundEngine::multiplePathValues(stats, outer, inner);
    }
};

#define collectNodeData collectFewerData
#include <Examples/MarketModels/MarketModels.cpp>
#undef collectNodeData
}
#undef main

using namespace jqml_harness;

namespace {

    /** Runs an example as if it were the only one of the process and stores its output, without the times it took. */
    void record(ReferenceWriter& out, const std::string& name, const std::function<int()>& example,
                const json& inputs = {}) {
        const QuantLib::SavedSettings settings;
        QuantLib::IndexManager::instance().clearHistories();
        std::ostringstream text;
        const std::ios standard(nullptr);
        std::cout.copyfmt(standard);
        std::streambuf* const console = std::cout.rdbuf(text.rdbuf());
        const std::clock_t start = std::clock();
        const int status = example();
        const double seconds = double(std::clock() - start) / CLOCKS_PER_SEC;
        std::cout.rdbuf(console);
        std::cout.copyfmt(standard);
        if (status != 0)
            throw std::runtime_error(name + " failed");
        std::cerr << name << ": " << seconds << " s\n";

        std::vector<std::string> lines;
        std::istringstream in(text.str());
        for (std::string line; std::getline(in, line);) {
            if (line.rfind(" time to ", 0) == 0)
                continue;
            for (const char* size : {"training paths, ", "paths, ", "vega Paths, "})
                if (line.rfind(size, 0) == 0) {
                    const std::size_t paths = std::stoul(line.substr(std::string(size).size()));
                    line = size + std::to_string(size[0] == 'v' ? market_models::fewerForVegas(paths)
                                                                : market_models::fewer(paths));
                }
            lines.push_back(line);
        }
        out.addCase(name, inputs, lines);
    }
}

int main() {
    ReferenceWriter out("java/samples/longer/examples", QL_VERSION, "longer_examples_probe");
    const auto program = [](int (*example)(int, char**)) { return [example] { return example(0, nullptr); }; };
    record(out, "CDS", program(cds::example));
    record(out, "MulticurveBootstrapping", program(multicurve_bootstrapping::example));
    record(out, "FittedBondCurve", program(fitted_bond_curve::example));
    record(out, "GlobalOptimizer", global_optimizer::smaller,
           {{"dimensions", {3, 10}}, {"seed of the fireflies", 127}});
    const QuantLib::Array x = {std::numeric_limits<double>::infinity(), 0.0};
    out.addCase("GlobalOptimizer, infinite coordinate", nullptr,
                {{"ackley", std::isnan(global_optimizer::ackley(x))},
                 {"ackleyValues", std::isnan(global_optimizer::ackleyValues(x)[0])},
                 {"eggholder", std::isnan(global_optimizer::eggholder(x))}});
    record(out, "Gaussian1dModels", program(gaussian1d_models::example));
    record(out, "LatentModel", program(latent_model::example), {{"simulations", simulations}});
    const auto paths = [](std::size_t training, std::size_t pricing, std::size_t vegas) {
        return json{{"training", training}, {"pricing", pricing}, {"vegas", vegas},
                    {"outer", market_models::outer}, {"inner", market_models::inner}};
    };
    record(out, "MarketModels", market_models::example, paths(512, 512, 128));
    record(out, "MarketModels, Bermudan", market_models::Bermudan, paths(512, 128, 128));
    record(out, "BasketLosses", program(basket_losses::example), {{"simulations", simulations}});
    out.write();
    return 0;
}
