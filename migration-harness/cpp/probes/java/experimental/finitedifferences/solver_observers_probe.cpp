// The solvers of the Ornstein-Uhlenbeck processes with jumps hear of a change of their process: they tell their
// observers, and calculate again when they are asked next.

#include <ql/experimental/finitedifferences/fdmextoujumpsolver.hpp>
#include <ql/experimental/finitedifferences/fdmklugeextousolver.hpp>
#include <ql/experimental/finitedifferences/fdmsimple2dextousolver.hpp>
#include <ql/experimental/finitedifferences/fdmsimple3dextoujumpsolver.hpp>
#include <ql/experimental/processes/extendedornsteinuhlenbeckprocess.hpp>
#include <ql/experimental/processes/extouwithjumpsprocess.hpp>
#include <ql/experimental/processes/klugeextouprocess.hpp>
#include <ql/methods/finitedifferences/meshers/fdmmeshercomposite.hpp>
#include <ql/methods/finitedifferences/meshers/uniform1dmesher.hpp>
#include <ql/methods/finitedifferences/stepconditions/fdmstepconditioncomposite.hpp>
#include <ql/methods/finitedifferences/utilities/fdminnervaluecalculator.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "common.hpp"

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    class Counter : public Observer {
      public:
        void update() override { ++count; }
        int count = 0;
    };

    class Zero : public FdmInnerValueCalculator {
      public:
        Real innerValue(const FdmLinearOpIterator&, Time) override {
            ++calls;
            return 0.0;
        }
        Real avgInnerValue(const FdmLinearOpIterator& iter, Time t) override { return innerValue(iter, t); }
        int calls = 0;
    };

    FdmSolverDesc description(const ext::shared_ptr<FdmMesher>& mesher, const ext::shared_ptr<Zero>& zero) {
        auto conditions = ext::make_shared<FdmStepConditionComposite>(std::list<std::vector<Time>>(),
                                                                      FdmStepConditionComposite::Conditions());
        return {mesher, FdmBoundaryConditionSet(), conditions, zero, 0.25, 4, 0};
    }

    template <class Solver, class Process, class Value>
    json observed(const ext::shared_ptr<Process>& process, const ext::shared_ptr<FdmMesher>& mesher, Value value) {
        auto curve = ext::make_shared<FlatForward>(Date(15, January, 2024), 0.05, Actual365Fixed());
        auto zero = ext::make_shared<Zero>();
        auto solver = ext::make_shared<Solver>(Handle<Process>(process), curve, description(mesher, zero));
        Counter counter;
        counter.registerWith(solver);
        json calls = json::array({zero->calls});
        const auto ask = [&] {
            value(*solver);
            calls.push_back(zero->calls);
        };
        ask();
        ask();
        json notifications = json::array({counter.count});
        process->notifyObservers();
        notifications.push_back(counter.count);
        ask();
        return {{"notifications", notifications}, {"inner values", calls}};
    }
}

int main() {
    jqml_harness::ReferenceWriter out("experimental/finitedifferences/solver/observers", QL_VERSION, "solver_observers_probe");
    const auto level = [](Time) { return 0.0; };
    auto ou = ext::make_shared<ExtendedOrnsteinUhlenbeckProcess>(1.0, 0.3, 0.0, level);
    auto jumps = ext::make_shared<ExtOUWithJumpsProcess>(ou, 0.0, 4.0, 2.0, 4.0);
    auto other = ext::make_shared<ExtendedOrnsteinUhlenbeckProcess>(0.5, 0.25, 0.0, level);
    auto pair = ext::make_shared<KlugeExtOUProcess>(0.4, jumps, other);
    auto x = ext::make_shared<Uniform1dMesher>(-2.0, 2.0, 5);
    auto y = ext::make_shared<Uniform1dMesher>(0.0, 2.0, 4);
    auto two = ext::make_shared<FdmMesherComposite>(x, y);
    auto three = ext::make_shared<FdmMesherComposite>(x, y, x);

    const auto xy = [](const auto& s) { s.valueAt(0.0, 0.5); };
    const auto xyz = [](const auto& s) { s.valueAt(0.0, 0.5, 0.0); };
    const json inputs{{"meshes", {{-2.0, 2.0, 5}, {0.0, 2.0, 4}, {-2.0, 2.0, 5}}}, {"maturity", 0.25}, {"time steps", 4}};
    out.addCase("ext OU with jumps", inputs, observed<FdmExtOUJumpSolver>(jumps, two, xy));
    out.addCase("Kluge ext OU", inputs, observed<FdmKlugeExtOUSolver<3>>(pair, three, [](const auto& s) {
                    s.valueAt({0.0, 0.5, 0.0});
                }));
    out.addCase("simple 2d ext OU", inputs, observed<FdmSimple2dExtOUSolver>(ou, two, xy));
    out.addCase("simple 3d ext OU with jumps", inputs, observed<FdmSimple3dExtOUJumpSolver>(jumps, three, xyz));
    out.write();
    return 0;
}
