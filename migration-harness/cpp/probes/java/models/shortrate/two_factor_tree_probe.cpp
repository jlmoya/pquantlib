// migration-harness/cpp/probes/java/models/shortrate/two_factor_tree_probe.cpp
// The tree of a two-factor model: bond values at a slice and at the root for both signs of the correlation, and the joint process of the
// two variables.

#include "../../common.hpp"
#include <ql/discretizedasset.hpp>
#include <ql/models/shortrate/twofactormodels/g2.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using jqml_harness::json;

namespace {

    json numbers(const Array& a) {
        json result = json::array();
        for (const Real x : a)
            result.push_back(x);
        return result;
    }

}

int main() {
    jqml_harness::ReferenceWriter out("models/shortrate/two/factor/tree", QL_VERSION, "two_factor_tree_probe");
    const Date today(15, February, 2002);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.04875825, Actual365Fixed()));
    for (const Real rho : {-0.76, 0.0, 0.4}) {
        const auto model = ext::make_shared<G2>(curve, 0.501, 0.0118, 0.0526, 0.0093, rho);
        for (const Size steps : {4, 12}) {
            const TimeGrid grid(3.0, steps);
            const auto tree = model->tree(grid);
            DiscretizedDiscountBond bond;
            bond.initialize(tree, 3.0);
            bond.rollback(grid[2]);
            const json slice = numbers(bond.values());
            out.addCase("tree, rho " + std::to_string(rho) + ", steps " + std::to_string(steps), {{"rho", rho}, {"steps", steps}},
                        {{"slice", slice}, {"present_value", bond.presentValue()}});
        }
        const auto process = model->dynamics()->process();
        const Array x{0.01, -0.02}, dw{0.3, -1.1};
        json diffusion = json::array();
        const Matrix sigma = process->diffusion(0.5, x);
        for (Size i = 0; i < sigma.rows(); ++i)
            for (Size j = 0; j < sigma.columns(); ++j)
                diffusion.push_back(sigma[i][j]);
        out.addCase("process, rho " + std::to_string(rho), {{"rho", rho}, {"x", numbers(x)}, {"dw", numbers(dw)}},
                    {{"initial", numbers(process->initialValues())},
                     {"drift", numbers(process->drift(0.5, x))},
                     {"diffusion", diffusion},
                     {"evolve", numbers(process->evolve(0.5, x, 0.25, dw))}});
    }
    out.write();
    return 0;
}
