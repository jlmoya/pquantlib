// migration-harness/cpp/probes/java/models/equity/gjr_garch_constraint_probe.cpp
// The constraint of a GJR-GARCH model: what it accepts, its bounds, and a calibration by differential evolution, which
// draws its candidates between these bounds.

#include <ql/version.hpp>
#include <ql/math/optimization/differentialevolution.hpp>
#include <ql/models/calibrationhelper.hpp>
#include <ql/models/equity/gjrgarchmodel.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    class Distance : public CalibrationHelper {
      public:
        Distance(ext::shared_ptr<GJRGARCHModel> model, Size i, Real target)
        : model_(std::move(model)), i_(i), target_(target) {}
        Real calibrationError() override { return model_->params()[i_] - target_; }

      private:
        ext::shared_ptr<GJRGARCHModel> model_;
        Size i_;
        Real target_;
    };

    json list(const Array& a) { return json(std::vector<Real>(a.begin(), a.end())); }
}

int main() {
    ReferenceWriter out("java/models/equity/gjr/garch/constraint", QL_VERSION, "gjr_garch_constraint_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.05, Actual365Fixed()));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed()));
    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0));
    const auto model = [&] {
        return ext::make_shared<GJRGARCHModel>(
            ext::make_shared<GJRGARCHProcess>(r, q, s0, 0.04 / 365.0, 2.0e-6, 0.024, 0.93, 0.059, 0.1, 252.0));
    };
    const std::vector<std::vector<Real>> params = {{2.0e-6, 0.024, 0.93, 0.059, 0.1, 1.0e-4}, {2.0e-6, 0.024, 0.3, -0.4, 0.1, 1.0e-4},
                                                   {2.0e-6, 0.024, 0.4, -0.4, 0.1, 1.0e-4},   {-2.0e-6, 0.024, 0.93, 0.059, 0.1, 1.0e-4},
                                                   {2.0e-6, 1.024, 0.93, 0.059, 0.1, 1.0e-4}, {2.0e-6, 0.024, 0.93, 1.059, -9.0, 1.0e-4}};
    for (Size i = 0; i < params.size(); ++i) {
        const Array x(params[i].begin(), params[i].end());
        const auto m = model(); // the constraint refers to its parameters
        const auto c = m->constraint();
        out.addCase("constraint " + std::to_string(i), {{"params", params[i]}},
                    {{"test", c->test(x)}, {"upper", list(c->upperBound(x))}, {"lower", list(c->lowerBound(x))}});
    }
    {
        const auto m = model();
        std::vector<ext::shared_ptr<CalibrationHelper>> helpers = {ext::make_shared<Distance>(m, 1, 0.3), ext::make_shared<Distance>(m, 2, 0.6),
                                                                   ext::make_shared<Distance>(m, 3, -0.8)};
        DifferentialEvolution method(DifferentialEvolution::Configuration()
                                         .withBounds(true)
                                         .withCrossoverProbability(0.35)
                                         .withPopulationMembers(20)
                                         .withStepsizeWeight(0.7)
                                         .withStrategy(DifferentialEvolution::BestMemberWithJitter)
                                         .withSeed(42));
        const EndCriteria end(30, 10, 1.0e-8, 1.0e-8, 1.0e-8);
        m->calibrate(helpers, method, end, Constraint(), {}, {true, false, false, false, true, true});
        out.addCase("calibration", json::object(), {{"params", list(m->params())}, {"end", int(m->endCriteria())}});
    }
    out.write();
    return 0;
}
