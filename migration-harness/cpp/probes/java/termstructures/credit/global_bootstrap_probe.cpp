// migration-harness/cpp/probes/java/termstructures/credit/global_bootstrap_probe.cpp
// Reference values for GlobalBootstrap with the traits of the default curves, which have neither a guess for the whole
// curve nor transforms: where the optimizer starts, the first time and after the quotes have moved, and what it finds.

#include <ql/version.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/math/optimization/problem.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/defaultprobabilityhelpers.hpp>
#include <ql/termstructures/credit/piecewisedefaultcurve.hpp>
#include <ql/termstructures/globalbootstrap.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015);
    const Real accuracy = 1.0e-12;

    // Levenberg-Marquardt that keeps the point each minimization starts from
    class Recorder : public OptimizationMethod {
      public:
        EndCriteria::Type minimize(Problem& p, const EndCriteria& endCriteria) override {
            guesses.push_back(p.currentValue());
            return lm_.minimize(p, endCriteria);
        }
        std::vector<Array> guesses;

      private:
        LevenbergMarquardt lm_{accuracy, accuracy, accuracy};
    };

    // quotes the probability of a default until its pillar
    class ProbabilityHelper : public DefaultProbabilityHelper {
      public:
        ProbabilityHelper(const Handle<Quote>& quote, const Date& pillar) : DefaultProbabilityHelper(quote) {
            earliestDate_ = today;
            latestDate_ = latestRelevantDate_ = maturityDate_ = pillarDate_ = pillar;
        }
        Real impliedQuote() const override { return termStructure_->defaultProbability(latestDate_); }
    };

    template <class Traits, class Interpolator>
    void add(ReferenceWriter& out, const std::string& traits) {
        typedef PiecewiseDefaultCurve<Traits, Interpolator, GlobalBootstrap> Curve;
        const std::vector<Real> probabilities = {0.010, 0.025, 0.070, 0.180};
        const std::vector<Integer> years = {1, 2, 5, 10};
        std::vector<ext::shared_ptr<SimpleQuote>> quotes;
        std::vector<ext::shared_ptr<DefaultProbabilityHelper>> helpers;
        for (Size i = 0; i < years.size(); ++i) {
            quotes.push_back(ext::make_shared<SimpleQuote>(probabilities[i]));
            helpers.push_back(ext::make_shared<ProbabilityHelper>(Handle<Quote>(quotes.back()),
                                                                  today + years[i] * Years));
        }
        const auto recorder = ext::make_shared<Recorder>();
        const typename Curve::bootstrap_type bootstrap(accuracy, recorder);
        const Curve curve(today, helpers, Actual365Fixed(), bootstrap);
        json steps = json::array();
        for (const Real shift : {0.0, 0.004}) {
            for (const auto& q : quotes)
                q->setValue(q->value() + shift);
            const std::vector<Real> data = curve.data();
            const Array& guess = recorder->guesses.back();
            steps.push_back(json{{"shift", shift},
                                 {"guess", std::vector<Real>(guess.begin(), guess.end())},
                                 {"data", data},
                                 {"bootstraps", recorder->guesses.size()}});
        }
        out.addCase(traits, json{{"probabilities", probabilities}, {"years", years}}, steps);
    }
}

int main() {
    ReferenceWriter out("termstructures/credit/global_bootstrap", QL_VERSION, "global_bootstrap_probe");
    Settings::instance().evaluationDate() = today;
    add<HazardRate, BackwardFlat>(out, "hazard_rate");
    add<SurvivalProbability, LogLinear>(out, "survival_probability");
    add<DefaultDensity, Linear>(out, "default_density");
    out.write();
    return 0;
}
