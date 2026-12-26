// migration-harness/cpp/probes/java/experimental/credit/affine_default_curve_probe.cpp
// PiecewiseDefaultCurve with the traits AffineHazardRate: the deterministic hazard rates that, added to those of a
// one-factor affine model, reproduce the spreads of the market.

#include <ql/experimental/credit/interpolatedaffinehazardratecurve.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/models/shortrate/onefactormodels/coxingersollross.hpp>
#include <ql/models/shortrate/onefactormodels/vasicek.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/defaultprobabilityhelpers.hpp>
#include <ql/termstructures/credit/piecewisedefaultcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const Date today(16, September, 2015);

    template <class Interpolator>
    json curve(const ext::shared_ptr<OneFactorAffineModel>& model) {
        const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
        std::vector<ext::shared_ptr<DefaultProbabilityHelper>> helpers;
        std::vector<ext::shared_ptr<SimpleQuote>> quotes;
        const std::vector<std::pair<Integer, Real>> spreads = {{1, 0.0050}, {3, 0.0080}, {5, 0.0110}, {10, 0.0130}};
        for (const auto& [years, spread] : spreads) {
            quotes.push_back(ext::make_shared<SimpleQuote>(spread));
            helpers.push_back(ext::make_shared<SpreadCdsHelper>(
                Handle<Quote>(quotes.back()), years * Years, 0, TARGET(), Quarterly, Following,
                DateGeneration::TwentiethIMM, Actual360(), 0.4, discount));
        }
        PiecewiseDefaultCurve<AffineHazardRate, Interpolator> c(today, helpers, Actual365Fixed(), model);
        const auto values = [&] {
            json survival = json::array(), density = json::array(), hazard = json::array(), conditional = json::array();
            for (Real t : {0.0, 0.5, 1.0, 2.5, 7.0, 9.75}) {
                survival.push_back(c.survivalProbability(t));
                density.push_back(c.defaultDensity(t));
                hazard.push_back(c.hazardRate(t));
                conditional.push_back(c.conditionalSurvivalProbability(t, 10.0, 0.015));
            }
            return json{{"data", c.data()}, {"times", c.times()}, {"survival", survival}, {"density", density},
                        {"hazard", hazard}, {"conditional", conditional}, {"max date", c.maxDate().serialNumber()}};
        };
        const json first = values();
        quotes[1]->setValue(0.0095);
        return {{"first", first}, {"after a quote", values()}};
    }
}

int main() {
    Settings::instance().evaluationDate() = today;
    ReferenceWriter out("java/experimental/credit/affine/default/curve", QL_VERSION, "affine_default_curve_probe");
    const auto cir = ext::make_shared<CoxIngersollRoss>(0.004, 0.006, 0.5, 0.03);
    const auto vasicek = ext::make_shared<Vasicek>(0.004, 0.1, 0.005, 0.002);
    out.addCase("Cox-Ingersoll-Ross, backward flat", {{"model", "cir"}, {"interpolator", "backward flat"}},
                curve<BackwardFlat>(cir));
    out.addCase("Cox-Ingersoll-Ross, linear", {{"model", "cir"}, {"interpolator", "linear"}}, curve<Linear>(cir));
    out.addCase("Vasicek, backward flat", {{"model", "vasicek"}, {"interpolator", "backward flat"}},
                curve<BackwardFlat>(vasicek));
    out.write();
    return 0;
}
