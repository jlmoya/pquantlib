// migration-harness/cpp/probes/java/experimental/credit/basket_models_probe.cpp
// Loss models of a basket that are choices of template arguments: the generators of the random models, and the models on
// which a base correlation model can stand. The basket is that of the BasketLosses example.

#include <ql/currencies/europe.hpp>
#include <ql/experimental/credit/basecorrelationlossmodel.hpp>
#include <ql/experimental/credit/binomiallossmodel.hpp>
#include <ql/experimental/credit/constantlosslatentmodel.hpp>
#include <ql/experimental/credit/inhomogeneouspooldef.hpp>
#include <ql/experimental/credit/randomdefaultlatentmodel.hpp>
#include <ql/experimental/credit/randomlosslatentmodel.hpp>
#include <ql/experimental/credit/spotlosslatentmodel.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include <cmath>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Size names = 10;
    const Size simulations = 500;
    const BigNatural seed = 2863311530UL;
    const std::vector<Real> recoveries(names, 0.4);

    typedef RandomSequenceGenerator<BoxMullerGaussianRng<MersenneTwisterUniformRng>> BoxMuller;
    typedef RandomSequenceGenerator<PolarStudentTRng<MersenneTwisterUniformRng>> PolarT;

    ext::shared_ptr<Basket> makeBasket(const Date& today, Real scale = 1.0) {
        auto pool = ext::make_shared<Pool>();
        const NorthAmericaCorpDefaultKey key(EURCurrency(), SeniorSec, Period(), 1.0);
        std::vector<std::string> issuers;
        for (Size i = 0; i < names; i++) {
            Handle<DefaultProbabilityTermStructure> curve(
                ext::make_shared<FlatHazardRate>(0, TARGET(), scale * (i == 0 ? 0.001 : 0.01 * Real(i)), Actual365Fixed()));
            curve->enableExtrapolation();
            issuers.push_back("Acme" + std::to_string(i));
            pool->add(issuers.back(), Issuer({{key, curve}}), key);
        }
        return ext::make_shared<Basket>(today, issuers, std::vector<Real>(names, 100.0), pool, 0.03, 0.06);
    }

    Date after(Integer years) { return TARGET().advance(Settings::instance().evaluationDate(), years, Years); }

    void random(ReferenceWriter& out, const std::string& name, const ext::shared_ptr<Basket>& basket,
                const ext::shared_ptr<DefaultLossModel>& model) {
        basket->setLossModel(model);
        const Date d = after(5);
        json atLeast = json::array();
        for (Size n = 0; n <= 4; n++)
            atLeast.push_back(basket->probAtLeastNEvents(n, d));
        out.addCase(name, {{"simulations", simulations}},
                    {{"expected tranche loss", {basket->expectedTrancheLoss(after(1)), basket->expectedTrancheLoss(d)}},
                     {"at least n", atLeast},
                     {"percentile", basket->percentile(d, 0.9)},
                     {"correlation", basket->defaultCorrelation(d, 8, 9)}});
    }

    template <class Model>
    struct Inspect : Model {
        using Model::Model;
        using Model::update;

        json state(const ext::shared_ptr<Basket>& basket) const {
            const Real loss = basket->expectedTrancheLoss(after(5));
            Size events = 0, days = 0;
            for (const auto& path : this->simsBuffer_)
                for (const auto& event : path) {
                    ++events;
                    days += event.dayFromRef;
                }
            return {{"paths", this->simsBuffer_.size()}, {"events", events}, {"days", days}, {"loss", loss}};
        }
    };

    template <class Factory>
    void resets(ReferenceWriter& out, const std::string& name, Factory make) {
        const Date today = Settings::instance().evaluationDate();
        auto initial = makeBasket(today);
        auto changed = makeBasket(today, 4.0);
        auto model = make();
        initial->setLossModel(model);
        json states;
        states["initial"] = model->state(initial);
        changed->setLossModel(model);
        states["reset"] = model->state(changed);
        model->update();
        states["updated"] = model->state(changed);
        auto fresh = make();
        changed->setLossModel(fresh);
        states["fresh"] = fresh->state(changed);
        out.addCase(name, {{"simulations", simulations}, {"hazard scale", 4.0}}, states);
    }

    template <class Base>
    void baseCorrelation(ReferenceWriter& out, const std::string& name, const ext::shared_ptr<Basket>& basket,
                         const typename Base::copulaType::initTraits& traits) {
        std::vector<std::vector<Handle<Quote>>> correlations;
        std::vector<ext::shared_ptr<SimpleQuote>> quotes;
        for (Real c : {0.05, 0.15, 0.10, 0.25}) {
            quotes.push_back(ext::make_shared<SimpleQuote>(c));
            if (correlations.empty() || correlations.back().size() == 2)
                correlations.emplace_back();
            correlations.back().emplace_back(quotes.back());
        }
        const Handle<BaseCorrelationTermStructure<BilinearInterpolation>> surface(
            ext::make_shared<BaseCorrelationTermStructure<BilinearInterpolation>>(
                0, TARGET(), Unadjusted, std::vector<Period>{1 * Years, 5 * Years}, std::vector<Real>{0.03, 0.12},
                correlations, Actual365Fixed()));
        basket->setLossModel(
            ext::make_shared<BaseCorrelationLossModel<Base, BilinearInterpolation>>(surface, recoveries, traits));
        json losses = json::array();
        for (Integer years : {1, 3, 5})
            losses.push_back(basket->expectedTrancheLoss(after(years)));
        quotes.back()->setValue(0.30);
        losses.push_back(basket->expectedTrancheLoss(after(5)));
        out.addCase(name, {{"base correlation", true}}, losses);
    }
}

int main() {
    ReferenceWriter out("java/experimental/credit/basket/models", QL_VERSION, "basket_models_probe");
    const Date today(19, March, 2014);
    Settings::instance().evaluationDate() = today;
    const auto basket = makeBasket(today);

    const std::vector<std::vector<Real>> weights(names, {std::sqrt(0.05)});
    const std::vector<std::vector<Real>> spotWeights(2 * names, {std::sqrt(0.05)});
    TCopulaPolicy::initTraits orders;
    orders.tOrders = {3, 3};
    const GaussianCopulaPolicy::initTraits none{};
    const auto quadrature = LatentModelIntegrationType::GaussianQuadrature;

    const auto gaussian = ext::make_shared<GaussianConstantLossLM>(weights, recoveries, quadrature, none);
    const auto student =
        ext::make_shared<TConstantLossLM>(weights, recoveries, LatentModelIntegrationType::Trapezoid, orders);
    const auto gaussianSpot = ext::make_shared<GaussianSpotLossLM>(spotWeights, recoveries, 2.2, quadrature, none);
    const auto studentSpot = ext::make_shared<TSpotLossLM>(spotWeights, recoveries, 2.2, quadrature, orders);

    random(out, "defaults, Gaussian, Sobol", basket,
           ext::make_shared<RandomDefaultLM<GaussianCopulaPolicy>>(gaussian, recoveries, simulations, 1e-6, seed));
    random(out, "defaults, Gaussian, Box-Muller", basket,
           ext::make_shared<RandomDefaultLM<GaussianCopulaPolicy, BoxMuller>>(gaussian, recoveries, simulations, 1e-6,
                                                                              seed));
    random(out, "defaults, Student, Sobol", basket,
           ext::make_shared<RandomDefaultLM<TCopulaPolicy>>(student, recoveries, simulations, 1e-6, seed));
    random(out, "defaults, Student, polar", basket,
           ext::make_shared<RandomDefaultLM<TCopulaPolicy, PolarT>>(student, recoveries, simulations, 1e-6, seed));
    random(out, "losses, Gaussian, Box-Muller", basket,
           ext::make_shared<RandomLossLM<GaussianCopulaPolicy, BoxMuller>>(gaussianSpot, simulations, 1e-6, seed));
    random(out, "losses, Student, polar", basket,
           ext::make_shared<RandomLossLM<TCopulaPolicy, PolarT>>(studentSpot, simulations, 1e-6, seed));

    baseCorrelation<GaussianLHPLossModel>(out, "Gaussian large homogeneous pool", basket, none);
    baseCorrelation<GaussianBinomialLossModel>(out, "Gaussian binomial", basket, none);
    baseCorrelation<TBinomialLossModel>(out, "Student binomial", basket, orders);
    baseCorrelation<IHGaussPoolLossModel>(out, "Gaussian inhomogeneous pool", basket, none);

    resets(out, "reset defaults", [&] {
        return ext::make_shared<Inspect<RandomDefaultLM<GaussianCopulaPolicy>>>(
            gaussian, recoveries, simulations, 1e-6, seed);
    });
    resets(out, "reset losses", [&] {
        return ext::make_shared<Inspect<RandomLossLM<GaussianCopulaPolicy, BoxMuller>>>(
            gaussianSpot, simulations, 1e-6, seed);
    });
    out.write();
    return 0;
}
