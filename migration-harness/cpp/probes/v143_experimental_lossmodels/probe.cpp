// Reference values for the default loss models that build the loss
// distribution of a basket from a constant-loss latent model:
//
//   binomiallossmodel.hpp   BinomialLossModel (O'Kane's adjusted binomial)
//   recursivelossmodel.hpp  RecursiveLossModel (Andersen, Sidenius, Basu)
//
// Both are driven through Basket, the only public caller of most of their
// statistics, and the binomial steps also through a derived class.
//
// Two results are undefined in C++ and are flagged here instead of computed:
//   - percentile() steps back from the first point of the map when the
//     probability of no loss is already above the percentile;
//   - expectedShortfall() does the same, and reads past the last point when
//     only that one reaches the percentile.

#include <ql/currencies/america.hpp>
#include <ql/experimental/credit/basket.hpp>
#include <ql/experimental/credit/binomiallossmodel.hpp>
#include <ql/experimental/credit/constantlosslatentmodel.hpp>
#include <ql/experimental/credit/defaultprobabilitykey.hpp>
#include <ql/experimental/credit/pool.hpp>
#include <ql/experimental/credit/recursivelossmodel.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace QuantLib;

namespace {

typedef std::vector<Real> Row;
typedef std::vector<Row> Matrix2;

const Date TODAY(15, January, 2024);
const std::vector<Integer> YEARS = {0, 1, 5, 10};
const Row PERCENTILES = {0.0, 0.2, 0.5, 0.75, 0.9, 0.95, 0.99, 0.9999, 1.0};
const Row MKT_GRID = {-6.0, -2.5, -1.0, -0.25, 0.0, 0.4, 1.75, 3.0};

bool g_first = true;

void key(const std::string& name) {
    if (!g_first) std::cout << ",\n";
    g_first = false;
    std::cout << "  \"" << name << "\": ";
}

void number(Real v) {
    if (std::isnan(v))
        std::cout << "\"nan\"";
    else if (std::isinf(v))
        std::cout << (v > 0 ? "\"inf\"" : "\"-inf\"");
    else
        std::cout << std::setprecision(17) << v;
}

void emit(const std::string& name, Real v) {
    key(name);
    number(v);
}

void emit(const std::string& name, const Row& v) {
    key(name);
    std::cout << "[";
    for (Size i = 0; i < v.size(); ++i) {
        if (i) std::cout << ", ";
        number(v[i]);
    }
    std::cout << "]";
}

void emit(const std::string& name, const std::string& v) {
    key(name);
    std::cout << "\"" << v << "\"";
}

struct Pool5 {
    Row hazards, notionals, recoveries;
    Real attach, detach;
};

ext::shared_ptr<Basket> makeBasket(const Pool5& p) {
    DefaultProbKey k =
        NorthAmericaCorpDefaultKey(USDCurrency(), SeniorSec, Period(0, Weeks), 1);
    auto pool = ext::make_shared<Pool>();
    std::vector<std::string> names;
    for (Size i = 0; i < p.hazards.size(); ++i) {
        Handle<DefaultProbabilityTermStructure> curve(ext::make_shared<FlatHazardRate>(
            TODAY, Handle<Quote>(ext::make_shared<SimpleQuote>(p.hazards[i])),
            Actual365Fixed()));
        std::vector<Issuer::key_curve_pair> probs;
        probs.emplace_back(k, curve);
        names.push_back("N" + std::to_string(i));
        pool->add(names.back(), Issuer(probs), k);
    }
    return ext::make_shared<Basket>(TODAY, names, p.notionals, pool, p.attach, p.detach,
                                    ext::make_shared<FaceValueClaim>());
}

ext::shared_ptr<GaussianConstantLossLM> gaussian(const Matrix2& w, const Row& rr) {
    return ext::make_shared<GaussianConstantLossLM>(
        w, rr, LatentModelIntegrationType::GaussianQuadrature,
        GaussianCopulaPolicy::initTraits());
}

ext::shared_ptr<TConstantLossLM> student(const Matrix2& w, const Row& rr,
                                         LatentModelIntegrationType::LatentModelIntegrationType t) {
    TCopulaPolicy::initTraits traits;
    traits.tOrders = std::vector<Integer>(w[0].size() + 1, 5);
    return ext::make_shared<TConstantLossLM>(w, rr, t, traits);
}

class ExposedBinomial : public GaussianBinomialLossModel {
  public:
    using GaussianBinomialLossModel::GaussianBinomialLossModel;
    using GaussianBinomialLossModel::averageLoss;
    using GaussianBinomialLossModel::condTrancheLoss;
    using GaussianBinomialLossModel::expConditionalLgd;
    using GaussianBinomialLossModel::expectedDistribution;
    using GaussianBinomialLossModel::lossPoints;
    using GaussianBinomialLossModel::lossProbability;
};

// Index of the first point whose cumulative probability is above p.
Size firstAbove(const Row& cdf, Real p, bool orEqual) {
    Size i = 0;
    while (i < cdf.size() && !(cdf[i] > p || (orEqual && cdf[i] == p))) ++i;
    return i;
}

// Every statistic Basket offers for a model that has a loss distribution.
void emitBasket(const std::string& tag, const ext::shared_ptr<Basket>& basket, bool binomial) {
    for (Integer y : YEARS) {
        Date d = TODAY + Period(y, Years);
        std::string t = tag + "_" + std::to_string(y) + "y";
        Real etl = 0.0;
        try {
            etl = basket->expectedTrancheLoss(d);
        } catch (std::exception& e) {
            emit(t + "_error", std::string(e.what()));
            continue;
        }
        emit(t + "_etl", etl);
        std::map<Real, Probability> dist = basket->lossDistribution(d);
        Row losses, cdf;
        for (const auto& e : dist) {
            losses.push_back(e.first);
            cdf.push_back(e.second);
        }
        emit(t + "_losses", losses);
        emit(t + "_cdf", cdf);

        key(t + "_percentiles");
        std::cout << "[";
        for (Size k = 0; k < PERCENTILES.size(); ++k) {
            Real p = PERCENTILES[k];
            if (k) std::cout << ", ";
            bool shortcut = cdf.size() == 1 || p == 1.0 || p == 0.0 ||
                            (binomial ? cdf[0] >= p : cdf[0] >= 1.0);
            Size i = firstAbove(cdf, p, false);
            if (shortcut || (i > 0 && i < cdf.size()))
                number(basket->percentile(d, p));
            else
                std::cout << "\"undefined\"";
        }
        std::cout << "]";

        key(t + "_shortfalls");
        std::cout << "[";
        for (Size k = 0; k < PERCENTILES.size(); ++k) {
            Real p = PERCENTILES[k];
            if (k) std::cout << ", ";
            Size i = firstAbove(cdf, p, true);
            if (y == 0 || (i > 0 && i + 1 != cdf.size())) {
                try {
                    number(basket->expectedShortfall(d, p));
                } catch (std::exception& e) {
                    std::cout << "\"" << e.what() << "\"";
                }
            } else
                std::cout << "\"undefined\"";
        }
        std::cout << "]";
    }
}

void emitBinomialSteps(const std::string& tag, const Pool5& p, const Matrix2& w) {
    auto basket = makeBasket(p);
    auto lm = gaussian(w, p.recoveries);
    auto model = ext::make_shared<ExposedBinomial>(lm);
    basket->setLossModel(model);
    for (Integer y : YEARS) {
        Date d = TODAY + Period(y, Years);
        std::string t = tag + "_" + std::to_string(y) + "y";
        basket->expectedTrancheLoss(d); // hands the basket to the model
        Row nots = basket->remainingNotionals(d);
        Row inv = basket->remainingProbabilities(d);
        for (Size i = 0; i < inv.size(); ++i) inv[i] = lm->inverseCumulativeY(inv[i], i);
        Row points = model->lossPoints(d);
        emit(t + "_loss_points", points);
        emit(t + "_expected_distribution", model->expectedDistribution(d));
        Row density, tranche, average;
        for (Real m : MKT_GRID) {
            Row mv(w[0].size(), m);
            for (Real x : model->lossProbability(d, nots, inv, mv)) density.push_back(x);
            tranche.push_back(model->condTrancheLoss(d, points, nots, inv, mv));
            average.push_back(model->averageLoss(d, nots, mv));
        }
        emit(t + "_cond_density", density);
        emit(t + "_cond_tranche_loss", tranche);
        emit(t + "_average_loss", average);
        emit(t + "_cond_lgd", model->expConditionalLgd(d, Row(w[0].size(), 0.4)));
    }
}

template <class CP>
void emitRecursive(const std::string& tag, const Pool5& p,
                   const ext::shared_ptr<ConstantLossLatentmodel<CP> >& lm, Size nBuckets) {
    auto basket = makeBasket(p);
    auto model = ext::make_shared<RecursiveLossModel<CP> >(lm, nBuckets);
    basket->setLossModel(model);
    emitBasket(tag, basket, false);
    // From one year on: the Student-t inversion fails for a zero probability.
    for (Integer y : {1, 5, 10})
        emit(tag + "_" + std::to_string(y) + "y_loss_probability",
             model->lossProbability(TODAY + Period(y, Years)));
}

} // namespace

int main() {
    Settings::instance().evaluationDate() = TODAY;
    std::cout << "{\n";

    const Pool5 homogeneous = {Row(10, 0.02), Row(10, 100.0), Row(10, 0.4), 0.03, 0.06};
    const Pool5 whole = {Row(10, 0.02), Row(10, 100.0), Row(10, 0.4), 0.0, 1.0};
    const Pool5 mixed = {{0.008, 0.015, 0.025, 0.035, 0.06},
                         {100.0, 150.0, 80.0, 200.0, 120.0},
                         {0.4, 0.45, 0.35, 0.5, 0.2},
                         0.05,
                         0.3};
    // One name is sure to default, one loses nothing when it does.
    const Pool5 extreme = {{5.0, 0.03, 0.03}, {100.0, 100.0, 50.0}, {0.4, 1.0, 0.0}, 0.0, 0.5};
    const Pool5 doomed = {Row(3, 5.0), Row(3, 100.0), Row(3, 0.4), 0.1, 0.9};
    const Pool5 lossless = {Row(3, 0.03), Row(3, 100.0), Row(3, 1.0), 0.0, 0.5};
    const Pool5 single = {{0.04}, {250.0}, {0.3}, 0.1, 0.4};

    const Matrix2 w10(10, Row(1, std::sqrt(0.3)));
    const Matrix2 w5 = {{0.5}, {0.6}, {0.4}, {0.55}, {0.3}};
    const Matrix2 w5two = {{0.5, 0.2}, {0.6, -0.1}, {0.4, 0.3}, {0.55, 0.0}, {0.3, 0.45}};
    const Matrix2 w3(3, Row(1, 0.5));
    const Matrix2 w1 = {{0.45}};

    const std::vector<std::tuple<std::string, Pool5, Matrix2> > cases = {
        {"homogeneous", homogeneous, w10}, {"whole", whole, w10}, {"mixed", mixed, w5},
        {"twofactor", mixed, w5two},       {"extreme", extreme, w3}, {"doomed", doomed, w3},
        {"lossless", lossless, w3},        {"single", single, w1}};

    for (const auto& c : cases) {
        const std::string& name = std::get<0>(c);
        const Pool5& p = std::get<1>(c);
        const Matrix2& w = std::get<2>(c);
        auto basket = makeBasket(p);
        basket->setLossModel(ext::make_shared<GaussianBinomialLossModel>(gaussian(w, p.recoveries)));
        emitBasket("binomial_" + name, basket, true);
        emitBinomialSteps("binomial_" + name, p, w);
        // The recursion has no loss unit when nobody can lose anything.
        if (name != "lossless")
            emitRecursive<GaussianCopulaPolicy>("recursive_" + name, p, gaussian(w, p.recoveries), 1);
    }
    emitRecursive<GaussianCopulaPolicy>("recursive_mixed_3buckets", mixed,
                                        gaussian(w5, mixed.recoveries), 3);
    emitRecursive<GaussianCopulaPolicy>("recursive_mixed_10buckets", mixed,
                                        gaussian(w5, mixed.recoveries), 10);

    // Student-t copula.
    {
        auto basket = makeBasket(mixed);
        basket->setLossModel(ext::make_shared<TBinomialLossModel>(
            student(w5, mixed.recoveries, LatentModelIntegrationType::GaussianQuadrature)));
        emitBasket("binomial_student", basket, true);
        emitRecursive<TCopulaPolicy>(
            "recursive_student", mixed,
            student(w5, mixed.recoveries, LatentModelIntegrationType::GaussianQuadrature), 1);
    }
    // The trapezoid integration has no vector version: only scalars work.
    {
        Date d = TODAY + Period(5, Years);
        auto lm = student(w5, mixed.recoveries, LatentModelIntegrationType::Trapezoid);
        auto binomial = makeBasket(mixed);
        binomial->setLossModel(ext::make_shared<TBinomialLossModel>(lm));
        emit("trapezoid_binomial_etl", binomial->expectedTrancheLoss(d));
        auto recursive = makeBasket(mixed);
        recursive->setLossModel(ext::make_shared<RecursiveLossModel<TCopulaPolicy> >(lm));
        emit("trapezoid_recursive_etl", recursive->expectedTrancheLoss(d));
        for (const auto& b : {binomial, recursive}) {
            std::string message;
            try {
                b->lossDistribution(d);
            } catch (std::exception& e) {
                message = e.what();
            }
            emit(b == binomial ? "trapezoid_binomial_error" : "trapezoid_recursive_error", message);
        }
    }

    // A recursive model keeps the loss multiples of the first basket it saw.
    {
        Pool5 other = mixed;
        other.notionals = {300.0, 50.0, 120.0, 60.0, 90.0};
        auto lm = gaussian(w5, mixed.recoveries);
        auto model = ext::make_shared<RecursiveGaussLossModel>(lm);
        auto first = makeBasket(mixed);
        first->setLossModel(model);
        first->expectedTrancheLoss(TODAY);
        auto second = makeBasket(other);
        second->setLossModel(model);
        emitBasket("recursive_reused", second, false);
        auto fresh = makeBasket(other);
        fresh->setLossModel(ext::make_shared<RecursiveGaussLossModel>(lm));
        emitBasket("recursive_fresh", fresh, false);
    }

    // No bucket at all: the loss unit is infinite.
    {
        auto basket = makeBasket(mixed);
        basket->setLossModel(ext::make_shared<RecursiveGaussLossModel>(gaussian(w5, mixed.recoveries), 0));
        emit("recursive_0buckets_etl", basket->expectedTrancheLoss(TODAY + Period(5, Years)));
    }
    // The latent model on the evaluation date, when nobody can have defaulted.
    {
        auto lm = gaussian(w5, mixed.recoveries);
        lm->resetBasket(makeBasket(mixed));
        emit("latent_today_default_correlation",
             Row{lm->defaultCorrelation(TODAY, 0, 0), lm->defaultCorrelation(TODAY, 0, 1)});
        emit("latent_today_prob_of_default", lm->probOfDefault(0, TODAY));
        emit("latent_today_prob_at_least_n",
             Row{lm->probAtLeastNEvents(0, TODAY), lm->probAtLeastNEvents(1, TODAY)});
    }
    // A model of another size than the basket.
    {
        auto lm = gaussian(w3, Row(3, 0.4));
        std::string message;
        auto basket = makeBasket(mixed);
        basket->setLossModel(ext::make_shared<GaussianBinomialLossModel>(lm));
        try {
            basket->expectedTrancheLoss(TODAY);
        } catch (std::exception& e) {
            message = e.what();
        }
        emit("wrong_size_error", message);
    }
    std::cout << "\n}\n";
    return 0;
}
