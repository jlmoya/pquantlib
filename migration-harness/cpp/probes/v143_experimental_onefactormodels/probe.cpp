// Reference values for the Python-only one-factor credit models
// (DefaultProbabilityLatentModel, ConstantLossLatentModel, SpotLossLatentModel,
// RandomDefaultLatentModel, RandomLossLatentModel). They have no C++ class of
// their own; what they compute is written here with the C++ classes it is made
// of:
//
//   onefactorcopula.hpp       the conditional probabilities and the integration
//   lossdistribution.hpp      the probability of n or more defaults
//   spotlosslatentmodel.hpp   the conditional recovery, one factor
//   mt19937uniformrng.hpp,    the simulations; M and Z are drawn from their own
//   normal- and studentt-     distributions
//   distribution.hpp

#include <ql/experimental/credit/lossdistribution.hpp>
#include <ql/experimental/credit/onefactorgaussiancopula.hpp>
#include <ql/experimental/credit/onefactorstudentcopula.hpp>
#include <ql/experimental/credit/spotlosslatentmodel.hpp>
#include <ql/math/distributions/normaldistribution.hpp>
#include <ql/math/distributions/studenttdistribution.hpp>
#include <ql/math/randomnumbers/mt19937uniformrng.hpp>
#include <ql/quotes/simplequote.hpp>

#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace QuantLib;

namespace {

typedef std::vector<Real> Row;
typedef std::function<Real(Real)> Fct;

const Row POOL = {0.02, 0.1, 0.2, 0.35, 0.05};
const Row NOTIONALS = {100.0, 50.0, 80.0, 120.0, 60.0};
const Row RECOVERIES = {0.4, 0.55, 0.2, 0.0, 1.0};
const Row PROBS = {0.0, 1e-12, 1e-3, 0.05, 0.2, 0.9, 1.0};
const Row FACTORS = {-6.0, -2.5, -1.0, 0.0, 0.5, 2.0, 4.5};
const Row MODEL_A = {0.1, 2.2};
const Row RR_MEAN = {0.4, 0.55, 0.2};
const Row RR_LOADING = {0.3, 0.6, 0.0};
const Size PATHS = 200;

bool g_first = true;

void emit(const std::string& name, const Row& v) {
    if (!g_first) std::cout << ",\n";
    g_first = false;
    std::cout << "  \"" << name << "\": [";
    for (Size i = 0; i < v.size(); ++i) {
        if (i) std::cout << ", ";
        std::cout << std::setprecision(17) << v[i];
    }
    std::cout << "]";
}

Handle<Quote> quote(Real x) { return Handle<Quote>(ext::make_shared<SimpleQuote>(x)); }

// The integration grid is protected.
class ExposedGaussian : public OneFactorGaussianCopula {
  public:
    using OneFactorGaussianCopula::OneFactorGaussianCopula;
    using OneFactorCopula::densitydm;
    using OneFactorCopula::m;
    using OneFactorCopula::steps;
};

void probabilities(const std::string& tag, const OneFactorCopula& c) {
    Row cond, integral, atLeast, correlation, loss;
    for (Real m : FACTORS)
        for (Real p : c.conditionalProbability(POOL, m)) cond.push_back(p);
    for (Real p : PROBS) integral.push_back(c.integral(p));
    for (int n = 0; n <= int(POOL.size()) + 1; ++n) {
        Row pool = POOL;
        atLeast.push_back(c.integral(ProbabilityOfAtLeastNEvents(n), pool));
    }
    for (Size i = 0; i < POOL.size(); ++i)
        for (Size j = i + 1; j < POOL.size(); ++j) {
            Row pair = {POOL[i], POOL[j]};
            Real both = c.integral([](const Row& p) { return p[0] * p[1]; }, pair);
            Real pipj = pair[0] * pair[1];
            correlation.push_back((both - pipj) /
                                  std::sqrt(pipj * (1. - pair[0]) * (1. - pair[1])));
        }
    for (Size i = 0; i < POOL.size(); ++i)
        loss.push_back(c.integral(POOL[i]) * (1. - RECOVERIES[i]));
    emit(tag + "_conditional", cond);
    emit(tag + "_prob_of_default", integral);
    emit(tag + "_prob_at_least_n", atLeast);
    emit(tag + "_default_correlation", correlation);
    emit(tag + "_constant_expected_loss", loss);
}

void simulations(const std::string& tag, const OneFactorCopula& c, const Fct& inverseM,
                 const Fct& inverseZ, unsigned long seed) {
    const Real a = std::sqrt(c.correlation()), b = std::sqrt(1. - c.correlation());
    Row thresholds;
    for (Real p : POOL) thresholds.push_back(c.inverseCumulativeY(p));

    Row counts, constant, spot;
    {
        MersenneTwisterUniformRng rng(seed);
        for (Size path = 0; path < PATHS; ++path) {
            Real m = inverseM(rng.next().value);
            Real count = 0.;
            for (Real threshold : thresholds)
                if (a * m + b * inverseZ(rng.next().value) < threshold) count += 1.;
            counts.push_back(count);
        }
    }
    CumulativeNormalDistribution phi;
    InverseCumulativeNormal inversePhi;
    MersenneTwisterUniformRng rng(seed);
    for (Size path = 0; path < PATHS; ++path) {
        Real m = inverseM(rng.next().value);
        Real constantLoss = 0., spotLoss = 0.;
        for (Size i = 0; i < thresholds.size(); ++i) {
            Real y = a * m + b * inverseZ(rng.next().value);
            Real u = rng.next().value;
            if (y < thresholds[i]) {
                constantLoss += NOTIONALS[i] * (1. - RECOVERIES[i]);
                spotLoss += NOTIONALS[i] * (1. - phi(0.25 * m + 0.5 * inversePhi(u)));
            }
        }
        constant.push_back(constantLoss);
        spot.push_back(spotLoss);
    }
    emit(tag + "_default_counts", counts);
    emit(tag + "_constant_losses", constant);
    emit(tag + "_random_recovery_losses", spot);
}

void spotRecovery(const std::string& tag, Real rho) {
    ExposedGaussian c(quote(rho));
    std::vector<Row> weights(RR_MEAN.size(), Row(1, std::sqrt(rho)));
    for (Real x : RR_LOADING) weights.push_back(Row(1, x));
    for (Size k = 0; k < MODEL_A.size(); ++k) {
        GaussianSpotLossLM lm(weights, RR_MEAN, MODEL_A[k],
                              LatentModelIntegrationType::GaussianQuadrature);
        Row recovery, loss;
        for (Size i = 0; i < RR_MEAN.size(); ++i)
            for (Real p : PROBS) {
                for (Real m : FACTORS) recovery.push_back(lm.expCondRecoveryP(p, i, Row(1, m)));
                Real sum = 0.;
                for (Size j = 0; j < c.steps(); ++j)
                    sum += c.conditionalProbability(p, c.m(j)) *
                           (1. - lm.expCondRecoveryP(p, i, Row(1, c.m(j)))) * c.densitydm(j);
                loss.push_back(sum);
            }
        std::string t = tag + "_a" + std::to_string(k);
        emit(t + "_exp_cond_recovery", recovery);
        emit(t + "_spot_expected_loss", loss);
    }
}

} // namespace

int main() {
    std::cout << "{\n";
    const Fct gauss = [](Real u) { return InverseCumulativeNormal::standard_value(u); };
    auto student = [](int n) -> Fct {
        InverseCumulativeStudent inverse(n);
        Real scale = std::sqrt((n - 2.) / n);
        return [=](Real u) { return scale * inverse(u); };
    };
    unsigned long seed = 42;
    for (Real rho : {0.0, 0.2, 0.5, 0.95, 1.0}) {
        std::string tag = "gauss" + std::to_string(int(100 * rho + 0.5));
        OneFactorGaussianCopula c(quote(rho));
        probabilities(tag, c);
        if (rho < 1.0) spotRecovery(tag, rho); // no idiosyncratic factor is left at 1
        simulations(tag, c, gauss, gauss, seed++);
    }
    OneFactorStudentCopula tt(quote(0.5), 5, 4);
    probabilities("student", tt);
    simulations("student", tt, student(4), student(5), seed++);
    OneFactorGaussianStudentCopula gt(quote(0.5), 5);
    probabilities("gaussstudent", gt);
    simulations("gaussstudent", gt, gauss, student(5), seed++);
    OneFactorStudentGaussianCopula tg(quote(0.5), 4);
    probabilities("studentgauss", tg);
    simulations("studentgauss", tg, student(4), gauss, seed++);
    // The square root of a negative correlation is NaN.
    try {
        OneFactorGaussianCopula(quote(-0.2)).conditionalProbability(0.1, 0.0);
    } catch (std::exception& e) {
        std::cout << ",\n  \"negative_correlation_error\": \"" << e.what() << "\"";
    }
    std::cout << "\n}\n";
    return 0;
}
