// migration-harness/cpp/probes/java/models/marketmodels/marketmodel_differences_probe.cpp
// Differences between the volatilities of two market models, and pseudo roots of coterminal swap rates.

#include <ql/version.hpp>
#include <ql/models/marketmodels/correlations/expcorrelations.hpp>
#include <ql/models/marketmodels/correlations/timehomogeneousforwardcorrelation.hpp>
#include <ql/models/marketmodels/evolutiondescription.hpp>
#include <ql/models/marketmodels/marketmodeldifferences.hpp>
#include <ql/models/marketmodels/models/flatvol.hpp>
#include <ql/models/marketmodels/models/piecewiseconstantabcdvariance.hpp>
#include <ql/models/marketmodels/swapforwardmappings.hpp>
#include <functional>
#include "../../common.hpp"

namespace QuantLib {
    // The function that marketmodeldifferences.cpp defines; the header declares another one, which has no body.
    std::vector<Matrix> coterminalSwapPseudoRoots(const PiecewiseConstantCorrelation&,
                                                  const std::vector<ext::shared_ptr<PiecewiseConstantVariance>>&);
}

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

    ext::shared_ptr<MarketModel> flat(const std::vector<Time>& rateTimes, const std::vector<Time>& evolutionTimes, Real vol, Real slope, Rate first) {
        const Size n = rateTimes.size() - 1;
        std::vector<Real> vols(n), rates(n);
        for (Size i = 0; i < n; ++i) {
            vols[i] = vol + slope * i;
            rates[i] = first + 0.005 * i;
        }
        const auto correlation = ext::make_shared<ExponentialForwardCorrelation>(rateTimes, 0.5, 0.2, 1.0, std::vector<Time>(rateTimes.begin(), rateTimes.end() - 1));
        return ext::make_shared<FlatVol>(vols, correlation, EvolutionDescription(rateTimes, evolutionTimes), n, rates, std::vector<Real>(n, 0.0));
    }

    class Correlations : public PiecewiseConstantCorrelation {
      public:
        explicit Correlations(std::vector<Time> times) : times_(std::move(times)) {
            for (Size i = 0; i < times_.size(); ++i) {
                Matrix m(3, 3, 1.0);
                for (Size j = 0; j < 3; ++j)
                    for (Size k = 0; k < 3; ++k)
                        if (j != k)
                            m[j][k] = 0.9 - 0.1 * i - 0.05 * (j + k);
                matrices_.push_back(m);
            }
        }
        const std::vector<Time>& times() const override { return times_; }
        const std::vector<Time>& rateTimes() const override { return times_; }
        const std::vector<Matrix>& correlations() const override { return matrices_; }
        Size numberOfRates() const override { return 3; }

      private:
        std::vector<Time> times_;
        std::vector<Matrix> matrices_;
    };

    class Variances : public PiecewiseConstantVariance {
      public:
        Variances(std::vector<Time> times, Real vol) : times_(std::move(times)) {
            for (Size i = 0; i < times_.size(); ++i) {
                volatilities_.push_back(vol + 0.01 * i);
                variances_.push_back(volatilities_.back() * volatilities_.back());
            }
        }
        const std::vector<Real>& variances() const override { return variances_; }
        const std::vector<Volatility>& volatilities() const override { return volatilities_; }
        const std::vector<Time>& rateTimes() const override { return times_; }

      private:
        std::vector<Time> times_;
        std::vector<Real> variances_, volatilities_;
    };

    json rows(const Matrix& m) {
        json result = json::array();
        for (Size i = 0; i < m.rows(); ++i)
            result.push_back(std::vector<Real>(m.row_begin(i), m.row_end(i)));
        return result;
    }
}

int main() {
    ReferenceWriter out("models/marketmodels/marketmodel_differences", QL_VERSION, "marketmodel_differences_probe");
    const std::vector<Time> times = {0.5, 1.25, 2.0, 3.5}, steps = {0.5, 1.25, 2.0}, two = {1.25, 2.0};
    const auto high = flat(times, steps, 0.2, 0.01, 0.03), low = flat(times, steps, 0.15, 0.02, 0.03), other = flat(times, steps, 0.15, 0.0, 0.04),
               coarse = flat(times, two, 0.15, 0.0, 0.03);
    json instantaneous = json::array();
    for (Size i = 0; i < 3; ++i)
        instantaneous.push_back(rateInstVolDifferences(*high, *low, i));
    out.addCase("volatilities", json::object(),
                {{"rates", rateVolDifferences(*high, *low)},
                 {"negative", rateVolDifferences(*low, *high)},
                 {"instantaneous", instantaneous},
                 {"instantaneous, negative", rateInstVolDifferences(*low, *high, 1)}});

    json roots = json::array();
    const std::vector<ext::shared_ptr<PiecewiseConstantVariance>> variances = {
        ext::make_shared<Variances>(times, 0.2), ext::make_shared<Variances>(times, 0.25), ext::make_shared<Variances>(times, 0.3)};
    for (const auto& m : coterminalSwapPseudoRoots(Correlations(times), variances))
        roots.push_back(rows(m));
    out.addCase("pseudo roots", json::object(), roots);

    const std::vector<ext::shared_ptr<PiecewiseConstantVariance>> abcd(3, ext::make_shared<PiecewiseConstantAbcdVariance>(0.0, 0.1, 0.5, 0.1, 2, times));
    out.addCase("messages", json::object(),
                {message([&] { rateVolDifferences(*high, *other); }),
                 message([&] { rateVolDifferences(*high, *coarse); }),
                 message([&] { rateInstVolDifferences(*high, *other, 0); }),
                 message([&] { rateInstVolDifferences(*high, *coarse, 0); }),
                 message([&] { rateInstVolDifferences(*high, *low, 3); }),
                 message([&] { coterminalSwapPseudoRoots(ExponentialForwardCorrelation(times), abcd); }),
                 message([&] { coterminalSwapPseudoRoots(Correlations(times), abcd); }),
                 message([&] { SwapForwardMappings::swaptionImpliedVolatility(*high, 2, 2); }),
                 message([&] { SwapForwardMappings::swaptionImpliedVolatility(*high, 2, 1); })});
    out.write();
    return 0;
}
