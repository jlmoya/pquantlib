// migration-harness/cpp/probes/math/matrixutilities/pseudosqrt_salvaging_probe.cpp
// Reference values for pseudoSqrt with every salvaging algorithm, and for
// rankReducedSqrt with several ranks and retained percentages, on matrices
// that need salvaging and on one that does not.

#include <ql/version.hpp>
#include <ql/math/matrix.hpp>
#include <ql/math/matrixutilities/pseudosqrt.hpp>
#include <string>
#include <utility>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

json toJson(const Matrix& m) {
    json out = json::array();
    for (Size i = 0; i < m.rows(); ++i) {
        json row = json::array();
        for (Size j = 0; j < m.columns(); ++j)
            row.push_back(m[i][j]);
        out.push_back(row);
    }
    return out;
}

template <class F> json attempt(F f) {
    try {
        return json{{"matrix", toJson(f())}};
    } catch (const std::exception&) {
        return json{{"throws", true}};
    }
}

} // namespace

int main() {
    ReferenceWriter out("math/matrixutilities/pseudosqrt_salvaging", QL_VERSION, "pseudosqrt_salvaging_probe");

    const std::vector<std::pair<std::string, Matrix>> matrices = {
        // the two from test-suite/covariance.cpp, both with a negative eigenvalue
        {"bad_correlation_3", {{1.0, 0.9, 0.7}, {0.9, 1.0, 0.3}, {0.7, 0.3, 1.0}}},
        {"bad_covariance_3", {{0.04, 0.0324, 0.0224}, {0.0324, 0.0324, 0.00864}, {0.0224, 0.00864, 0.0256}}},
        {"bad_correlation_4", {{1.0, 0.9, -0.6, 0.2}, {0.9, 1.0, 0.1, 0.5}, {-0.6, 0.1, 1.0, 0.7}, {0.2, 0.5, 0.7, 1.0}}},
        {"good_correlation_4", {{1.0, 0.5, 0.3, 0.1}, {0.5, 1.0, 0.2, 0.4}, {0.3, 0.2, 1.0, 0.6}, {0.1, 0.4, 0.6, 1.0}}},
    };
    const std::vector<std::pair<std::string, SalvagingAlgorithm::Type>> algorithms = {
        {"None", SalvagingAlgorithm::None},
        {"Spectral", SalvagingAlgorithm::Spectral},
        {"Hypersphere", SalvagingAlgorithm::Hypersphere},
        {"LowerDiagonal", SalvagingAlgorithm::LowerDiagonal},
        {"Higham", SalvagingAlgorithm::Higham},
        {"Principal", SalvagingAlgorithm::Principal},
    };

    for (const auto& entry : matrices) {
        const std::string& matrixName = entry.first;
        const Matrix& m = entry.second;
        for (const auto& algorithm : algorithms) {
            const std::string& algorithmName = algorithm.first;
            const SalvagingAlgorithm::Type sa = algorithm.second;
            out.addCase("pseudoSqrt/" + algorithmName + "/" + matrixName,
                        json{{"function", "pseudoSqrt"}, {"algorithm", algorithmName}, {"matrix", toJson(m)}},
                        attempt([&] { return pseudoSqrt(m, sa); }));

            const std::vector<std::pair<Size, Real>> reductions = {
                {m.rows(), 1.0}, {2, 1.0}, {m.rows(), 0.75}, {m.rows(), 0.3}};
            for (const auto& reduction : reductions) {
                const Size rank = reduction.first;
                const Real percentage = reduction.second;
                // Higham leaves the smallest eigenvalue at zero, give or take rounding, and C++ then
                // takes its square root: the last column is noise, or NaN. Nothing to compare with.
                if (sa == SalvagingAlgorithm::Higham && rank == m.rows() && percentage == 1.0 &&
                    matrixName.rfind("bad_correlation", 0) == 0)
                    continue;
                out.addCase("rankReducedSqrt/" + algorithmName + "/" + matrixName + "/" + std::to_string(rank) + "/" +
                                std::to_string(static_cast<int>(100 * percentage)),
                            json{{"function", "rankReducedSqrt"}, {"algorithm", algorithmName}, {"matrix", toJson(m)},
                                 {"maxRank", rank}, {"percentage", percentage}},
                            attempt([&] { return rankReducedSqrt(m, rank, percentage, sa); }));
            }
        }
    }

    out.write();
    return 0;
}
