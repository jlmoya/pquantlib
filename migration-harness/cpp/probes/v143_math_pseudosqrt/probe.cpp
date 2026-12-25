// migration-harness/cpp/probes/v143_math_pseudosqrt/probe.cpp
//
// pseudoSqrt and rankReducedSqrt (ql/math/matrixutilities/pseudosqrt.cpp) at
// the edges: a zero matrix, a zero row, one row only, a matrix of rank one, a
// larger matrix with negative eigenvalues, and the default arguments.
//
// Every case prints its arguments. NaN and infinity are printed as strings;
// "error" replaces the result if C++ throws.
//
// Emits JSON on stdout; redirect to references/v143/math/pseudosqrt.json.

#include <ql/math/matrixutilities/pseudosqrt.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace QuantLib;

namespace {

    bool firstCase = true;

    void print(const Matrix& m) {
        std::cout << "[";
        for (Size i = 0; i < m.rows(); ++i) {
            std::cout << (i == 0 ? "[" : ", [");
            for (Size j = 0; j < m.columns(); ++j) {
                std::cout << (j == 0 ? "" : ", ");
                if (std::isfinite(m[i][j]))
                    std::cout << m[i][j];
                else
                    std::cout << "\"" << (std::isnan(m[i][j]) ? "nan" : m[i][j] > 0 ? "inf" : "-inf") << "\"";
            }
            std::cout << "]";
        }
        std::cout << "]";
    }

    template <class F>
    void run(const std::string& function, const std::string& algorithm, const std::string& name,
             const Matrix& m, Size rank, Real percentage, F f) {
        std::cout << (firstCase ? "" : ",") << "\n    {\"function\": \"" << function
                  << "\", \"algorithm\": \"" << algorithm << "\", \"name\": \"" << name
                  << "\", \"rank\": " << rank << ", \"percentage\": " << percentage << ",\n     \"matrix\": ";
        firstCase = false;
        print(m);
        std::cout << ",\n     ";
        try {
            const Matrix r = f();
            std::cout << "\"root\": ";
            print(r);
        } catch (const std::exception& e) {
            std::cout << "\"error\": \"" << e.what() << "\"";
        }
        std::cout << "}";
    }

}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"cases\": [";

    Matrix large(7, 7);
    for (Size i = 0; i < 7; ++i)
        for (Size j = 0; j < 7; ++j)
            large[i][j] = i == j ? 1.0 : 0.9 * std::cos(1.1 * Real(i + j) + 0.4 * Real(i * j));

    const std::vector<std::pair<std::string, Matrix>> matrices = {
        {"zero", Matrix(3, 3, 0.0)},
        {"zero row", {{0.04, 0.0, 0.01}, {0.0, 0.0, 0.0}, {0.01, 0.0, 0.09}}},
        {"one row", {{0.04}}},
        {"rank one", {{0.04, 0.06, 0.1}, {0.06, 0.09, 0.15}, {0.1, 0.15, 0.25}}},
        {"seven rows", large}};
    const std::vector<std::pair<std::string, SalvagingAlgorithm::Type>> algorithms = {
        {"None", SalvagingAlgorithm::None},
        {"Spectral", SalvagingAlgorithm::Spectral},
        {"Hypersphere", SalvagingAlgorithm::Hypersphere},
        {"LowerDiagonal", SalvagingAlgorithm::LowerDiagonal},
        {"Higham", SalvagingAlgorithm::Higham},
        {"Principal", SalvagingAlgorithm::Principal}};
    for (const auto& [name, m] : matrices)
        for (const auto& [algorithm, sa] : algorithms) {
            run("pseudoSqrt", algorithm, name, m, 0, 0.0, [&m = m, &sa = sa] { return pseudoSqrt(m, sa); });
            for (Size rank : {2, 7})
                for (Real percentage : {1.0, 0.6})
                    run("rankReducedSqrt", algorithm, name, m, rank, percentage,
                        [&m = m, &sa = sa, rank, percentage] {
                            return rankReducedSqrt(m, rank, percentage, sa);
                        });
        }
    const Matrix wide(2, 3, 1.0), good = {{1.0, 0.5}, {0.5, 1.0}};
    run("pseudoSqrt", "None", "not square", wide, 0, 0.0,
        [&] { return pseudoSqrt(wide, SalvagingAlgorithm::None); });
    run("rankReducedSqrt", "None", "not square", wide, 2, 1.0,
        [&] { return rankReducedSqrt(wide, 2, 1.0, SalvagingAlgorithm::None); });
    for (const auto& [rank, percentage] : std::vector<std::pair<Size, Real>>{{2, 0.0}, {2, 1.1}, {0, 1.0}})
        run("rankReducedSqrt", "None", "bad reduction", good, rank, percentage,
            [&, rank = rank, percentage = percentage] {
                return rankReducedSqrt(good, rank, percentage, SalvagingAlgorithm::None);
            });
    std::cout << "\n  ]\n}\n";
}
