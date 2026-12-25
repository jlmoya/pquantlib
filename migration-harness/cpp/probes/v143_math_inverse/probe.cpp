// migration-harness/cpp/probes/v143_math_inverse/probe.cpp
//
// inverse and determinant (ql/math/matrix.cpp): a matrix that needs row
// swaps, one with equal pivots, a triangular one, a badly conditioned one,
// a single number, a singular one and one that is not square.
//
// Every case prints its matrix; "error" replaces a result if C++ throws.
//
// Emits JSON on stdout; redirect to references/v143/math/inverse.json.

#include <ql/math/matrix.hpp>

#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace QuantLib;

namespace {

    void print(const Matrix& m) {
        std::cout << "[";
        for (Size i = 0; i < m.rows(); ++i) {
            std::cout << (i == 0 ? "[" : ", [");
            for (Size j = 0; j < m.columns(); ++j)
                std::cout << (j == 0 ? "" : ", ") << m[i][j];
            std::cout << "]";
        }
        std::cout << "]";
    }

}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"cases\": [";

    Matrix hilbert(8, 8), triangular(6, 6, 0.0);
    for (Size i = 0; i < 8; ++i)
        for (Size j = 0; j < 8; ++j)
            hilbert[i][j] = 1.0 / Real(i + j + 1);
    for (Size i = 0; i < 6; ++i)
        for (Size j = i; j < 6; ++j)
            triangular[i][j] = 0.3 + 0.7 * Real(j) - 0.11 * Real(i * i);

    const std::vector<std::pair<std::string, Matrix>> matrices = {
        {"row swaps", {{0.1, 2.3, -0.7}, {-1.9, 0.4, 0.31}, {0.77, -3.1, 0.05}}},
        {"zero first pivot", {{0.0, 1.7}, {0.3, 0.9}}},
        {"equal pivots", {{1.1, 0.3, 0.7, 0.2}, {-1.1, 0.9, 0.1, 0.6}, {1.1, 0.9, -0.4, 0.8}, {0.2, -0.6, 0.9, 1.3}}},
        {"triangular", triangular},
        {"hilbert", hilbert},
        {"one number", {{0.7}}},
        {"singular", {{1.0, 2.0}, {2.0, 4.0}}},
        {"not square", Matrix(2, 3, 1.0)}};
    bool first = true;
    for (const auto& [name, m] : matrices) {
        std::cout << (first ? "" : ",") << "\n    {\"name\": \"" << name << "\", \"matrix\": ";
        first = false;
        print(m);
        try {
            const Matrix r = inverse(m);
            std::cout << ",\n     \"inverse\": ";
            print(r);
        } catch (const std::exception& e) {
            std::cout << ",\n     \"error\": \"" << e.what() << "\"";
        }
        if (m.rows() == m.columns())
            std::cout << ",\n     \"determinant\": " << determinant(m);
        std::cout << "}";
    }
    std::cout << "\n  ]\n}\n";
}
