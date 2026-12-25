// migration-harness/cpp/probes/v143_math_qr/probe.cpp
//
// qrDecomposition and qrSolve (ql/math/matrixutilities/qrdecomposition.cpp),
// each with and without pivoting, for matrices that are square, tall, wide,
// singular, zero, badly conditioned or one by one. qrSolve runs with and
// without the diagonal d, and with vectors of the wrong length.
//
// Every case prints its arguments; NaN and infinity are printed as strings and
// "error" replaces the result if C++ throws.
//
// Emits JSON on stdout; redirect to references/v143/math/qr.json.

#include <ql/math/matrixutilities/qrdecomposition.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace QuantLib;

namespace {

    void print(Real v) {
        if (std::isfinite(v))
            std::cout << v;
        else
            std::cout << "\"" << (std::isnan(v) ? "nan" : v > 0 ? "inf" : "-inf") << "\"";
    }

    template <class C>
    void print(const C& v) {
        std::cout << "[";
        for (Size i = 0; i < v.size(); ++i) {
            std::cout << (i == 0 ? "" : ", ");
            print(Real(v[i]));
        }
        std::cout << "]";
    }

    void print(const Matrix& m) {
        std::cout << "[";
        for (Size i = 0; i < m.rows(); ++i) {
            std::cout << (i == 0 ? "" : ", ");
            print(Array(m.row_begin(i), m.row_end(i)));
        }
        std::cout << "]";
    }

    void solve(const Matrix& m, const Array& b, bool pivot, const Array& d) {
        std::cout << ",\n       {\"b\": ";
        print(b);
        std::cout << ", \"d\": ";
        print(d);
        try {
            const Array x = qrSolve(m, b, pivot, d);
            std::cout << ", \"x\": ";
            print(x);
        } catch (const std::exception& e) {
            std::cout << ", \"error\": \"" << e.what() << "\"";
        }
        std::cout << "}";
    }

    Array ramp(Size n, Real start, Real step) {
        Array v(n);
        for (Size i = 0; i < n; ++i)
            v[i] = start + step * Real(i) * std::cos(Real(i));
        return v;
    }

}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"cases\": [";

    Matrix hilbert(6, 6), tall(7, 4);
    for (Size i = 0; i < 6; ++i)
        for (Size j = 0; j < 6; ++j)
            hilbert[i][j] = 1.0 / Real(i + j + 1);
    for (Size i = 0; i < 7; ++i)
        for (Size j = 0; j < 4; ++j)
            tall[i][j] = std::sin(1.3 * Real(i * j) + 0.4 * Real(i)) + 0.2 * Real(j);

    const std::vector<std::pair<std::string, Matrix>> matrices = {
        {"square", {{0.2, 0.7, -0.3}, {-1.1, 0.4, 0.9}, {0.6, -2.0, 0.05}}},
        {"tall", tall},
        {"wide", transpose(tall)},
        {"singular", {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}}},
        {"zero column", {{0.3, 0.0, 1.0}, {0.1, 0.0, -0.4}, {0.9, 0.0, 0.2}, {0.4, 0.0, 0.7}}},
        {"zero", Matrix(3, 3, 0.0)},
        {"hilbert", hilbert},
        {"one number", {{-0.7}}}};
    bool first = true;
    for (const auto& [name, m] : matrices)
        for (bool pivot : {true, false}) {
            std::cout << (first ? "" : ",") << "\n    {\"name\": \"" << name
                      << "\", \"pivot\": " << (pivot ? "true" : "false") << ", \"matrix\": ";
            first = false;
            print(m);
            Matrix q, r;
            const std::vector<Size> ipvt = qrDecomposition(m, q, r, pivot);
            std::cout << ",\n     \"ipvt\": ";
            print(ipvt);
            std::cout << ",\n     \"q\": ";
            print(q);
            std::cout << ",\n     \"r\": ";
            print(r);
            std::cout << ",\n     \"solutions\": [\n       null";
            const Array b = ramp(m.rows(), 0.4, 1.7);
            solve(m, b, pivot, Array());
            solve(m, b, pivot, ramp(m.columns(), 0.3, 0.2));
            solve(m, b, pivot, Array(m.columns(), 0.0));
            solve(m, Array(m.rows() + 1, 1.0), pivot, Array());
            solve(m, b, pivot, Array(m.columns() + 1, 1.0));
            std::cout << "]}";
        }
    std::cout << "\n  ]\n}\n";
}
