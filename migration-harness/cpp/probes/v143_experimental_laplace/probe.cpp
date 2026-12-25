// migration-harness/cpp/probes/v143_experimental_laplace/probe.cpp
//
// LaplaceInterpolation and laplaceInterpolation (ql/experimental/math/
// laplaceinterpolation.cpp) on grids of one to three dimensions. The solver stops
// at a relative error of 1e-6 by default, so the result depends on the order of
// the unknowns, on the first guess and on the exact stopping rule.
//
// The values are listed with the last coordinate running fastest; missing ones are
// null. The last part runs BiCGstab, the solver behind both, where it divides by zero.
//
// Emits JSON on stdout; redirect to references/v143/experimental/laplace.json.

#include <ql/experimental/math/laplaceinterpolation.hpp>
#include <ql/math/matrix.hpp>
#include <ql/math/matrixutilities/bicgstab.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace QuantLib;

namespace {

    bool first = true;

    template <class Values>
    void list(const Values& values) {
        std::cout << "[";
        for (Size i = 0; i < values.size(); ++i) {
            if (i > 0)
                std::cout << ", ";
            if (values[i] == Null<Real>())
                std::cout << "null";
            else
                std::cout << values[i];
        }
        std::cout << "]";
    }

    // every point for which (index * step) % 7 is below the share is missing
    std::vector<Real> values(Size n, Size step, Size share) {
        std::vector<Real> v(n);
        for (Size i = 0; i < n; ++i)
            v[i] = (i * step) % 7 < share ? Null<Real>() : Real(std::round(1000.0 * std::sin(1.0 + 0.7 * i)) / 100.0);
        return v;
    }

    void emit(const std::string& name, const std::vector<std::vector<Real>>& x, const std::vector<Real>& v,
              Real relTol = 1.0e-6, Size multiplier = 10) {
        std::cout << (first ? "" : ",") << "\n    {\"name\": \"" << name << "\", \"x\": [";
        first = false;
        for (Size i = 0; i < x.size(); ++i) {
            std::cout << (i == 0 ? "" : ", ");
            list(x[i]);
        }
        std::cout << "],\n     \"values\": ";
        list(v);
        std::cout << ",\n     \"rel_tol\": " << relTol << ", \"max_iter_multiplier\": " << multiplier << ",\n     ";
        const auto index = [&](const std::vector<Size>& c) {
            Size k = 0;
            for (Size i = 0; i < x.size(); ++i)
                k = k * x[i].size() + c[i];
            return k;
        };
        try {
            const LaplaceInterpolation f([&](const std::vector<Size>& c) { return v[index(c)]; }, x, relTol, multiplier);
            std::vector<Real> result;
            std::vector<Size> c(x.size(), 0);
            for (Size k = 0; k < v.size(); ++k) {
                Size rest = k;
                for (Size i = x.size(); i-- > 0;) {
                    c[i] = rest % x[i].size();
                    rest /= x[i].size();
                }
                result.push_back(f(c));
            }
            std::cout << "\"result\": ";
            list(result);
        } catch (std::exception& e) {
            std::cout << "\"error\": \"" << e.what() << "\"";
        }
        std::cout << "}";
    }

    void emitMatrix(const std::string& name, Matrix m, const std::vector<Real>& x, const std::vector<Real>& y) {
        std::cout << (first ? "" : ",") << "\n    {\"name\": \"" << name << "\", \"x\": ";
        first = false;
        list(x);
        std::cout << ", \"y\": ";
        list(y);
        const auto rows = [&] {
            std::cout << "[";
            for (Size i = 0; i < m.rows(); ++i) {
                std::cout << (i == 0 ? "" : ", ");
                list(std::vector<Real>(m.row_begin(i), m.row_end(i)));
            }
            std::cout << "]";
        };
        std::cout << ",\n     \"matrix\": ";
        rows();
        laplaceInterpolation(m, x, y);
        std::cout << ",\n     \"result\": ";
        rows();
        std::cout << "}";
    }
}

int main() {
    const Real na = Null<Real>();
    std::cout << std::setprecision(17) << "{\n  \"grids\": [";

    const std::vector<Real> five = {0.0, 1.0, 2.0, 3.0, 4.0};
    const std::vector<Real> uneven = {0.0, 0.5, 2.0, 2.25, 5.0, 9.0};
    const std::vector<Real> four = {-1.0, 0.0, 3.0, 4.0};

    emit("line", {uneven}, {na, 2.0, na, na, 7.0, na});
    emit("line of two points", {{0.0, 1.0}}, {na, 3.0});
    emit("nothing missing", {five, four}, values(20, 1, 0));
    emit("few missing", {five, four}, values(20, 3, 2));
    emit("many missing", {five, uneven}, values(30, 3, 5));
    emit("many missing, turned", {uneven, five}, values(30, 3, 5));
    emit("many missing, exact", {five, uneven}, values(30, 3, 5), 1.0e-12);
    emit("many missing, rough", {five, uneven}, values(30, 3, 5), 1.0e-2);
    emit("one point known", {five, four}, [&] {
        std::vector<Real> v(20, na);
        v[6] = 2.5;
        return v;
    }());
    emit("nothing known", {five, four}, std::vector<Real>(20, na));
    emit("three dimensions", {four, {1.0, 2.0, 4.0}, five}, values(60, 3, 4));
    emit("a dimension of one point", {{7.0}, five, {3.0}, uneven}, values(30, 3, 4));
    emit("a single point", {{7.0}, {3.0}}, {4.0});
    emit("a single missing point", {{7.0}, {3.0}}, {na});
    emit("not enough iterations", {five, uneven}, values(30, 3, 6), 1.0e-12, 0);
    emit("out of reach", {five, uneven}, values(30, 3, 5), 1.0e-40, 1);

    std::cout << "\n  ],\n  \"matrices\": [";
    first = true;
    emitMatrix("centre", {{1.0, 2.0, 4.0}, {6.0, na, 7.0}, {5.0, 3.0, 2.0}}, {}, {});
    emitMatrix("top", {{1.0, na, 4.0}, {6.0, 6.5, 7.0}, {5.0, 3.0, 2.0}}, {}, {});
    emitMatrix("left", {{1.0, 2.0, 4.0}, {na, 6.5, 7.0}, {5.0, 3.0, 2.0}}, {}, {});
    emitMatrix("bottom", {{1.0, 2.0, 4.0}, {6.0, 6.5, 7.0}, {5.0, na, 2.0}}, {}, {});
    emitMatrix("right", {{1.0, 2.0, 4.0}, {6.0, 6.5, na}, {5.0, 3.0, 2.0}}, {}, {});
    emitMatrix("corners", {{na, 2.0, na}, {6.0, 6.5, 7.0}, {na, 3.0, na}}, {}, {});
    emitMatrix("one row", {{1.0, na, na, 4.5}}, {}, {});
    emitMatrix("one column", {{1.0}, {na}, {na}, {4.5}, {na}}, {}, {});
    emitMatrix("one value", {{na}}, {}, {});
    emitMatrix("block, uneven grid", {{1.0, 2.0, 4.0, 5.0}, {6.0, na, na, 7.0}, {na, na, na, 3.0}, {5.0, 3.0, 2.0, na}},
               {0.0, 1.0, 1.5, 4.0}, {-2.0, 0.0, 0.5, 3.0});

    // BiCGstab where one of its divisions is by zero
    std::cout << "\n  ],\n  \"solver\": [";
    first = true;
    const std::vector<std::pair<Matrix, Array>> systems = {{{{0.0, 1.0}, {1.0, 0.0}}, {1.0, 0.0}},
                                                           {{{1.0, 0.0}, {0.0, 0.0}}, {1.0, 1.0}},
                                                           {{{2.0, 0.0}, {0.0, 1.0}}, {1.0, 1.0}}};
    for (const auto& system : systems) {
        const Matrix& a = system.first;
        std::cout << (first ? "" : ",") << "\n    {\"a\": [[" << a[0][0] << ", " << a[0][1] << "], [" << a[1][0] << ", "
                  << a[1][1] << "]], \"b\": [" << system.second[0] << ", " << system.second[1] << "], ";
        first = false;
        try {
            const auto solution = BiCGstab([&](const Array& x) { return a * x; }, 50, 1.0e-10).solve(system.second);
            std::cout << "\"x\": [" << solution.x[0] << ", " << solution.x[1] << "]}";
        } catch (std::exception& e) {
            std::cout << "\"error\": \"" << e.what() << "\"}";
        }
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
