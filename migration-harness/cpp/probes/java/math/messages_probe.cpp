// migration-harness/cpp/probes/java/math/messages_probe.cpp
// Sums that depend on the order, sizes that do not match, interpolations through given nodes at and near a node,
// autocovariances, matrix exponentials and the reduction of a correlation matrix to one factor.

#include <ql/version.hpp>
#include <functional>
#include <numeric>
#include <sstream>
#include <ql/math/autocovariance.hpp>
#include <ql/math/generallinearleastsquares.hpp>
#include <ql/math/interpolations/chebyshevinterpolation.hpp>
#include <ql/math/interpolations/kernelinterpolation2d.hpp>
#include <ql/math/interpolations/lagrangeinterpolation.hpp>
#include <ql/math/interpolations/multicubicspline.hpp>
#include <ql/math/kernelfunctions.hpp>
#include <ql/math/matrix.hpp>
#include <ql/math/matrixutilities/expm.hpp>
#include <ql/math/matrixutilities/factorreduction.hpp>
#include <ql/math/optimization/costfunction.hpp>
#include <ql/math/optimization/endcriteria.hpp>
#include <ql/math/optimization/problem.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json attempt(const std::function<json()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
    }

    json list(const Array& a) { return json(std::vector<Real>(a.begin(), a.end())); }

    json rows(const Matrix& m) {
        json result = json::array();
        for (Size i = 0; i < m.rows(); ++i)
            result.push_back(std::vector<Real>(m.row_begin(i), m.row_end(i)));
        return result;
    }

    Real function(Real x) { return std::exp(0.3 * x) + x * x * x; }

    const std::vector<Real> points = {-1.0, -0.999999999999999, -0.7, -0.5, -0.5 + 1e-15, -0.5 + 1e-14, -0.123,
                                      -1e-17, 0.0, 1e-300, 1e-16, 0.25, 0.5, 0.75, 1.0 - 1e-15, 1.0};

    json curve(const Interpolation& f) {
        json values = json::array(), derivatives = json::array();
        for (const Real x : points) {
            values.push_back(f(x, true));
            derivatives.push_back(f.derivative(x, true));
        }
        return {{"values", values}, {"derivatives", derivatives}};
    }

    json lagrange(const std::vector<Real>& x, const std::vector<Real>& y) {
        return attempt([&] { return curve(LagrangeInterpolation(x.begin(), x.end(), y.begin())); });
    }

    class Sum : public CostFunction {
      public:
        Array values(const Array& x) const override { return x; }
    };
}

int main() {
    ReferenceWriter out("java/math/messages", QL_VERSION, "java/math/messages_probe");

    const Array big = {1.0e16, 1.0, -1.0e16}, ones(3, 1.0), two(2, 1.0);
    out.addCase("sums", json::object(),
                {{"product", DotProduct(big, ones)},
                 {"accumulated", std::accumulate(big.begin(), big.end(), Real(0.0))},
                 {"norm", Norm2(Array{1.0e8, 1.0, 1.0})}});

    const Matrix m23(2, 3, 1.0), m22(2, 2, 1.0);
    json types = json::array();
    for (int i = EndCriteria::None; i <= EndCriteria::Unknown; ++i) {
        std::ostringstream text;
        text << EndCriteria::Type(i);
        types.push_back(text.str());
    }
    out.addCase("types of end criteria", json::object(), types);

    out.addCase("sizes", json::object(),
                {{"arrays", attempt([&] { return json(DotProduct(ones, two)); })},
                 {"matrices", attempt([&] { return rows(m23 * m22); })},
                 {"matrix and array", attempt([&] { return list(m23 * two); })}});

    const std::vector<Real> xs = {0.0, 1.0}, ys = {1.0, 3.0}, xs3 = {0.0, 1.0, 2.5}, ys3 = {1.0, 3.0, 3.5};
    std::vector<std::function<Real(Real)>> basis = {[](Real) { return 1.0; }, [](Real x) { return x; }};
    const auto regression = [&](const std::vector<Real>& x, const std::vector<Real>& y) {
        return attempt([&] {
            const GeneralLinearLeastSquares r(x, y, basis);
            return json{{"coefficients", list(r.coefficients())},
                        {"residuals", list(r.residuals())},
                        {"standard errors", list(r.standardErrors())},
                        {"errors", list(r.error())}};
        });
    };
    out.addCase("regressions", {{"x", {xs, xs3, {0.0}}}, {"y", {ys, ys3, {1.0}}}},
                {regression(xs, ys), regression(xs3, ys3), regression({0.0}, {1.0})});

    const std::vector<std::vector<Real>> nodes = {
        {0.0}, {-1.0, 1.0}, {-1.0, 0.0, 1.0}, {-0.5, 0.0, 0.5}, {-1.0, -0.5, 0.25, 0.8, 1.3}, {-0.5, -0.5, 1.0}};
    json interpolated = json::array();
    for (const auto& x : nodes) {
        std::vector<Real> y(x.size());
        std::transform(x.begin(), x.end(), y.begin(), function);
        interpolated.push_back(lagrange(x, y));
    }
    out.addCase("Lagrange", {{"nodes", nodes}, {"points", points}}, interpolated);

    for (const auto kind : {ChebyshevInterpolation::FirstKind, ChebyshevInterpolation::SecondKind})
        for (const Size n : {0, 1, 2, 3, 4, 7, 10})
            out.addCase("Chebyshev", {{"kind", (int)kind}, {"n", n}, {"points", points}}, attempt([&] {
                            ChebyshevInterpolation f(n, function, kind);
                            json result = curve(f);
                            result["nodes"] = list(f.nodes());
                            result["wrong length"] = attempt([&] {
                                f.updateY(Array(n + 1));
                                return json(nullptr);
                            });
                            Array y = f.nodes();
                            f.updateY(y);
                            y[0] = 100.0;
                            result["updated"] = curve(f);
                            return result;
                        }));

    const std::vector<Real> x2 = {1.0, 2.0}, y3 = {1.0, 2.0, 3.0}, one = {1.0};
    const GaussianKernel kernel(0.0, 1.0);
    const auto kernel2d = [&](const std::vector<Real>& x, const std::vector<Real>& y, Size rows, Size columns) {
        return attempt([&] {
            const Matrix z(rows, columns, 1.0);
            return json(KernelInterpolation2D(x.begin(), x.end(), y.begin(), y.end(), z, kernel)(1.5, 1.5));
        });
    };
    out.addCase("kernel in two dimensions", json::object(),
                {{"rows", kernel2d(x2, y3, 3, 3)},
                 {"columns", kernel2d(x2, y3, 2, 2)},
                 {"both", kernel2d(x2, y3, 3, 2)},
                 {"x", kernel2d(one, y3, 1, 3)},
                 {"y", kernel2d(x2, one, 2, 1)}});

    const auto spline = [](const std::vector<Real>& x, const std::vector<Real>& y, bool ex, bool ey, Real px, Real py) {
        return attempt([&] {
            detail::SplineGrid grid(2);
            grid[0] = x;
            grid[1] = y;
            MultiCubicSpline<2>::data_table table(grid);
            for (Size i = 0; i < x.size(); ++i)
                for (Size j = 0; j < y.size(); ++j)
                    table[i][j] = function(x[i]) * y[j] + x[i];
            const MultiCubicSpline<2> f(grid, table, {ex, ey});
            const std::vector<Real> point = {px, py};
            return json(Real(f(point)));
        });
    };
    const std::vector<Real> four = {1.0, 2.0, 3.0, 4.0}, three = {1.0, 2.0, 3.0}, flat = {1.0, 2.0, 2.0, 4.0};
    json splines = json::array();
    const std::vector<std::vector<Real>> at = {{0.5, 2.5}, {2.5, 0.5}, {4.0, 2.5}, {2.5, 4.0}, {4.5, 2.5}, {2.5, 4.5}, {2.5, 2.5}};
    for (const bool ex : {false, true})
        for (const bool ey : {false, true}) {
            json values = json::array();
            for (const auto& p : at)
                values.push_back(spline(four, four, ex, ey, p[0], p[1]));
            splines.push_back({{"x", ex}, {"y", ey}, {"values", values}});
        }
    out.addCase("cubic spline in two dimensions", {{"points", at}},
                {{"first dimension", spline(three, four, false, false, 2.5, 2.5)},
                 {"second dimension", spline(four, three, false, false, 2.5, 2.5)},
                 {"first repeated", spline(flat, four, false, false, 2.5, 2.5)},
                 {"second repeated", spline(four, flat, false, false, 2.5, 2.5)},
                 {"extrapolation", splines}});

    out.addCase("problem", json::object(), attempt([] {
                    Sum f;
                    Constraint none;
                    return json(Problem(f, none, Array(1, 1.0)).currentValue()[0]);
                }));

    const std::vector<std::vector<Real>> series = {
        {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0}, {0.3, -1.2, 0.7, 4.0e-3, 2.1, -0.9, 0.1}, {1.5, -0.5}, {2.5}};
    for (const auto& x : series)
        for (const Size lag : {Size(0), Size(1), Size(5), x.size() - 1, x.size()}) {
            const auto run = [&](const std::function<json(std::vector<Real>&, std::vector<Real>&)>& f) {
                return attempt([&] {
                    std::vector<Real> data = x, result(lag + 1);
                    json value = f(data, result);
                    return json{{"mean", value}, {"values", result}, {"data", data}};
                });
            };
            out.addCase("autocovariances", {{"x", x}, {"lag", lag}},
                        {{"convolutions", run([&](auto& d, auto& r) {
                              convolutions(d.begin(), d.end(), r.begin(), lag);
                              return json(nullptr);
                          })},
                         {"covariances", run([&](auto& d, auto& r) {
                              autocovariances(d.begin(), d.end(), r.begin(), lag);
                              return json(nullptr);
                          })},
                         {"correlations", run([&](auto& d, auto& r) {
                              autocorrelations(d.begin(), d.end(), r.begin(), lag);
                              return json(nullptr);
                          })},
                         {"centered covariances", run([&](auto& d, auto& r) {
                              return json(autocovariances(d.begin(), d.end(), r.begin(), lag, true));
                          })},
                         {"centered correlations", run([&](auto& d, auto& r) {
                              return json(autocorrelations(d.begin(), d.end(), r.begin(), lag, false));
                          })}});
        }

    const Matrix generator = {{5.0, -6.0, -6.0}, {-1.0, 4.0, 2.0}, {3.0, -6.0, -4.0}};
    out.addCase("matrix exponential", {{"matrix", rows(generator)}},
                {{"1, 1e-12", rows(Expm(generator, 1.0, 1e-12))},
                 {"0.01", rows(Expm(generator, 0.01))},
                 {"-0.5, 1e-10", rows(Expm(generator, -0.5, 1e-10))},
                 {"0", rows(Expm(generator, 0.0))},
                 {"default", rows(Expm(generator))},
                 {"not square", attempt([&] { return rows(Expm(m23)); })}});

    const Matrix equal = {{1.0, 0.64, 0.64}, {0.64, 1.0, 0.64}, {0.64, 0.64, 1.0}},
                 mixed = {{1.0, 0.3, 0.5, 0.2}, {0.3, 1.0, 0.4, 0.1}, {0.5, 0.4, 1.0, 0.35}, {0.2, 0.1, 0.35, 1.0}},
                 negative = {{1.0, -0.3, 0.5}, {-0.3, 1.0, 0.2}, {0.5, 0.2, 1.0}},
                 identity = {{1.0, 0.0}, {0.0, 1.0}}, single(1, 1, 1.0);
    json reductions = json::array(), matrices = json::array();
    for (const Matrix& m : {equal, mixed, negative, identity, single, m23}) {
        matrices.push_back(rows(m));
        json result = json::array();
        for (const Size iterations : {0, 1, 5, 25, 100})
            result.push_back(attempt([&] { return json(factorReduction(m, iterations)); }));
        reductions.push_back(result);
    }
    out.addCase("reduction to one factor", {{"matrices", matrices}, {"iterations", {0, 1, 5, 25, 100}}}, reductions);

    out.write();
    return 0;
}
