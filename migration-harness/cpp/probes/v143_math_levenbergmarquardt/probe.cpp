// migration-harness/cpp/probes/v143_math_levenbergmarquardt/probe.cpp
//
// Pins MINPACK as QuantLib carries it (ql/math/optimization/lmdif.cpp) and the
// LevenbergMarquardt optimizer on top of it.
//
//   enorm, qrfac, qrsolv, lmpar, fdjac2   the building blocks, one call each
//   lmdif                                 every info code, both scaling modes,
//                                         printing calls and user termination
//   minimize                              LevenbergMarquardt: solution, value,
//                                         reason to stop, evaluation counts,
//                                         and the error messages
//
// The cost functions use only + - * / and sqrt. These are correctly rounded
// everywhere, so a port that keeps the operation order reproduces the numbers
// and the evaluation counts, not only the solution.
//
// Emits JSON on stdout; generate-references.sh redirects it to
// references/v143/math/levenbergmarquardt.json.

#include <ql/math/matrix.hpp>
#include <ql/math/optimization/constraint.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/math/optimization/lmdif.hpp>
#include <ql/math/optimization/problem.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// Defined in lmdif.cpp with external linkage, but not declared in lmdif.hpp.
namespace QuantLib::MINPACK {
    Real enorm(int n, Real* x);
    void fdjac2(int m, int n, Real* x, const Real* fvec, Real* fjac, int ldfjac, int* iflag, Real epsfcn, Real* wa,
                const LmdifCostFunction& fcn);
    void lmpar(int n, Real* r, int ldr, int* ipvt, const Real* diag, Real* qtb, Real delta, Real* par, Real* x,
               Real* sdiag, Real* wa1, Real* wa2);
}

using namespace QuantLib;

namespace {

// --------------------------------------------------------------------------
// JSON
// --------------------------------------------------------------------------

class Object {
  public:
    Object& add(const std::string& key, const std::string& rawJson) {
        out_ += (out_.empty() ? "\"" : ", \"") + key + "\": " + rawJson;
        return *this;
    }
    Object& str(const std::string& key, const std::string& v) { return add(key, "\"" + v + "\""); }
    Object& num(const std::string& key, Real v) { return add(key, text(v)); }
    Object& integer(const std::string& key, long v) { return add(key, std::to_string(v)); }
    Object& boolean(const std::string& key, bool v) { return add(key, v ? "true" : "false"); }
    template <class C>
    Object& array(const std::string& key, const C& v) {
        std::string s = "[";
        for (auto i = v.begin(); i != v.end(); ++i)
            s += (i == v.begin() ? "" : ", ") + text(*i);
        return add(key, s + "]");
    }
    std::string json() const { return "{" + out_ + "}"; }

  private:
    static std::string text(Real v) {
        std::ostringstream s;
        s.precision(17);
        s << v;
        return s.str();
    }
    static std::string text(int v) { return std::to_string(v); }
    std::string out_;
};

void printSection(const std::string& name, const std::vector<Object>& cases, bool last = false) {
    std::cout << "  \"" << name << "\": [\n";
    for (Size i = 0; i < cases.size(); ++i)
        std::cout << "    " << cases[i].json() << (i + 1 < cases.size() ? ",\n" : "\n");
    std::cout << "  ]" << (last ? "\n" : ",\n");
}

// --------------------------------------------------------------------------
// Cost functions
// --------------------------------------------------------------------------

//! residuals and, if asked for, their derivatives; counts the calls it gets
class Residuals : public CostFunction {
  public:
    Residuals(std::string f, bool analytic) : f_(std::move(f)), analytic_(analytic) {}

    Array values(const Array& x) const override {
        ++valueCalls;
        if (f_ == "rosenbrock" || f_ == "gap")
            return Array{10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]};
        if (f_ == "powell")
            return Array{x[0] + 10.0 * x[1], std::sqrt(5.0) * (x[2] - x[3]),
                         (x[1] - 2.0 * x[2]) * (x[1] - 2.0 * x[2]), std::sqrt(10.0) * (x[0] - x[3]) * (x[0] - x[3])};
        if (f_ == "sum")  // two variables, but only their sum matters
            return Array{x[0] + x[1] - 1.0, 2.0 * (x[0] + x[1]) - 3.0, (x[0] + x[1]) * (x[0] + x[1])};
        if (f_ == "constant")
            return Array{1.0, 2.0};
        if (f_ == "offset")  // the gradient is tiny compared with the residuals
            return Array{x[0] - 0.1, x[0] - 0.2, x[0] - 0.7, 4.0};
        if (f_ == "misled")  // its analytic derivative has the wrong sign
            return Array{1.0 + 1000.0 * (x[0] - 3.0), 0.5};
        if (f_ == "short")
            return Array{x[0] - 1.0};
        if (f_ == "quintic") {  // 60 points, five coefficients
            Array r(60);
            for (Size i = 0; i < r.size(); ++i) {
                const Real t = Real(i) / 20.0;
                r[i] = x[0] + t * (x[1] + t * (x[2] + t * (x[3] + t * x[4]))) -
                       (1.0 / (1.0 + t) + 0.01 * (Real(i % 7) - 3.0));
            }
            return r;
        }
        Array r(8);
        for (Size i = 0; i < r.size(); ++i) {
            const Real t = 0.5 * Real(i + 1);
            if (f_ == "rational")
                r[i] = x[0] / (1.0 + x[1] * t) - (3.0 / (1.0 + 0.7 * t) + 0.01 * (Real(i % 3) - 1.0));
            else if (f_ == "root")  // not a number when x[1] < 0
                r[i] = x[0] * t + std::sqrt(x[1]) - (0.3 * t + 0.1 + 0.01 * (Real(i % 3) - 1.0));
            else
                QL_FAIL("unknown function");
        }
        return r;
    }

    void jacobian(Matrix& jac, const Array& x) const override {
        ++jacobianCalls;
        if (!analytic_) {
            CostFunction::jacobian(jac, x);
            return;
        }
        std::fill(jac.begin(), jac.end(), 0.0);
        if (f_ == "gap" && x[0] > -1.0 && x[0] < 0.0) {  // no derivatives there
            std::fill(jac.begin(), jac.end(), std::numeric_limits<Real>::quiet_NaN());
        } else if (f_ == "rosenbrock" || f_ == "gap") {
            jac[0][0] = -20.0 * x[0];
            jac[0][1] = 10.0;
            jac[1][0] = -1.0;
        } else if (f_ == "powell") {
            jac[0][0] = 1.0;
            jac[0][1] = 10.0;
            jac[1][2] = std::sqrt(5.0);
            jac[1][3] = -std::sqrt(5.0);
            jac[2][1] = 2.0 * (x[1] - 2.0 * x[2]);
            jac[2][2] = -4.0 * (x[1] - 2.0 * x[2]);
            jac[3][0] = 2.0 * std::sqrt(10.0) * (x[0] - x[3]);
            jac[3][3] = -2.0 * std::sqrt(10.0) * (x[0] - x[3]);
        } else if (f_ == "misled") {
            jac[0][0] = -1000.0;
        } else if (f_ == "offset") {
            jac[0][0] = jac[1][0] = jac[2][0] = 1.0;
        } else {
            for (Size i = 0; i < jac.rows(); ++i) {
                const Real t = 0.5 * Real(i + 1);
                if (f_ == "rational") {
                    jac[i][0] = 1.0 / (1.0 + x[1] * t);
                    jac[i][1] = -x[0] * t / ((1.0 + x[1] * t) * (1.0 + x[1] * t));
                } else if (f_ == "root") {
                    jac[i][0] = t;
                    jac[i][1] = 0.5 / std::sqrt(x[1]);
                } else {
                    QL_FAIL("no analytic Jacobian");
                }
            }
        }
    }

    mutable int valueCalls = 0, jacobianCalls = 0;

  private:
    std::string f_;
    bool analytic_;
};

// --------------------------------------------------------------------------
// Building blocks
// --------------------------------------------------------------------------

std::vector<Object> enormCases() {
    const std::vector<std::vector<Real>> xs = {
        {3.0, 4.0},
        {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7},
        {-1.5, 0.0, 2.5e-3, 1.0e10},
        {0.0, 0.0},
        {},
        {1.0e-25, 3.0e-22, 2.0e-21, 5.0e-23},  // small components only
        {0.0, 1.0e-300, 1.0e-300},
        {1.0e25, 3.0e30, 2.0e28},              // large components only
        {1.0e20, 1.0e10, 1.0e-30},             // all three kinds
        {1.0e-19, 3.0e-20, 1.0e-20},           // small and intermediate
        {4.0e-20, 3.8e-20, 3.8e-20, 3.7e-20},  // the small sum matters
        {1.0e160, 1.0e160},                    // squares overflow
    };
    std::vector<Object> out;
    for (auto x : xs) {
        Object o;
        o.array("x", x);
        o.num("norm", MINPACK::enorm(int(x.size()), x.data()));
        out.push_back(o);
    }
    return out;
}

struct TestMatrix {
    std::string label;
    int m, n;
    std::vector<Real> a;  // by columns, as MINPACK stores it
};

std::vector<TestMatrix> matrices() {
    std::vector<Real> large;
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 50; ++i)
            large.push_back(1.0 / (1.0 + i + 3.0 * j) + 0.01 * ((i * (j + 2)) % 5));
    return {
        {"square", 3, 3, {1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 7.0, 8.25, 9.0}},
        {"tall", 5, 3, {0.1, -0.2, 0.3, 0.4, 0.5, 1.0, 1.1, -1.2, 1.3, 1.4, 10.0, 2.0, 3.0, -4.0, 0.7}},
        {"wide", 2, 3, {1.0, 2.0, 3.0, -4.0, 0.5, 6.0}},
        {"rank_deficient", 4, 3, {1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0, 1.0, 0.0, 0.0, 1.0}},
        {"zero_column", 3, 3, {1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 4.0, -1.0, 0.5}},
        // the second column nearly vanishes after the first step, so its norm is computed again
        {"norm_recomputed", 3, 2, {1.0, 1.0, 1.0, 1.0, 1.0, 1.0 + 1.0e-9}},
        {"single", 4, 1, {-3.0, 1.0, 0.25, 2.0}},
        {"large", 50, 4, large},
    };
}

std::vector<Object> qrfacCases() {
    std::vector<Object> out;
    for (const TestMatrix& t : matrices()) {
        for (const bool pivot : {true, false}) {
            std::vector<Real> a = t.a, rdiag(t.n), acnorm(t.n), wa(t.n);
            std::vector<int> ipvt(t.n);
            for (int j = 0; j < t.n; ++j)
                ipvt[j] = j;
            MINPACK::qrfac(t.m, t.n, a.data(), t.m, pivot ? 1 : 0, ipvt.data(), t.n, rdiag.data(), acnorm.data(),
                           wa.data());
            Object o;
            o.str("name", t.label + (pivot ? "/pivot" : "/plain")).integer("m", t.m).integer("n", t.n);
            o.boolean("pivot", pivot).array("a", t.a);
            o.array("factored", a).array("ipvt", ipvt).array("rdiag", rdiag).array("acnorm", acnorm);
            out.push_back(o);
        }
    }
    return out;
}

struct Factored {
    std::string label;
    int n;
    std::vector<Real> r;  // n x n, by columns; zeros below the diagonal
    std::vector<int> ipvt;
    std::vector<Real> qtb;
};

//! the triangular factors of the test matrices that have at least as many rows as columns
std::vector<Factored> factors() {
    std::vector<Factored> out;
    for (const TestMatrix& t : matrices()) {
        if (t.m < t.n)
            continue;
        std::vector<Real> a = t.a, rdiag(t.n), acnorm(t.n), wa(t.n);
        std::vector<int> ipvt(t.n);
        MINPACK::qrfac(t.m, t.n, a.data(), t.m, 1, ipvt.data(), t.n, rdiag.data(), acnorm.data(), wa.data());
        Factored f{t.label, t.n, std::vector<Real>(t.n * t.n, 0.0), ipvt, {}};
        for (int j = 0; j < t.n; ++j) {
            for (int i = 0; i < j; ++i)
                f.r[i + t.n * j] = a[i + t.m * j];
            f.r[j + t.n * j] = rdiag[j];
            f.qtb.push_back(1.5 - 0.7 * j);
        }
        out.push_back(f);
    }
    // exactly singular: qrfac leaves rounding noise on the diagonal, these have a true zero
    out.push_back({"exact_zero_last", 3, {2.0, 0.0, 0.0, 1.0, 3.0, 0.0, -1.0, 0.5, 0.0}, {2, 0, 1}, {1.0, -2.0, 0.5}});
    out.push_back({"exact_zero_first", 2, {0.0, 0.0, 1.0, 2.0}, {1, 0}, {1.0, -2.0}});
    return out;
}

std::vector<Object> qrsolvCases() {
    std::vector<Object> out;
    for (const Factored& f : factors()) {
        for (const std::string damping : {"none", "small", "large", "partial"}) {
            std::vector<Real> diag(f.n), r = f.r, x(f.n), sdiag(f.n), wa(f.n);
            for (int j = 0; j < f.n; ++j) {
                if (damping == "small")
                    diag[j] = 0.01 * (j + 1);
                else if (damping == "large")
                    diag[j] = 100.0 / (j + 1);
                else if (damping == "partial")
                    diag[j] = j == 0 ? 0.0 : 0.5;
            }
            MINPACK::qrsolv(f.n, r.data(), f.n, f.ipvt.data(), diag.data(), f.qtb.data(), x.data(), sdiag.data(),
                            wa.data());
            Object o;
            o.str("name", f.label + "/" + damping).integer("n", f.n).array("r", f.r).array("ipvt", f.ipvt);
            o.array("diag", diag).array("qtb", f.qtb);
            o.array("r_out", r).array("x", x).array("sdiag", sdiag);
            out.push_back(o);
        }
    }
    return out;
}

Object lmpar(const Factored& f, const std::vector<Real>& diag, Real delta, Real start) {
    std::vector<Real> qtb = f.qtb, r = f.r, x(f.n), sdiag(f.n), wa1(f.n), wa2(f.n);
    std::vector<int> ipvt = f.ipvt;
    Real par = start;
    MINPACK::lmpar(f.n, r.data(), f.n, ipvt.data(), diag.data(), qtb.data(), delta, &par, x.data(), sdiag.data(),
                   wa1.data(), wa2.data());
    Object o;
    o.str("name", f.label).integer("n", f.n).array("r", f.r).array("ipvt", f.ipvt);
    o.array("diag", diag).array("qtb", f.qtb).num("delta", delta).num("par_in", start);
    o.num("par", par).array("x", x);
    return o;
}

std::vector<Object> lmparCases() {
    std::vector<Object> out;
    for (const Factored& f : factors()) {
        std::vector<Real> diag(f.n);
        for (int j = 0; j < f.n; ++j)
            diag[j] = 1.0 + 0.5 * j;
        // from "the Gauss-Newton step is short enough" to a step that must be cut hard
        for (const Real delta : {1.0e6, 0.5, 1.0e-2, 1.0e-6})
            for (const Real start : {0.0, 0.3, 1.0e9})
                out.push_back(lmpar(f, diag, delta, start));
    }
    // gives up after 10 iterations
    const Factored slow{"slow",
                        3,
                        {-0.8804, 0.0, 0.0, 132.6464, 0.118, 0.0, 74.0065, -6.897, 0.0},
                        {0, 2, 1},
                        {-0.96, -0.62, -1.2}};
    out.push_back(lmpar(slow, {10.0, 0.01, 1.0}, 0.1, 1.0e9));
    return out;
}

//! the residuals as MINPACK wants them, noting the flag of every call
MINPACK::LmdifCostFunction residualCallback(const Residuals& f, std::vector<int>& flags, int abortAt) {
    return [&f, &flags, abortAt](int, int n, Real* x, Real* fvec, int* iflag) {
        flags.push_back(*iflag);
        const Array r = f.values(Array(x, x + n));
        std::copy(r.begin(), r.end(), fvec);
        if (int(flags.size()) == abortAt)
            *iflag = -7;
    };
}

std::vector<Object> fdjac2Cases() {
    struct Case {
        std::string f;
        Array x;
        Real epsfcn;
        int abortAt;
    };
    const std::vector<Case> cases = {
        {"rosenbrock", {-1.2, 1.0}, 1.0e-8, 0},
        {"rosenbrock", {0.0, 1.0}, 1.0e-8, 0},     // a zero variable steps by eps itself
        {"powell", {3.0, -1.0, 0.0, 1.0}, 0.0, 0},  // epsfcn below the machine precision
        {"rational", {1.0, 0.1}, 1.0e-4, 0},
        {"quintic", {1.0, 0.5, -0.25, 0.1, 2.0}, 1.0e-10, 0},
        {"powell", {3.0, -1.0, 0.0, 1.0}, 1.0e-8, 3},  // stops after two columns
    };
    std::vector<Object> out;
    for (const Case& c : cases) {
        const Residuals f(c.f, false);
        Array x = c.x;
        const Array r = f.values(x);
        const int m = int(r.size()), n = int(x.size());
        std::vector<Real> fjac(m * n), wa(m);
        std::vector<int> flags;
        int iflag = 2;
        MINPACK::fdjac2(m, n, x.begin(), r.begin(), fjac.data(), m, &iflag, c.epsfcn, wa.data(),
                        residualCallback(f, flags, c.abortAt));
        Object o;
        o.str("function", c.f).array("x", c.x).num("epsfcn", c.epsfcn).integer("abort_at", c.abortAt);
        o.array("fjac", fjac).integer("iflag", iflag).integer("calls", long(flags.size()));
        out.push_back(o);
    }
    return out;
}

// --------------------------------------------------------------------------
// lmdif
// --------------------------------------------------------------------------

std::vector<Object> lmdifCases() {
    struct Case {
        std::string label, f;
        Array x;
        Real ftol, xtol, gtol;
        int maxfev;
        Array diag = Array();  // given: scaling mode 2
        Real factor = 100.0;
        int nprint = 0;
        bool analytic = false;
        int abortAt = 0;
    };
    const std::vector<Case> cases = {
        {"info 1", "rational", {1.0, 0.1}, 1e-4, 0.0, 0.0, 500},
        {"info 2", "rational", {1.0, 0.1}, 0.0, 1e-4, 0.0, 500},
        {"info 3", "rational", {1.0, 0.1}, 1e-3, 1e-3, 0.0, 500},
        {"info 4", "rational", {1.0, 0.1}, 0.0, 0.0, 1e-4, 500},
        {"info 5", "rational", {1.0, 0.1}, 0.0, 0.0, 0.0, 7},
        {"info 6", "rational", {0.75, 0.8}, 0.0, 0.0, 0.0, 500},
        {"info 7", "misled", {5.0}, 0.0, 0.0, 0.0, 500, Array(), 100.0, 0, true},
        {"info 8", "offset", {2.0}, 0.0, 0.0, 0.0, 500, Array(), 100.0, 0, true},
        {"own scaling", "rational", {1.0, 0.1}, 1e-10, 1e-10, 1e-10, 500, {0.5, 20.0}},
        {"own scaling, not positive", "rational", {1.0, 0.1}, 1e-10, 1e-10, 1e-10, 500, {0.5, 0.0}},
        {"small first step", "rosenbrock", {-1.2, 1.0}, 1e-10, 1e-10, 1e-10, 500, Array(), 0.1},
        {"zero start", "quintic", {0.0, 0.0, 0.0, 0.0, 0.0}, 1e-10, 1e-10, 1e-10, 500},
        {"printing", "rosenbrock", {-1.2, 1.0}, 1e-10, 1e-10, 1e-10, 40, Array(), 100.0, 3},
        {"analytic Jacobian", "powell", {3.0, -1.0, 0.0, 1.0}, 1e-10, 1e-10, 1e-10, 500, Array(), 100.0, 0, true},
        {"stopped at the start", "rosenbrock", {-1.2, 1.0}, 1e-10, 1e-10, 1e-10, 500, Array(), 100.0, 0, false, 1},
        {"stopped in the Jacobian", "rosenbrock", {-1.2, 1.0}, 1e-10, 1e-10, 1e-10, 500, Array(), 100.0, 0, false, 3},
        {"stopped in a trial step", "rosenbrock", {-1.2, 1.0}, 1e-10, 1e-10, 1e-10, 500, Array(), 100.0, 0, false, 4},
        {"stopped while printing", "rosenbrock", {-1.2, 1.0}, 1e-10, 1e-10, 1e-10, 500, Array(), 100.0, 1, false, 4},
        {"negative ftol", "rosenbrock", {-1.2, 1.0}, -1.0, 1e-10, 1e-10, 500},
        {"negative xtol", "rosenbrock", {-1.2, 1.0}, 1e-10, -1.0, 1e-10, 500},
        {"negative gtol", "rosenbrock", {-1.2, 1.0}, 1e-10, 1e-10, -1.0, 500},
        {"no evaluations", "rosenbrock", {-1.2, 1.0}, 1e-10, 1e-10, 1e-10, 0},
        {"no step", "rosenbrock", {-1.2, 1.0}, 1e-10, 1e-10, 1e-10, 500, Array(), 0.0},
        {"too few functions", "short", {0.5, 0.5}, 1e-10, 1e-10, 1e-10, 500},
    };
    std::vector<Object> out;
    for (const Case& c : cases) {
        const Residuals f(c.f, c.analytic);
        const int m = int(f.values(c.x).size()), n = int(c.x.size());
        Array x = c.x;
        const int mode = c.diag.empty() ? 1 : 2;
        std::vector<Real> diag(n), fvec(m), fjac(m * n), qtf(n), wa1(n), wa2(n), wa3(n), wa4(m);
        std::copy(c.diag.begin(), c.diag.end(), diag.begin());
        std::vector<int> ipvt(n), flags;
        MINPACK::LmdifCostFunction jac;
        if (c.analytic)
            jac = [&f](int rows, int columns, Real* at, Real* to, int*) {
                Matrix j(rows, columns);
                f.jacobian(j, Array(at, at + columns));
                const Matrix t = transpose(j);
                std::copy(t.begin(), t.end(), to);
            };
        int info = -99, nfev = -99;
        MINPACK::lmdif(m, n, x.begin(), fvec.data(), c.ftol, c.xtol, c.gtol, c.maxfev, 1e-8, diag.data(), mode,
                       c.factor, c.nprint, &info, &nfev, fjac.data(), m, ipvt.data(), qtf.data(), wa1.data(),
                       wa2.data(), wa3.data(), wa4.data(), residualCallback(f, flags, c.abortAt), jac);
        std::vector<Real> upper;  // R by columns
        if (info > 0)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i <= j; ++i)
                    upper.push_back(fjac[i + m * j]);
        Object o;
        o.str("name", c.label).str("function", c.f).array("start", c.x);
        o.num("ftol", c.ftol).num("xtol", c.xtol).num("gtol", c.gtol).integer("maxfev", c.maxfev);
        o.array("scale", c.diag).num("factor", c.factor).integer("nprint", c.nprint);
        o.boolean("analytic", c.analytic).integer("abort_at", c.abortAt);
        o.integer("info", info).integer("nfev", nfev).array("x", x).array("fvec", fvec).array("diag", diag);
        o.array("ipvt", ipvt).array("qtf", qtf).array("r", upper).array("flags", flags);
        out.push_back(o);
    }
    return out;
}

// --------------------------------------------------------------------------
// LevenbergMarquardt
// --------------------------------------------------------------------------

struct Run {
    std::string name, f;
    Array x;
    std::string jacobian = "none";     // none, default or analytic
    std::string constraint = "none";   // none, positive or boundary (between 0.5 and 2)
    Size maxIterations = 400;
    Real functionEpsilon = 1e-10, epsfcn = 1e-8, xtol = 1e-10, gtol = 1e-10;
};

Object minimize(const Run& run) {
    Residuals f(run.f, run.jacobian == "analytic");
    NoConstraint none;
    PositiveConstraint positive;
    BoundaryConstraint boundary(0.5, 2.0);
    Constraint& constraint = run.constraint == "positive" ? static_cast<Constraint&>(positive) :
                             run.constraint == "boundary" ? static_cast<Constraint&>(boundary) :
                                                            static_cast<Constraint&>(none);
    Problem problem(f, constraint, run.x);
    const EndCriteria ec(run.maxIterations, 2, 1e-10, run.functionEpsilon, 1e-10);
    LevenbergMarquardt lm(run.epsfcn, run.xtol, run.gtol, run.jacobian != "none");
    Object o;
    o.str("name", run.name).str("function", run.f).array("start", run.x);
    o.str("jacobian", run.jacobian).str("constraint", run.constraint);
    o.integer("max_iterations", long(run.maxIterations)).num("function_epsilon", run.functionEpsilon);
    o.num("epsfcn", run.epsfcn).num("xtol", run.xtol).num("gtol", run.gtol);
    try {
        const EndCriteria::Type type = lm.minimize(problem, ec);
        o.array("x", problem.currentValue()).num("value", problem.functionValue()).integer("type", int(type));
    } catch (const Error& e) {
        o.str("error", e.what());
    }
    o.integer("evaluations", problem.functionEvaluation());
    o.integer("value_calls", f.valueCalls).integer("jacobian_calls", f.jacobianCalls);
    return o;
}

std::vector<Object> minimizeCases() {
    std::vector<Object> out;
    const std::vector<Run> starts = {
        {"rosenbrock", "rosenbrock", {-1.2, 1.0}}, {"powell", "powell", {3.0, -1.0, 0.0, 1.0}},
        {"rational", "rational", {1.0, 0.1}},      {"rational_far", "rational", {20.0, 5.0}},
        {"root", "root", {0.5, 1.0}},              {"root_far", "root", {3.0, 0.01}},
    };
    for (const Run& s : starts) {
        for (const std::string jac : {"none", "default", "analytic"}) {
            for (const std::string constraint : {"none", "positive"}) {
                if (constraint == "positive" && (s.x[0] <= 0.0 || s.x[1] <= 0.0))
                    continue;
                for (const Size maxIterations : {3, 400}) {
                    Run run = s;
                    run.jacobian = jac;
                    run.constraint = constraint;
                    run.maxIterations = maxIterations;
                    run.name += "/" + jac + "/" + constraint + "/" + std::to_string(maxIterations);
                    out.push_back(minimize(run));
                }
            }
        }
    }

    const Real eps = 1e-10;
    const std::vector<Run> more = {
        {"many residuals", "quintic", {1.0, 1.0, 1.0, 1.0, 1.0}},
        {"many residuals, central differences", "quintic", {1.0, 1.0, 1.0, 1.0, 1.0}, "default"},
        {"zero start", "quintic", {0.0, 0.0, 0.0, 0.0, 0.0}},
        {"rank-deficient", "sum", {0.3, 0.4}},
        {"rank-deficient, central differences", "sum", {0.3, 0.4}, "default"},
        {"constant residuals", "constant", {0.3, 0.4}},
        // the optimum of both is outside: the penalty holds the iterate at the border
        {"active bound", "rational", {1.0, 1.0}, "none", "boundary"},
        {"active bound, central differences", "rational", {1.0, 1.0}, "default", "boundary"},
        {"active bound, analytic", "rational", {1.0, 1.0}, "analytic", "boundary"},
        // every point tried is infeasible, so all residuals are the penalty and nothing moves
        {"infeasible start", "rosenbrock", {-1.2, 1.0}, "none", "positive"},
        {"infeasible start, analytic", "rosenbrock", {-1.2, 1.0}, "analytic", "positive"},
        // the residuals at the start are the penalty, but a trial step gets back inside
        {"infeasible start, recovers", "rosenbrock", {0.3, 0.7}, "analytic", "boundary"},
        // the steps of the finite difference cross the border, so the penalty is in the Jacobian
        {"start next to the border", "rosenbrock", {1.9999, 1.0}, "none", "boundary"},
        {"start on the border", "rosenbrock", {1.0, 2.0}, "none", "boundary"},
        {"start on the border, long", "rational", {2.0, 1.99995}, "none", "boundary"},
        // without derivatives at an iterate, those of the start are used
        {"gap in the Jacobian", "gap", {-1.2, 1.0}, "analytic"},
        // infinite derivatives at the start, which is also what the optimizer falls back to
        {"infinite Jacobian", "root", {0.5, 0.0}, "analytic", "none", 20},
        {"loose function tolerance", "rational", {1.0, 0.1}, "none", "none", 400, 1e-3},
        {"loose parameter tolerance", "rational", {1.0, 0.1}, "none", "none", 400, eps, 1e-8, 1e-3},
        {"loose gradient tolerance", "rational", {1.0, 0.1}, "none", "none", 400, eps, 1e-8, eps, 1e-3},
        {"wide differences", "rational", {1.0, 0.1}, "none", "none", 400, eps, 1e-2},
        {"narrow differences", "rational", {1.0, 0.1}, "none", "none", 400, eps, 0.0},
        {"f tolerance too small", "rational", {0.75, 0.8}, "none", "none", 400, 0.0, 1e-8, 0.0, 0.0},
        {"x tolerance too small", "misled", {5.0}, "analytic", "none", 400, 0.0, 1e-8, 0.0, 0.0},
        {"g tolerance too small", "offset", {2.0}, "analytic", "none", 400, 0.0, 1e-8, 0.0, 0.0},
        {"no variables", "constant", Array()},
        {"too few functions", "short", {0.5, 0.5}},
        {"negative f tolerance", "rational", {1.0, 0.1}, "none", "none", 400, -1.0},
        {"negative x tolerance", "rational", {1.0, 0.1}, "none", "none", 400, eps, 1e-8, -1.0},
        {"negative g tolerance", "rational", {1.0, 0.1}, "none", "none", 400, eps, 1e-8, eps, -1.0},
        // maxIterations * (n + 1) is stored in an int: these wrap to 0, to a negative number and to 5
        {"null evaluations", "quintic", {1.0, 1.0, 1.0, 1.0, 1.0}, "none", "none", Size(2147483648)},
        {"negative evaluations", "rational", {1.0, 0.1}, "none", "none", Size(1000000000)},
        {"wrapped evaluations", "rational", {1.0, 0.1}, "none", "none", Size(1431655767)},
    };
    for (const Run& run : more)
        out.push_back(minimize(run));
    return out;
}

} // namespace

int main() {
    std::cout << "{\n";
    printSection("enorm", enormCases());
    printSection("qrfac", qrfacCases());
    printSection("qrsolv", qrsolvCases());
    printSection("lmpar", lmparCases());
    printSection("fdjac2", fdjac2Cases());
    printSection("lmdif", lmdifCases());
    printSection("minimize", minimizeCases(), true);
    std::cout << "}\n";
    return 0;
}
