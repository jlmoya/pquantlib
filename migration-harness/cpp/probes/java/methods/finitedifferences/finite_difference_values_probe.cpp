// migration-harness/cpp/probes/java/methods/finitedifferences/finite_difference_values_probe.cpp
// The variance meshers of Heston, boundaries that change with
// time, the jumps of Bates near a boundary and the inverse of the distribution of a Black-Scholes process.

#include <ql/version.hpp>
#include <ql/math/array.hpp>
#include <ql/methods/finitedifferences/meshers/fdmhestonvariancemesher.hpp>
#include <ql/methods/finitedifferences/meshers/fdmmeshercomposite.hpp>
#include <ql/methods/finitedifferences/meshers/uniform1dmesher.hpp>
#include <ql/methods/finitedifferences/operators/fdmbatesop.hpp>
#include <ql/methods/finitedifferences/operators/fdmlinearoplayout.hpp>
#include <ql/methods/finitedifferences/tridiagonaloperator.hpp>
#include <ql/methods/finitedifferences/utilities/fdmdirichletboundary.hpp>
#include <ql/methods/finitedifferences/utilities/fdmtimedepdirichletboundary.hpp>
#include <ql/methods/finitedifferences/utilities/gbsmrndcalculator.hpp>
#include <ql/processes/batesprocess.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancesurface.hpp>
#include <ql/termstructures/volatility/equityfx/localconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    ReferenceWriter out("java/methods/finitedifferences/finite/difference/values", QL_VERSION,
                        "finite_difference_values_probe");

    const Date today(16, September, 2015);

    json numbers(const Array& a) {
        json r = json::array();
        for (Real x : a)
            r.push_back(x);
        return r;
    }

    Handle<YieldTermStructure> flat(Rate r) {
        return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, Actual365Fixed()));
    }

    Handle<Quote> spot() {
        return Handle<Quote>(ext::make_shared<SimpleQuote>(100.0));
    }

    json described(const Fdm1dMesher& mesher, Real vola) {
        json expected;
        json locations = json::array();
        for (Real x : mesher.locations())
            locations.push_back(x);
        expected["locations"] = locations;
        expected["vola"] = vola;
        return expected;
    }

    void mesher(const std::string& name, Real v0, Real kappa, Real theta, Real sigma, Time maturity, Size size,
                Size steps, Real epsilon, Real mixing) {
        const auto process =
            ext::make_shared<HestonProcess>(flat(0.03), flat(0.01), spot(), v0, kappa, theta, sigma, -0.5);
        const FdmHestonVarianceMesher plain(size, process, maturity, steps, epsilon, mixing);
        out.addCase("variance, " + name, json::object(), described(plain, plain.volaEstimate()));
        const FdmHestonLocalVolatilityVarianceMesher local(
            size, process, ext::make_shared<LocalConstantVol>(today, 0.8, Actual365Fixed()), maturity, steps, epsilon,
            mixing);
        out.addCase("local variance, " + name, json::object(), described(local, local.volaEstimate()));
    }

    void meshers() {
        mesher("usual", 0.04, 1.5, 0.05, 0.4, 1.0, 10, 10, 1.0e-4, 1.0);
        mesher("much volatility", 0.04, 3.0, 0.04, 1.2, 2.0, 25, 10, 1.0e-4, 0.9);
        mesher("little volatility", 0.09, 1.0, 0.09, 1.0e-2, 1.0, 10, 10, 1.0e-4, 1.0);
        mesher("hardly any volatility", 0.09, 1.0, 0.09, 1.0e-3, 1.0, 10, 10, 1.0e-4, 1.0);
        mesher("no volatility", 0.09, 1.0, 0.09, 1.0e-6, 8.0, 10, 10, 1.0e-4, 1.0);
        mesher("start above", 0.3, 5.0, 0.04, 0.3, 1.0, 15, 5, 1.0e-3, 1.0);
        mesher("start above, little volatility", 0.3, 5.0, 0.04, 0.02, 1.0, 15, 5, 1.0e-3, 1.0);
        mesher("start below, little volatility", 0.01, 5.0, 0.09, 0.02, 1.0, 15, 5, 1.0e-3, 1.0);
        mesher("start on the bound of two cells", 0.09, 1.0, 0.09, 1.0e-6, 8.0, 11, 10, 1.0e-4, 1.0);
    }

    void boundaries() {
        const auto grid = ext::make_shared<FdmMesherComposite>(ext::make_shared<Uniform1dMesher>(4.0, 5.2, 5),
                                                               ext::make_shared<Uniform1dMesher>(0.01, 0.1, 4));
        const auto bates = ext::make_shared<BatesProcess>(flat(0.03), flat(0.01), spot(), 0.04, 1.5, 0.05, 0.4,
                                                          -0.6, 0.3, -0.1, 0.2);
        Array a(20);
        for (Size i = 0; i < 20; ++i)
            a[i] = 1.0 + 0.25 * i * (i % 3);
        FdmBatesOp free(grid, bates, FdmBoundaryConditionSet(), 12);
        free.setTime(0.1, 0.2);
        out.addCase("Bates, no boundary", json::object(), numbers(free.apply(a)));
        FdmBoundaryConditionSet both;
        both.push_back(ext::make_shared<FdmDirichletBoundary>(grid, 0.5, 0, BoundaryCondition<FdmLinearOp>::Lower));
        both.push_back(ext::make_shared<FdmDirichletBoundary>(grid, 2.5, 0, BoundaryCondition<FdmLinearOp>::Upper));
        FdmBatesOp bound(grid, bates, both, 12);
        bound.setTime(0.1, 0.2);
        out.addCase("Bates, boundaries", json::object(), numbers(bound.apply(a)));
        out.addCase("Bates, boundaries, mixed", json::object(), numbers(bound.apply_mixed(a)));

        FdmTimeDepDirichletBoundary along(grid, std::function<Array(Real)>([](Real t) {
                                              Array values(4);
                                              for (Size i = 0; i < 4; ++i)
                                                  values[i] = t * (i + 1);
                                              return values;
                                          }),
                                          0, BoundaryCondition<FdmLinearOp>::Upper);
        along.setTime(0.75);
        Array b(a);
        along.applyAfterApplying(b);
        out.addCase("boundary, values along it", json::object(), numbers(b));
    }

    void distribution() {
        Matrix vols(3, 1);
        vols[0][0] = 0.35;
        vols[1][0] = 0.25;
        vols[2][0] = 0.2;
        const auto surface = ext::make_shared<BlackVarianceSurface>(
            today, NullCalendar(), std::vector<Date>(1, today + 365), std::vector<Real>{50.0, 100.0, 150.0}, vols,
            Actual365Fixed());
        surface->enableExtrapolation();
        const GBSMRNDCalculator calculator(ext::make_shared<GeneralizedBlackScholesProcess>(
            spot(), flat(0.01), flat(0.03), Handle<BlackVolTermStructure>(surface)));
        json expected = json::array();
        for (Real q : {0.01, 0.1, 0.5, 0.75, 0.99})
            expected.push_back(calculator.invcdf(q, 1.0));
        out.addCase("inverse distribution", json::object(), expected);
    }

    json result(const std::function<Real()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    // densities and quantiles inside and outside of a surface, with and without extrapolation
    void distributions() {
        const std::vector<Date> dates = {today + 182, today + 365, today + 1095};
        const std::vector<Real> strikes = {40.0, 80.0, 100.0, 120.0, 200.0};
        Matrix vols(strikes.size(), dates.size());
        for (Size i = 0; i < strikes.size(); ++i)
            for (Size j = 0; j < dates.size(); ++j)
                vols[i][j] = 0.25 - 0.0006 * (strikes[i] - 100.0) + 0.01 * j;
        for (const bool extrapolate : {true, false}) {
            const auto surface = ext::make_shared<BlackVarianceSurface>(
                today, NullCalendar(), dates, strikes, vols, Actual365Fixed(),
                BlackVarianceSurface::ConstantExtrapolation, BlackVarianceSurface::ConstantExtrapolation);
            if (extrapolate)
                surface->enableExtrapolation();
            const GBSMRNDCalculator calculator(ext::make_shared<GeneralizedBlackScholesProcess>(
                spot(), flat(0.02), flat(0.05), Handle<BlackVolTermStructure>(surface)));
            json expected;
            for (const Time t : {0.0, 0.25, 1.0, 2.7, 4.0}) {
                for (const Real k : {40.02, 90.0, 100.0, 130.0, 199.9, 230.0}) {
                    expected["pdf"].push_back(result([&] { return calculator.pdf(k, t); }));
                    expected["cdf"].push_back(result([&] { return calculator.cdf(k, t); }));
                }
                for (const Real q : {0.0, 0.05, 0.3, 0.5, 0.8, 0.97, 1.0})
                    expected["invcdf"].push_back(result([&] { return calculator.invcdf(q, t); }));
            }
            out.addCase(std::string("distribution, ") + (extrapolate ? "extrapolated" : "not extrapolated"),
                        json::object(), expected);
        }
    }

    void operators() {
        // an operator has numbers of its own
        Array low(2, 1.0), mid(3, 4.0), high(2, 2.0);
        TridiagonalOperator op(low, mid, high);
        TridiagonalOperator copy(op);
        op.setFirstRow(8.0, 0.5);
        json expected;
        expected["given"] = numbers(mid);
        expected["changed"] = numbers(op.diagonal());
        expected["copied"] = numbers(copy.diagonal());
        out.addCase("tridiagonal, copies", json::object(), expected);
    }
}

int main() {
    Settings::instance().evaluationDate() = today;
    meshers();
    boundaries();
    distribution();
    distributions();
    operators();
    out.write();
    return 0;
}
