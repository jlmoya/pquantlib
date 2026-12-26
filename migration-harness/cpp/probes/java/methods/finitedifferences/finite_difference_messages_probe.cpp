// migration-harness/cpp/probes/java/methods/finitedifferences/finite_difference_messages_probe.cpp
// What the classes of ql/methods/finitedifferences say when they refuse their arguments.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/finitedifferences/fdmextendedornsteinuhlenbeckop.hpp>
#include <ql/experimental/processes/extendedornsteinuhlenbeckprocess.hpp>
#include <ql/math/array.hpp>
#include <ql/methods/finitedifferences/meshers/concentrating1dmesher.hpp>
#include <ql/methods/finitedifferences/meshers/fdmmeshercomposite.hpp>
#include <ql/methods/finitedifferences/meshers/uniform1dmesher.hpp>
#include <ql/methods/finitedifferences/operators/fdm2dblackscholesop.hpp>
#include <ql/methods/finitedifferences/operators/fdmbatesop.hpp>
#include <ql/methods/finitedifferences/operators/fdmcirop.hpp>
#include <ql/methods/finitedifferences/operators/fdmhestonfwdop.hpp>
#include <ql/methods/finitedifferences/operators/fdmhestonhullwhiteop.hpp>
#include <ql/methods/finitedifferences/operators/fdmhestonop.hpp>
#include <ql/methods/finitedifferences/operators/fdmlinearoplayout.hpp>
#include <ql/methods/finitedifferences/operators/fdmornsteinuhlenbeckop.hpp>
#include <ql/methods/finitedifferences/operators/fdmsabrop.hpp>
#include <ql/methods/finitedifferences/operators/fdmsquarerootfwdop.hpp>
#include <ql/methods/finitedifferences/operators/ninepointlinearop.hpp>
#include <ql/methods/finitedifferences/operators/triplebandlinearop.hpp>
#include <ql/methods/finitedifferences/tridiagonaloperator.hpp>
#include <ql/methods/finitedifferences/utilities/fdmdirichletboundary.hpp>
#include <ql/methods/finitedifferences/utilities/fdmtimedepdirichletboundary.hpp>
#include <ql/methods/finitedifferences/utilities/gbsmrndcalculator.hpp>
#include <ql/methods/finitedifferences/utilities/smilesectionrndcalculator.hpp>
#include <ql/processes/batesprocess.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/coxingersollrossprocess.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/processes/hullwhiteprocess.hpp>
#include <ql/processes/ornsteinuhlenbeckprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancecurve.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancesurface.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/termstructures/yield/discountcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    ReferenceWriter out("java/methods/finitedifferences/finite/difference/messages", QL_VERSION,
                        "finite_difference_messages_probe");

    const Date today(16, September, 2015);

    void refused(const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase(name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    }

    TridiagonalOperator tridiagonal(Real first, Real second) {
        TridiagonalOperator op(3);
        op.setFirstRow(first, 1.0);
        op.setMidRow(1, 1.0, second, 1.0);
        op.setLastRow(1.0, 4.0);
        return op;
    }

    void tridiagonalOperators() {
        refused("tridiagonal, one row", [] { TridiagonalOperator(1); });
        refused("tridiagonal, low", [] { TridiagonalOperator(Array(3), Array(3), Array(2)); });
        refused("tridiagonal, high", [] { TridiagonalOperator(Array(2), Array(3), Array(1)); });
        refused("tridiagonal, middle row 0", [] { tridiagonal(4.0, 4.0).setMidRow(0, 1.0, 1.0, 1.0); });
        refused("tridiagonal, middle row 2", [] { tridiagonal(4.0, 4.0).setMidRow(2, 1.0, 1.0, 1.0); });
        refused("tridiagonal, apply without rows", [] { TridiagonalOperator().applyTo(Array(3)); });
        refused("tridiagonal, apply", [] { tridiagonal(4.0, 4.0).applyTo(Array(4)); });
        refused("tridiagonal, solve without rows", [] { TridiagonalOperator().solveFor(Array(3)); });
        refused("tridiagonal, solve", [] { tridiagonal(4.0, 4.0).solveFor(Array(2)); });
        refused("tridiagonal, first element", [] { tridiagonal(0.0, 4.0).solveFor(Array(3, 1.0)); });
        refused("tridiagonal, first element almost zero",
                [] { tridiagonal(1.0e-30, 4.0).solveFor(Array(3, 1.0)); });
        refused("tridiagonal, singular", [] { tridiagonal(2.0, 0.5).solveFor(Array(3, 1.0)); });
        refused("tridiagonal, SOR without rows", [] { TridiagonalOperator().SOR(Array(3), 1.0e-4); });
        refused("tridiagonal, SOR", [] { tridiagonal(4.0, 4.0).SOR(Array(2), 1.0e-4); });
        refused("tridiagonal, SOR, tolerance", [] {
            // rows that are equal, with values that are not: every iteration adds the same amount
            TridiagonalOperator op(2);
            op.setFirstRow(1.0, 1.0);
            op.setLastRow(1.0, 1.0);
            Array rhs(2, 0.0);
            rhs[0] = 1.0;
            op.SOR(rhs, 1.0e-4);
        });
    }

    ext::shared_ptr<FdmMesherComposite> mesher(Real from2, Real to2) {
        return ext::make_shared<FdmMesherComposite>(
            ext::make_shared<Uniform1dMesher>(4.0, 5.2, 5), ext::make_shared<Uniform1dMesher>(from2, to2, 4));
    }

    ext::shared_ptr<FdmMesherComposite> mesher3() {
        return ext::make_shared<FdmMesherComposite>(
            ext::make_shared<Uniform1dMesher>(4.0, 5.2, 5), ext::make_shared<Uniform1dMesher>(0.01, 0.1, 4),
            ext::make_shared<Uniform1dMesher>(-0.1, 0.1, 3));
    }

    Handle<YieldTermStructure> flat(Rate r) {
        return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, Actual365Fixed()));
    }

    Handle<Quote> spot() {
        return Handle<Quote>(ext::make_shared<SimpleQuote>(100.0));
    }

    ext::shared_ptr<GeneralizedBlackScholesProcess> process(const ext::shared_ptr<BlackVolTermStructure>& vol) {
        return ext::make_shared<GeneralizedBlackScholesProcess>(spot(), flat(0.01), flat(0.03),
                                                                Handle<BlackVolTermStructure>(vol));
    }

    ext::shared_ptr<GeneralizedBlackScholesProcess> process(Volatility vol) {
        return process(ext::make_shared<BlackConstantVol>(today, NullCalendar(), vol, Actual365Fixed()));
    }

    ext::shared_ptr<HestonProcess> heston() {
        return ext::make_shared<HestonProcess>(flat(0.03), flat(0.01), spot(), 0.04, 1.5, 0.05, 0.4, -0.6);
    }

    void directions(const std::string& name, const FdmLinearOpComposite& op, Size size, Size direction) {
        refused(name + ", apply", [&] { op.apply_direction(direction, Array(size, 1.0)); });
        refused(name + ", solve", [&] { op.solve_splitting(direction, Array(size, 1.0), 0.5); });
    }

    // nothing else than what has to be written
    class PlainOperator : public FdmLinearOpComposite {
      public:
        Size size() const override { return 1; }
        void setTime(Time, Time) override {}
        Array apply(const Array& r) const override { return r; }
        Array apply_mixed(const Array& r) const override { return r; }
        Array apply_direction(Size, const Array& r) const override { return r; }
        Array solve_splitting(Size, const Array& r, Real) const override { return r; }
        Array preconditioner(const Array& r, Real) const override { return r; }
    };

    void operators() {
        const auto variance = mesher(0.01, 0.1);
        FdmHestonOp hestonOp(variance, heston());
        hestonOp.setTime(0.1, 0.2);
        directions("Heston", hestonOp, 20, 2);
        FdmHestonFwdOp fwdOp(variance, heston());
        fwdOp.setTime(0.1, 0.2);
        directions("Heston forward", fwdOp, 20, 2);
        const auto hullWhite = ext::make_shared<HullWhiteProcess>(flat(0.03), 0.1, 0.01);
        FdmHestonHullWhiteOp hhwOp(mesher3(), heston(), hullWhite, 0.3);
        hhwOp.setTime(0.1, 0.2);
        directions("Heston Hull-White", hhwOp, 60, 3);
        refused("Heston Hull-White, correlation",
                [&] { FdmHestonHullWhiteOp(mesher3(), heston(), hullWhite, 0.9); });
        FdmSabrOp sabrOp(mesher(-2.0, 0.0), flat(0.03).currentLink(), 100.0, 0.3, 0.5, 0.4, -0.2);
        sabrOp.setTime(0.1, 0.2);
        directions("SABR", sabrOp, 20, 2);
        Fdm2dBlackScholesOp twoAssets(mesher(4.0, 5.2), process(0.2), process(0.3), 0.4, 1.0);
        twoAssets.setTime(0.1, 0.2);
        directions("two assets", twoAssets, 20, 2);
        FdmCIROp cirOp(mesher(0.01, 0.1), ext::make_shared<CoxIngersollRossProcess>(0.2, 0.1, 0.05, 0.04),
                       process(0.2), 0.3, 100.0);
        cirOp.setTime(0.1, 0.2);
        directions("CIR", cirOp, 20, 2);

        // the curve ends after a year
        const auto curve = ext::make_shared<DiscountCurve>(std::vector<Date>{today, today + 365},
                                                           std::vector<DiscountFactor>{1.0, 0.97}, Actual365Fixed());
        const auto line = ext::make_shared<FdmMesherComposite>(ext::make_shared<Uniform1dMesher>(-0.5, 0.5, 5));
        refused("Ornstein-Uhlenbeck, after the end of the curve", [&] {
            FdmOrnsteinUhlenbeckOp(line, ext::make_shared<OrnsteinUhlenbeckProcess>(1.0, 0.2), curve)
                .setTime(1.5, 2.0);
        });
        refused("extended Ornstein-Uhlenbeck, after the end of the curve", [&] {
            FdmExtendedOrnsteinUhlenbeckOp(
                line, ext::make_shared<ExtendedOrnsteinUhlenbeckProcess>(1.0, 0.2, 0.0, [](Real x) { return x; }),
                curve, FdmBoundaryConditionSet())
                .setTime(1.5, 2.0);
        });

        const auto bates = ext::make_shared<BatesProcess>(flat(0.03), flat(0.01), spot(), 0.04, 1.5, 0.05, 0.4,
                                                          -0.6, 0.3, -0.1, 0.2);
        FdmBatesOp batesOp(variance, bates, FdmBoundaryConditionSet(), 12);
        refused("Bates, matrix", [&] { batesOp.toMatrix(); });
        refused("Bates, matrices", [&] { batesOp.toMatrixDecomp(); });
        FdmBoundaryConditionSet timeDependent;
        timeDependent.push_back(ext::make_shared<FdmTimeDepDirichletBoundary>(
            variance, std::function<Real(Real)>([](Real) { return 1.0; }), 0, BoundaryCondition<FdmLinearOp>::Upper));
        FdmBatesOp other(variance, bates, timeDependent, 12);
        other.setTime(0.1, 0.2);
        refused("Bates, boundary that is not constant", [&] { other.apply(Array(20, 1.0)); });
        refused("matrices that nobody wrote", [] { PlainOperator().toMatrixDecomp(); });
        refused("matrix that nobody wrote", [] { PlainOperator().toMatrix(); });

        FdmSquareRootFwdOp rootOp(ext::make_shared<FdmMesherComposite>(ext::make_shared<Uniform1dMesher>(0.01, 0.1, 5)),
                                  1.5, 0.05, 0.4, 0);
        refused("square root, index", [&] { rootOp.v(7); });
        refused("nine points", [&] { NinePointLinearOp(0, 1, variance).apply(Array(19)); });
        refused("three bands", [&] { TripleBandLinearOp(0, variance).apply(Array(19)); });
        refused("three bands, solve", [&] { TripleBandLinearOp(0, variance).solve_splitting(Array(19), 1.0, 1.0); });
        refused("three bands, multiply", [&] { TripleBandLinearOp(0, variance).multR(Array(19)); });
    }

    void meshers() {
        const Real none = Null<Real>();
        refused("mesher, end", [] { Concentrating1dMesher(1.0, 1.0, 10); });
        refused("mesher, point", [] { Concentrating1dMesher(0.0, 1.0, 10, std::pair<Real, Real>(1.5, 0.1)); });
        refused("mesher, density", [] { Concentrating1dMesher(0.0, 1.0, 10, std::pair<Real, Real>(0.5, -0.1)); });
        refused("mesher, density without point",
                [&] { Concentrating1dMesher(0.0, 1.0, 10, std::pair<Real, Real>(none, -0.1)); });
        refused("mesher, no density", [&] { Concentrating1dMesher(0.0, 1.0, 10, std::pair<Real, Real>(0.5, none)); });
        refused("mesher, no point",
                [&] { Concentrating1dMesher(0.0, 1.0, 10, std::pair<Real, Real>(none, none), true); });
    }

    void utilities() {
        const auto variance = mesher(0.01, 0.1);
        refused("boundary, wrong size", [&] {
            FdmTimeDepDirichletBoundary boundary(variance,
                                                 std::function<Array(Real)>([](Real) { return Array(3, 1.0); }), 0,
                                                 BoundaryCondition<FdmLinearOp>::Lower);
            boundary.setTime(0.5);
            Array a(20, 0.0);
            boundary.applyAfterApplying(a);
        });
        refused("boundary, no values", [&] {
            FdmTimeDepDirichletBoundary(variance, std::function<Real(Real)>(), 0,
                                        BoundaryCondition<FdmLinearOp>::Lower)
                .setTime(0.5);
        });
        refused("smile without level", [] {
            SmileSectionRNDCalculator(ext::make_shared<FlatSmileSection>(1.0, 0.2, Actual365Fixed())).invcdf(0.5, 1.0);
        });
        // a smile that has arbitrage: every strike below the forward has a probability above the asked one
        Matrix vols(3, 1);
        vols[0][0] = 5.0;
        vols[1][0] = 0.2;
        vols[2][0] = 0.2;
        const auto surface = ext::make_shared<BlackVarianceSurface>(
            today, NullCalendar(), std::vector<Date>(1, today + 365), std::vector<Real>{1.0e-6, 100.0, 1.0e6}, vols,
            Actual365Fixed());
        surface->enableExtrapolation();
        refused("no interval", [&] { GBSMRNDCalculator(process(surface)).invcdf(1.0e-3, 1.0); });
    }
}

int main() {
    Settings::instance().evaluationDate() = today;
    tridiagonalOperators();
    operators();
    meshers();
    utilities();
    out.write();
    return 0;
}
