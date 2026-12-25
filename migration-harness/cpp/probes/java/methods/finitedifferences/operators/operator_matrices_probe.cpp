// migration-harness/cpp/probes/java/methods/finitedifferences/operators/operator_matrices_probe.cpp
// Matrices of composite operators, part by part, and what they refuse.

#include <ql/version.hpp>
#include <ql/experimental/finitedifferences/fdmdupire1dop.hpp>
#include <ql/experimental/finitedifferences/fdmextendedornsteinuhlenbeckop.hpp>
#include <ql/experimental/finitedifferences/fdmextoujumpop.hpp>
#include <ql/experimental/finitedifferences/fdmklugeextouop.hpp>
#include <ql/experimental/finitedifferences/fdmzabrop.hpp>
#include <ql/experimental/finitedifferences/glued1dmesher.hpp>
#include <ql/experimental/processes/extendedornsteinuhlenbeckprocess.hpp>
#include <ql/experimental/processes/extouwithjumpsprocess.hpp>
#include <ql/experimental/processes/klugeextouprocess.hpp>
#include <ql/math/matrixutilities/sparsematrix.hpp>
#include <ql/methods/finitedifferences/meshers/fdmmeshercomposite.hpp>
#include <ql/methods/finitedifferences/meshers/uniform1dmesher.hpp>
#include <ql/methods/finitedifferences/operators/fdm2dblackscholesop.hpp>
#include <ql/methods/finitedifferences/operators/fdmblackscholesop.hpp>
#include <ql/methods/finitedifferences/operators/fdmlinearoplayout.hpp>
#include <ql/methods/finitedifferences/operators/fdmornsteinuhlenbeckop.hpp>
#include <ql/methods/finitedifferences/utilities/fdmdirichletboundary.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/ornsteinuhlenbeckprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../../common.hpp"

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

    json rows(const SparseMatrix& m) {
        json result = json::array();
        for (Size i = 0; i < m.size1(); ++i) {
            json row = json::array();
            for (Size j = 0; j < m.size2(); ++j)
                row.push_back(Real(m(i, j)));
            result.push_back(row);
        }
        return result;
    }

    ext::shared_ptr<FdmMesher> mesher(const std::vector<ext::shared_ptr<Fdm1dMesher>>& m) { return ext::make_shared<FdmMesherComposite>(m); }

    ext::shared_ptr<Fdm1dMesher> uniform(Real a, Real b, Size n) { return ext::make_shared<Uniform1dMesher>(a, b, n); }

    // An operator that leaves the matrices to its base.
    class NoMatrix : public FdmLinearOpComposite {
      public:
        Size size() const override { return 1; }
        void setTime(Time, Time) override {}
        Array apply(const Array& r) const override { return r; }
        Array apply_mixed(const Array& r) const override { return r; }
        Array apply_direction(Size, const Array& r) const override { return r; }
        Array solve_splitting(Size, const Array& r, Real) const override { return r; }
        Array preconditioner(const Array& r, Real) const override { return r; }
    };
}

int main() {
    ReferenceWriter out("methods/finitedifferences/operators/operator_matrices", QL_VERSION, "operator_matrices_probe");
    const Date today(16, September, 2015);
    const ext::shared_ptr<YieldTermStructure> r = ext::make_shared<FlatForward>(today, 0.05, Actual365Fixed()),
                                              q = ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed());
    const auto process = [&](Real spot, Real vol) {
        return ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(spot)), Handle<YieldTermStructure>(q), Handle<YieldTermStructure>(r),
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), vol, Actual365Fixed())));
    };
    const auto ou = [](Real speed, Real vol) { return ext::make_shared<ExtendedOrnsteinUhlenbeckProcess>(speed, vol, 0.0, [](Real t) { return 0.1 * t; }); };
    const auto kluge = ext::make_shared<ExtOUWithJumpsProcess>(ou(1.0, 0.3), 0.0, 4.0, 2.0, 4.0);
    const auto both = ext::make_shared<KlugeExtOUProcess>(0.4, kluge, ou(0.5, 0.25));

    const auto one = mesher({uniform(4.0, 5.0, 5)}), prices = mesher({uniform(4.0, 5.0, 4), uniform(3.0, 5.0, 3)}),
               zabr = mesher({uniform(0.01, 0.05, 4), uniform(0.1, 0.4, 3)}), jumps = mesher({uniform(-1.0, 1.0, 4), uniform(0.0, 1.5, 4)}),
               three = mesher({uniform(-1.0, 1.0, 3), uniform(0.0, 1.0, 3), uniform(-0.5, 1.0, 3)});
    Array localVol(5);
    for (Size i = 0; i < 5; ++i)
        localVol[i] = 0.1 + 0.05 * i;

    const std::vector<std::pair<std::string, ext::shared_ptr<FdmLinearOpComposite>>> operators = {
        {"Black-Scholes", ext::make_shared<FdmBlackScholesOp>(one, process(100.0, 0.2), 100.0)},
        {"Ornstein-Uhlenbeck", ext::make_shared<FdmOrnsteinUhlenbeckOp>(jumps, ext::make_shared<OrnsteinUhlenbeckProcess>(0.8, 0.3, 0.1, 0.2), r, 1)},
        {"two assets", ext::make_shared<Fdm2dBlackScholesOp>(prices, process(100.0, 0.2), process(50.0, 0.3), 0.5, 1.0)},
        {"Dupire", ext::make_shared<FdmDupire1dOp>(one, localVol)},
        {"ZABR", ext::make_shared<FdmZabrOp>(zabr, 0.7, 0.4, -0.3, 0.8)},
        {"extended Ornstein-Uhlenbeck", ext::make_shared<FdmExtendedOrnsteinUhlenbeckOp>(one, ou(1.0, 0.3), r, FdmBoundaryConditionSet())},
        {"jumps", ext::make_shared<FdmExtOUJumpOp>(jumps, kluge, r, FdmBoundaryConditionSet(), 8)},
        {"Kluge", ext::make_shared<FdmKlugeExtOUOp>(three, both, r, FdmBoundaryConditionSet(), 8)}};
    for (const auto& [name, op] : operators) {
        op->setTime(0.25, 0.5);
        json parts = json::array();
        for (const auto& m : op->toMatrixDecomp())
            parts.push_back(rows(m));
        out.addCase(name, json::object(), {{"parts", parts}, {"sum", rows(op->toMatrix())}});
    }

    FdmBoundaryConditionSet boundary;
    boundary.push_back(ext::make_shared<FdmDirichletBoundary>(jumps, 0.0, 0, FdmDirichletBoundary::Upper));
    SparseMatrix wide(2, 3, 2);
    wide(0, 1) = 2.0;
    wide(1, 2) = 3.0;
    json product = json::array();
    for (Real x : prod(wide, Array(3, 1.0)))
        product.push_back(x);
    out.addCase("messages", json::object(),
                {{"no matrix", message([] { NoMatrix().toMatrix(); })},
                 {"boundary", message([&] { FdmExtOUJumpOp(jumps, kluge, r, boundary, 8).toMatrix(); })},
                 {"product", message([&] { prod(wide, Array(2, 1.0)); })},
                 {"glued", message([] { Glued1dMesher(Uniform1dMesher(0.0, 1.5, 4), Uniform1dMesher(1.25, 2.0, 4)); })},
                 {"wide", product}});
    out.write();
    return 0;
}
