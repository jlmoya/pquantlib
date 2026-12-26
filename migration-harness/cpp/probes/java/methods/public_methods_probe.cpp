#include <ql/version.hpp>
#include <ql/cashflows/conundrumpricer.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/methods/finitedifferences/meshers/fdmmeshercomposite.hpp>
#include <ql/methods/finitedifferences/meshers/uniform1dmesher.hpp>
#include <ql/methods/finitedifferences/operators/firstderivativeop.hpp>
#include <ql/methods/finitedifferences/operators/secondordermixedderivativeop.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolsurface.hpp>
#include <ql/termstructures/volatility/optionlet/optionletstripper1.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/methods/public/methods", QL_VERSION, "public_methods_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    auto axis = [](Size n) { return ext::make_shared<Uniform1dMesher>(0.0, n - 1.0, n); };
    auto a = ext::make_shared<FdmMesherComposite>(axis(3), axis(4));
    auto b = ext::make_shared<FdmMesherComposite>(axis(5), axis(3));
    FirstDerivativeOp x(0, a), y(1, b);
    SecondOrderMixedDerivativeOp xy(0, 1, a), yx(1, 0, b);
    x.swap(y);
    xy.swap(yx);
    auto record = [&](const std::string& name, const TripleBandLinearOp& first,
                      const NinePointLinearOp& mixed, Size n) {
        Array v(n);
        for (Size i = 0; i < n; ++i)
            v[i] = Real(i * i);
        auto values = [](const Array& r) { return std::vector<Real>(r.begin(), r.end()); };
        out.addCase(name, n, json{{"first", values(first.apply(v))},
                                   {"solve", values(first.solve_splitting(v, 0.125))},
                                   {"mixed", values(mixed.apply(v))}});
    };
    record("left", x, xy, 15);
    record("right", y, yx, 12);

    auto curve = ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed());
    auto index = ext::make_shared<Euribor3M>(Handle<YieldTermStructure>(curve));
    auto surface = ext::make_shared<CapFloorTermVolSurface>(
        today, TARGET(), ModifiedFollowing, std::vector<Period>{1*Years, 2*Years, 3*Years, 5*Years},
        std::vector<Rate>{0.02, 0.04, 0.06}, Matrix(4, 3, 0.18), Actual365Fixed());
    OptionletStripper1 stripper(surface, index);
    // This matrix is allocated but never populated. Only its dimensions are defined.
    const auto& vols = stripper.capletVols();
    out.addCase("caplet matrix", json::object(), json{vols.rows(), vols.columns()});

    NumericHaganPricer pricer({}, GFunctionFactory::Standard, Handle<Quote>(ext::make_shared<SimpleQuote>(0.01)));
    NumericHaganPricer::ConundrumIntegrand f({}, curve, {}, today, today+365, 1.0, 0.03, 0.02, Option::Call);
    out.addCase("refinement", 0.125, pricer.refineIntegration(0.125, f));
    out.write();
}
