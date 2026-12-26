#include <ql/version.hpp>
#include <ql/cashflows/conundrumpricer.hpp>
#include <ql/experimental/math/gaussiancopulapolicy.hpp>
#include <ql/experimental/math/levyflightdistribution.hpp>
#include <ql/experimental/math/tcopulapolicy.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/methods/finitedifferences/meshers/fdmmeshercomposite.hpp>
#include <ql/methods/finitedifferences/meshers/uniform1dmesher.hpp>
#include <ql/methods/finitedifferences/operators/firstderivativeop.hpp>
#include <ql/methods/finitedifferences/operators/secondordermixedderivativeop.hpp>
#include <ql/methods/finitedifferences/tridiagonaloperator.hpp>
#include <ql/quotes/simplequote.hpp>
#include <random>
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

    FdmLinearOpIterator i({3,4}, {2,1}, 5), j({5,3}, {1,2}, 11);
    i.swap(j);
    out.addCase("iterators", json::object(), json{i.index(), i.coordinates(), j.index(), j.coordinates()});

    TridiagonalOperator small(Array{1., 2.}, Array{3., 4., 5.}, Array{6., 7.});
    TridiagonalOperator large = TridiagonalOperator::identity(4);
    small.swap(large);
    const auto v = small.applyTo(Array{2., 3., 4., 5.});
    const auto w = large.applyTo(Array{6., 7., 8.});
    out.addCase("tridiagonal", json::object(), json{std::vector<Real>(v.begin(), v.end()),
                                                    std::vector<Real>(w.begin(), w.end())});

    const std::vector<std::vector<Real>> weights{{0.3}};
    GaussianCopulaPolicy gaussian(weights);
    TCopulaPolicy student(weights, {{5, 7}});
    out.addCase("copulas", json::object(), json{gaussian.getInitTraits(), student.getInitTraits().tOrders});

    std::mt19937 rng(42);
    LevyFlightDistribution dist(1.5, 2.5);
    const auto initial = dist.param();
    dist.param({3.0, 4.5});
    const Real draw = dist(rng, initial);
    dist.reset();
    out.addCase("levy", json::object(), json{draw, dist(rng), dist.param().xm(), dist.param().alpha(), dist.max()});

    struct Watch : Observer {
        std::vector<bool> states;
        void update() override { states.push_back(ObservableSettings::instance().runningDeferredUpdates()); }
    } watch;
    auto quote = ext::make_shared<SimpleQuote>(1.0);
    watch.registerWith(quote);
    watch.deepUpdate();
    ObservableSettings::instance().disableUpdates(true);
    quote->setValue(2.0);
    ObservableSettings::instance().enableUpdates();
    quote->setValue(3.0);
    out.addCase("updates", json::object(), watch.states);
    out.write();
}
