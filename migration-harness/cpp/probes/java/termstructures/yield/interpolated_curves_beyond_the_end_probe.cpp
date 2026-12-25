// migration-harness/cpp/probes/termstructures/yield/interpolated_curves_beyond_the_end_probe.cpp
// The five interpolated yield curves before, at and beyond their last node: discount factors, zero rates and forward
// rates. Beyond the last node C++ keeps the last instantaneous forward rate.

#include <ql/version.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/termstructures/yield/discountcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/forwardcurve.hpp>
#include <ql/termstructures/yield/interpolatedsimplezerocurve.hpp>
#include <ql/termstructures/yield/spreaddiscountcurve.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015);
    const Actual365Fixed dayCounter;
    const std::vector<Real> discounts = {1.0, 0.99, 0.975, 0.94, 0.85, 0.66};
    const std::vector<Real> rates = {0.02, 0.021, 0.024, 0.029, 0.034, 0.042};

    std::vector<Date> dates() {
        std::vector<Date> result;
        for (const int days : {0, 180, 400, 800, 1800, 3650})
            result.push_back(today + days);
        return result;
    }

    void add(ReferenceWriter& out, const std::string& name, const YieldTermStructure& curve) {
        json rows = json::array();
        for (const Time t : {0.0, 0.3, 2.0, 7.5, 9.99999, 10.0, 10.00002, 10.5, 12.0, 20.0, 40.0}) {
            rows.push_back({{"t", t},
                            {"discount", curve.discount(t, true)},
                            {"zero", curve.zeroRate(t, Continuous, Annual, true).rate()},
                            {"instantaneous", curve.forwardRate(t, t, Continuous, Annual, true).rate()},
                            {"forward", curve.forwardRate(t, t + 0.5, Continuous, Annual, true).rate()}});
        }
        const Date last = today + 3650;
        rows.push_back({{"atLastDate", curve.forwardRate(last, last, dayCounter, Continuous, Annual, true).rate()}});
        out.addCase(name, json::object(), rows);
    }

    template <class I>
    void curves(ReferenceWriter& out, const std::string& name, const I& interpolator) {
        const Handle<YieldTermStructure> base(ext::make_shared<FlatForward>(today, 0.015, dayCounter));
        add(out, "discount_" + name, InterpolatedDiscountCurve<I>(dates(), discounts, dayCounter, interpolator));
        add(out, "zero_" + name, InterpolatedZeroCurve<I>(dates(), rates, dayCounter, interpolator));
        add(out, "forward_" + name, InterpolatedForwardCurve<I>(dates(), rates, dayCounter, interpolator));
        add(out, "simple_" + name,
            InterpolatedSimpleZeroCurve<I>(dates(), rates, dayCounter, Calendar(), {}, {}, interpolator));
        base->enableExtrapolation();
        add(out, "spread_" + name, InterpolatedSpreadDiscountCurve<I>(base, dates(), discounts, interpolator));
    }
}

int main() {
    ReferenceWriter out("termstructures/yield/interpolated_curves_beyond_the_end", QL_VERSION,
                        "interpolated_curves_beyond_the_end_probe");
    curves(out, "linear", Linear());
    curves(out, "cubic", Cubic());
    // the others have no derivative or no primitive for some of the curves
    add(out, "discount_loglinear", InterpolatedDiscountCurve<LogLinear>(dates(), discounts, dayCounter));
    add(out, "discount_logcubic", InterpolatedDiscountCurve<MonotonicLogCubic>(dates(), discounts, dayCounter));
    add(out, "forward_flat", InterpolatedForwardCurve<BackwardFlat>(dates(), rates, dayCounter));
    out.write();
    return 0;
}
