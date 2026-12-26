// migration-harness/cpp/probes/java/termstructures/volatility/equityfx/set_interpolation_probe.cpp
// setInterpolation of ExtendedBlackVarianceCurve, ExtendedBlackVarianceSurface and FixedLocalVolSurface: values and the
// number of notifications with the default, with another interpolation, after a quote has changed, and with the default again.

#include "../../../common.hpp"
#include <ql/experimental/volatility/extendedblackvariancecurve.hpp>
#include <ql/experimental/volatility/extendedblackvariancesurface.hpp>
#include <ql/math/interpolations/bicubicsplineinterpolation.hpp>
#include <ql/math/interpolations/bilinearinterpolation.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/fixedlocalvolsurface.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using jqml_harness::json;

namespace {
    struct Counter : public Observer {
        int notified = 0;
        void update() override { ++notified; }
        int take() {
            const int n = notified;
            notified = 0;
            return n;
        }
    };
}

int main() {
    jqml_harness::ReferenceWriter out("termstructures/volatility/equityfx/set/interpolation", QL_VERSION, "set_interpolation_probe");
    const Date today(16, September, 2015);
    const DayCounter dc = Actual365Fixed();
    const std::vector<Date> dates{today + 90, today + 365, today + 730, today + 1500};

    {
        std::vector<ext::shared_ptr<SimpleQuote>> quotes;
        std::vector<Handle<Quote>> handles;
        for (Real v : {0.30, 0.26, 0.24, 0.23}) {
            quotes.push_back(ext::make_shared<SimpleQuote>(v));
            handles.emplace_back(quotes.back());
        }
        const auto curve = ext::make_shared<ExtendedBlackVarianceCurve>(today, dates, handles, dc);
        Counter counter;
        counter.registerWith(curve);
        const auto state = [&] {
            const int n = counter.take();
            std::vector<Real> v;
            for (Time t : {0.1, 0.5, 1.7, 3.0, 5.0})
                v.push_back(curve->blackVariance(t, 100.0, true));
            return json{{"notified", n}, {"values", v}};
        };
        json expected = {{"default", state()}};
        curve->setInterpolation<Cubic>();
        expected["other"] = state();
        quotes[1]->setValue(0.27);
        expected["quote"] = state();
        curve->setInterpolation(Cubic(CubicInterpolation::Spline, true));
        expected["with arguments"] = state();
        curve->setInterpolation<Linear>();
        expected["default again"] = state();
        out.addCase("extended variance curve", json::object(), expected);
    }
    const std::vector<Real> strikes{80.0, 95.0, 110.0, 130.0};
    const std::vector<std::vector<Real>> vols{{0.36, 0.33, 0.31, 0.29}, {0.30, 0.28, 0.27, 0.26}, {0.27, 0.26, 0.25, 0.25}, {0.28, 0.27, 0.26, 0.25}};
    const std::vector<std::vector<Real>> points{{0.1, 85.0}, {0.5, 100.0}, {1.0, 120.0}, {1.7, 70.0}, {3.0, 140.0}, {5.0, 100.0}};
    {
        std::vector<ext::shared_ptr<SimpleQuote>> quotes;
        std::vector<Handle<Quote>> handles;
        for (const auto& row : vols)
            for (Real v : row) {
                quotes.push_back(ext::make_shared<SimpleQuote>(v));
                handles.emplace_back(quotes.back());
            }
        const auto surface = ext::make_shared<ExtendedBlackVarianceSurface>(today, TARGET(), dates, strikes, handles, dc);
        Counter counter;
        counter.registerWith(surface);
        const auto state = [&] {
            const int n = counter.take();
            std::vector<Real> v;
            for (const auto& p : points)
                v.push_back(surface->blackVariance(p[0], p[1], true));
            return json{{"notified", n}, {"values", v}};
        };
        json expected = {{"default", state()}};
        surface->setInterpolation<Bicubic>();
        expected["other"] = state();
        quotes[5]->setValue(0.29);
        expected["quote"] = state();
        surface->setInterpolation<Bilinear>();
        expected["default again"] = state();
        out.addCase("extended variance surface", json::object(), expected);
    }
    {
        const auto matrix = ext::make_shared<Matrix>(4, 4);
        for (Size i = 0; i < 4; ++i)
            for (Size j = 0; j < 4; ++j)
                (*matrix)[i][j] = vols[i][j];
        const auto surface = ext::make_shared<FixedLocalVolSurface>(today, dates, strikes, matrix, dc);
        Counter counter;
        counter.registerWith(surface);
        const auto state = [&] {
            const int n = counter.take();
            std::vector<Real> v;
            for (const auto& p : points)
                v.push_back(surface->localVol(p[0], p[1], true));
            return json{{"notified", n}, {"values", v}};
        };
        json expected = {{"default", state()}};
        surface->setInterpolation<Cubic>();
        expected["other"] = state();
        surface->setInterpolation(Cubic(CubicInterpolation::Spline, true));
        expected["with arguments"] = state();
        surface->setInterpolation<Linear>();
        expected["default again"] = state();
        out.addCase("fixed local volatility surface", json::object(), expected);
    }
    out.write();
    return 0;
}
