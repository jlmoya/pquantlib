// migration-harness/cpp/probes/v143_ts_localbootstrap/probe.cpp
//
// LocalBootstrap (ql/termstructures/localbootstrap.hpp) on a
// PiecewiseYieldCurve<ForwardRate, ConvexMonotone, LocalBootstrap>, the
// combination the C++ test suite uses.
//
// Every case prints its deposits and swaps (rates in percent), the settings of
// the interpolation and of the bootstrap, and then the nodes of the curve and
// its discount factors and zero rates. "throws" replaces the results if C++
// throws, "constructor" telling whether it did so at once and "second" what the
// curve answers when it is asked again.
//
// The accuracy is null for the default, which is the one of the curve. The curves
// start at the evaluation date.
//
// There are curves without a stable solution: with a constraint that binds, a
// localisation of 4 or a first rate near zero in a positive interpolation, the
// last bit of one quote can decide what C++ finds and whether it gives up. The
// cases here are not of that kind.
//
// Emits JSON on stdout; redirect to references/v143/ts/localbootstrap.json.

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/math/interpolations/convexmonotoneinterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/localbootstrap.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/thirty360.hpp>

#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace QuantLib;

namespace {

    typedef PiecewiseYieldCurve<ForwardRate, ConvexMonotone, LocalBootstrap> Curve;

    struct Quoted {
        Integer n;
        Real rate; // in percent; null for a quote without a value
    };

    // months of the deposits, years of the swaps
    const std::vector<Quoted> deposits = {{1, 4.581}, {2, 4.573}, {3, 4.557}, {6, 4.496}, {9, 4.490}};
    const std::vector<Quoted> swaps = {{1, 4.54},  {2, 4.63},  {3, 4.75},  {4, 4.86},  {5, 4.99},
                                       {6, 5.11},  {7, 5.23},  {8, 5.33},  {9, 5.41},  {10, 5.47},
                                       {12, 5.60}, {15, 5.75}, {20, 5.89}, {25, 5.95}, {30, 5.96}};
    const std::vector<Quoted> steep = {{1, 0.40}, {2, 1.90}, {3, 1.10}, {5, 3.40}, {7, 2.60}, {10, 3.90}};
    const std::vector<Quoted> crossing = {{1, -0.45}, {2, -0.30}, {3, -0.12}, {5, 0.15}, {7, 0.40}, {10, 0.75}};
    const std::vector<Quoted> negative = {{1, -0.45}, {2, -0.50}, {3, -0.60}};
    const std::vector<Quoted> rising = {{1, 2.0}, {2, 2.2}, {3, 2.5}, {5, 2.9}, {7, 3.1}, {10, 3.2}};
    const std::vector<Quoted> low = {{1, 0.05}, {2, 0.04}, {3, 0.03}, {5, 0.02}, {7, 0.40}, {10, 0.75}};

    struct Case {
        std::string name;
        std::vector<Quoted> deposits, swaps;
        Size localisation;
        bool forcePositive;
        Real accuracy;
        Real quadraticity, monotonicity;
        bool forcePositiveInterpolation;
    };

    void print(const char* key, const std::vector<Quoted>& q) {
        std::cout << ", \"" << key << "\": [";
        for (Size i = 0; i < q.size(); ++i) {
            std::cout << (i == 0 ? "" : ", ") << "[" << q[i].n << ", ";
            if (q[i].rate == Null<Real>())
                std::cout << "null]";
            else
                std::cout << q[i].rate << "]";
        }
        std::cout << "]";
    }

    void print(const char* key, const std::vector<Real>& v) {
        std::cout << ", \"" << key << "\": [";
        for (Size i = 0; i < v.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << v[i];
        std::cout << "]";
    }

    Handle<Quote> quote(const Quoted& q) {
        return Handle<Quote>(
            ext::make_shared<SimpleQuote>(q.rate == Null<Real>() ? Null<Real>() : Real(q.rate / 100)));
    }

    void emit(const Case& c, const Date& today, bool& first) {
        std::cout << (first ? "" : ",") << "\n    {\"name\": \"" << c.name << "\"";
        first = false;
        print("deposits", c.deposits);
        print("swaps", c.swaps);
        std::cout << ", \"localisation\": " << c.localisation << ", \"force_positive\": "
                  << (c.forcePositive ? "true" : "false") << ", \"accuracy\": ";
        if (c.accuracy == Null<Real>())
            std::cout << "null";
        else
            std::cout << c.accuracy;
        std::cout << ", \"quadraticity\": " << c.quadraticity << ", \"monotonicity\": " << c.monotonicity
                  << ", \"force_positive_interpolation\": "
                  << (c.forcePositiveInterpolation ? "true" : "false") << ",\n     ";

        std::vector<ext::shared_ptr<RateHelper>> helpers;
        for (const auto& d : c.deposits)
            helpers.push_back(
                ext::make_shared<DepositRateHelper>(quote(d), ext::make_shared<Euribor>(d.n * Months)));
        const auto euribor6m = ext::make_shared<Euribor6M>();
        for (const auto& s : c.swaps)
            helpers.push_back(ext::make_shared<SwapRateHelper>(quote(s), s.n * Years, TARGET(), Annual,
                                                               Unadjusted, Thirty360(Thirty360::BondBasis),
                                                               euribor6m));
        ext::shared_ptr<Curve> curve;
        try {
            curve = ext::make_shared<Curve>(
                today, helpers, Actual360(),
                ConvexMonotone(c.quadraticity, c.monotonicity, c.forcePositiveInterpolation),
                Curve::bootstrap_type(c.localisation, c.forcePositive, c.accuracy));
            const std::vector<Time> times = curve->times();
            const std::vector<Real> data = curve->data();
            std::cout << "\"dates\": [";
            for (Size i = 0; i < curve->dates().size(); ++i)
                std::cout << (i == 0 ? "" : ", ") << curve->dates()[i].serialNumber();
            std::cout << "]";
            print("times", times);
            print("data", data);
            // the nodes, and three points between any two of them
            std::vector<Real> points, discounts, zeros;
            for (Size i = 1; i < times.size(); ++i)
                for (Size j = 1; j <= 4; ++j)
                    points.push_back(j == 4 ? times[i] :
                                              Time(times[i - 1] + (times[i] - times[i - 1]) * j / 4.0));
            for (Time t : points) {
                discounts.push_back(curve->discount(t));
                zeros.push_back(curve->zeroRate(t, Continuous));
            }
            points.push_back(times.back() + 2.5);
            discounts.push_back(curve->discount(points.back(), true));
            zeros.push_back(curve->zeroRate(points.back(), Continuous, Annual, true));
            print("points", points);
            print("discounts", discounts);
            print("zeros", zeros);
        } catch (const std::exception& e) {
            std::cout << "\"throws\": \"" << e.what() << "\", \"constructor\": "
                      << (curve ? "false" : "true");
            if (curve) {
                try {
                    const DiscountFactor discount = curve->discount(1.0);
                    std::cout << ", \"second\": " << discount;
                } catch (const std::exception& again) {
                    std::cout << ", \"second\": \"" << again.what() << "\"";
                }
            }
        }
        std::cout << "}";
    }
}

int main() {
    const Date today(15, January, 2024);
    Settings::instance().evaluationDate() = today;
    const Real null = Null<Real>();
    const std::vector<Quoted> none;

    const std::vector<Case> cases = {
        {"defaults", deposits, swaps, 2, true, null, 0.3, 0.7, true},
        {"localisation 1", deposits, swaps, 1, true, null, 0.3, 0.7, true},
        {"localisation 3", deposits, swaps, 3, true, null, 0.3, 0.7, true},
        {"no constraint", deposits, swaps, 2, false, null, 0.3, 0.7, true},
        {"accuracy 1e-6", deposits, swaps, 2, true, 1.0e-6, 0.3, 0.7, true},
        {"accuracy 1e-3", deposits, swaps, 2, true, 1.0e-3, 0.3, 0.7, true},
        {"quadratic only", deposits, swaps, 2, true, null, 1.0, 0.7, true},
        {"deposits only", deposits, none, 2, true, null, 0.3, 0.7, true},
        {"swaps only", none, swaps, 2, true, null, 0.3, 0.7, true},
        {"steep, no constraint", none, steep, 2, false, null, 0.3, 0.7, false},
        {"negative rates, no constraint", none, crossing, 2, false, null, 0.3, 0.7, false},
        {"negative rates, constraint", none, negative, 2, true, null, 0.3, 0.7, true},
        {"low rates, no constraint", none, low, 2, false, null, 0.3, 0.7, false},
        {"convex monotone only", none, rising, 2, false, null, 0.0, 1.0, false},
        {"monotonicity 0.2", none, rising, 2, true, null, 0.5, 0.2, true},
        {"three helpers", none, {{1, 2.0}, {2, 2.2}, {3, 2.5}}, 2, true, null, 0.3, 0.7, true},
        {"three helpers, unsorted", none, {{3, 2.5}, {1, 2.0}, {2, 2.2}}, 2, true, null, 0.3, 0.7, true},
        {"three helpers, localisation 3", none, {{1, 2.0}, {2, 2.2}, {3, 2.5}}, 3, true, null, 0.3, 0.7, true},
        {"one helper", none, {{1, 2.0}}, 1, true, null, 0.3, 0.7, true},
        {"no helper", none, none, 2, true, null, 0.3, 0.7, true},
        {"same pillar", none, {{1, 2.0}, {2, 2.2}, {2, 2.3}, {3, 2.5}}, 2, true, null, 0.3, 0.7, true},
        {"no quote", none, {{1, 2.0}, {2, null}, {3, 2.5}}, 2, true, null, 0.3, 0.7, true},
    };

    std::cout << std::setprecision(17) << "{\n  \"evaluation_date\": " << today.serialNumber()
              << ",\n  \"cases\": [";
    bool first = true;
    for (const auto& c : cases)
        emit(c, today, first);
    std::cout << "\n  ]\n}\n";
    return 0;
}
