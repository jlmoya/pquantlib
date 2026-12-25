// migration-harness/cpp/probes/v143_experimental_clvmodels/probe.cpp
//
// The collocating local volatility models of ql/experimental/models
// (NormalCLVModel, SquareRootCLVModel) for several orders and for collocation
// points spread by a largest or smallest probability, and the GBSMRNDCalculator
// (ql/methods/finitedifferences/utilities) they map the kernel with, also where
// it fails, and the ends of the inverse normal distribution.
//
// The market is a Black variance surface with a skew that ends after three years.
// g of the square-root model is not asked for times after the last maturity: C++
// reads past the end of its map there before it checks.
//
// Emits JSON on stdout; redirect to references/v143/experimental/clvmodels.json.

#include <ql/experimental/models/normalclvmodel.hpp>
#include <ql/experimental/models/squarerootclvmodel.hpp>
#include <ql/math/distributions/normaldistribution.hpp>
#include <ql/math/matrix.hpp>
#include <ql/methods/finitedifferences/utilities/gbsmrndcalculator.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/ornsteinuhlenbeckprocess.hpp>
#include <ql/processes/squarerootprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancesurface.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace QuantLib;

namespace {

    const Date today(15, January, 2024);

    std::string number(Real x) {
        if (std::isnan(x))
            return "NaN";
        if (std::isinf(x))
            return x > 0 ? "Infinity" : "-Infinity";
        std::ostringstream s;
        s << std::setprecision(17) << x;
        return s.str();
    }

    template <class Values>
    std::string list(const Values& values) {
        std::string s = "[";
        for (Size i = 0; i < values.size(); ++i)
            s += (i == 0 ? "" : ", ") + number(values[i]);
        return s + "]";
    }

    // a number, or the message of the exception
    std::string result(const std::function<Real()>& f) {
        try {
            return number(f());
        } catch (std::exception& e) {
            return "\"" + std::string(e.what()) + "\"";
        }
    }

    ext::shared_ptr<GeneralizedBlackScholesProcess> process(bool extrapolate) {
        const DayCounter dc = Actual365Fixed();
        const std::vector<Date> dates = {today + 6 * Months, today + 1 * Years, today + 3 * Years};
        const std::vector<Real> strikes = {40.0, 80.0, 100.0, 120.0, 200.0};
        Matrix vols(strikes.size(), dates.size());
        for (Size i = 0; i < strikes.size(); ++i)
            for (Size j = 0; j < dates.size(); ++j)
                vols[i][j] = 0.25 - 0.0006 * (strikes[i] - 100.0) + 0.01 * j;
        const auto surface = ext::make_shared<BlackVarianceSurface>(
            today, NullCalendar(), dates, strikes, vols, dc, BlackVarianceSurface::ConstantExtrapolation,
            BlackVarianceSurface::ConstantExtrapolation);
        if (extrapolate)
            surface->enableExtrapolation();
        return ext::make_shared<GeneralizedBlackScholesProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.02, dc)),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.05, dc)),
            Handle<BlackVolTermStructure>(surface));
    }

    struct Case {
        std::string name;
        Size order;
        Real pMax, pMin;
    };

    // for each maturity the collocation points, then g at times and states
    template <class Model>
    void emit(const Model& model, const Case& c, const std::vector<Date>& maturities,
              const std::vector<Time>& times, const std::vector<Real>& states) {
        std::cout << "\n    {\"name\": \"" << c.name << "\", \"order\": " << c.order << ", \"p_max\": "
                  << (c.pMax == Null<Real>() ? "null" : number(c.pMax)) << ", \"p_min\": "
                  << (c.pMin == Null<Real>() ? "null" : number(c.pMin)) << ",\n     \"x\": [";
        for (Size i = 0; i < maturities.size(); ++i)
            std::cout << (i == 0 ? "" : ",\n           ") << list(model.collocationPointsX(maturities[i]));
        std::cout << "],\n     \"y\": [";
        for (Size i = 0; i < maturities.size(); ++i)
            std::cout << (i == 0 ? "" : ",\n           ") << list(model.collocationPointsY(maturities[i]));
        std::cout << "],\n     \"g\": [";
        const auto g = model.g();
        for (Size i = 0; i < times.size(); ++i)
            for (Size j = 0; j < states.size(); ++j)
                std::cout << (i + j == 0 ? "" : ", ") << "[" << number(times[i]) << ", " << number(states[j]) << ", "
                          << result([&] { return g(times[i], states[j]); }) << "]";
        std::cout << "]}";
    }
}

int main() {
    Settings::instance().evaluationDate() = today;
    const Real none = Null<Real>();
    const std::vector<Date> maturities = {today + 6 * Months, today + 1 * Years, today + 2 * Years};
    const auto market = process(true);

    std::cout << std::setprecision(17) << "{\n  \"reference_date\": " << today.serialNumber()
              << ",\n  \"maturities\": [" << maturities[0].serialNumber() << ", " << maturities[1].serialNumber()
              << ", " << maturities[2].serialNumber() << "],\n  \"normal\": [";
    bool first = true;
    const std::vector<Case> normal = {{"two points", 2, none, none},
                                      {"five points", 5, none, none},
                                      {"eight points", 8, none, none},
                                      {"thirteen points", 13, none, none}, {"largest probability", 5, 0.99, none},
                                      {"smallest probability", 6, none, 0.01}, {"both probabilities", 5, 0.98, 0.1}};
    for (const auto& c : normal) {
        std::cout << (first ? "" : ",");
        first = false;
        const auto kernel = ext::make_shared<OrnsteinUhlenbeckProcess>(0.5, 0.2, 0.1, 0.0);
        emit(NormalCLVModel(market, kernel, maturities, c.order, c.pMax, c.pMin), c, maturities,
             {0.25, 0.75, 1.5, 2.5}, {-0.2, 0.05, 0.3});
    }
    std::cout << "],\n  \"square_root\": [";
    first = true;
    const std::vector<Case> squareRoot = {{"two points", 2, none, none},
                                          {"five points", 5, none, none},
                                          {"eight points", 8, none, none},
                                          {"largest probability", 6, 0.99, none},
                                          {"smallest probability", 6, none, 0.01},
                                          {"both probabilities", 6, 0.995, 0.005}};
    for (const auto& c : squareRoot) {
        std::cout << (first ? "" : ",");
        first = false;
        const auto kernel = ext::make_shared<SquareRootProcess>(0.09, 1.0, 0.2, 0.09);
        emit(SquareRootCLVModel(market, kernel, maturities, c.order, c.pMax, c.pMin), c, maturities,
             {0.25, 0.75, 1.5}, {2.0, 6.0, 15.0});
    }

    // [t, k, pdf, cdf] and [t, q, invcdf], with and without a surface that extrapolates
    std::cout << "],\n  \"calculator\": [";
    for (const bool extrapolate : {true, false}) {
        const GBSMRNDCalculator calculator(process(extrapolate));
        std::cout << (extrapolate ? "" : ",") << "\n    {\"extrapolate\": " << (extrapolate ? "true" : "false")
                  << ",\n     \"densities\": [";
        first = true;
        for (const Time t : {0.25, 1.0, 2.7, 4.0})
            for (const Real k : {40.02, 90.0, 100.0, 130.0, 199.9, 230.0}) {
                std::cout << (first ? "" : ",\n                   ") << "[" << t << ", " << k << ", "
                          << result([&] { return calculator.pdf(k, t); }) << ", "
                          << result([&] { return calculator.cdf(k, t); }) << "]";
                first = false;
            }
        std::cout << "],\n     \"quantiles\": [";
        first = true;
        for (const Time t : {0.25, 1.0, 2.7, 4.0})
            for (const Real q : {0.0, 0.05, 0.3, 0.5, 0.8, 0.97, 1.0}) {
                std::cout << (first ? "" : ",\n                   ") << "[" << t << ", " << q << ", "
                          << result([&] { return calculator.invcdf(q, t); }) << "]";
                first = false;
            }
        std::cout << "]}";
    }

    // the ends of the domain of the inverse normal that finds the first guess
    std::cout << "],\n  \"inverse_normal\": [";
    first = true;
    for (const Real x : {0.0, 1.0e-17, -1.0e-17, -1.0e-15, 1.0e-300, 1.0 - 1.0e-16, 1.0, 1.0 + 5.0e-15, 1.0 + 1.0e-13,
                         1.5}) {
        std::cout << (first ? "" : ", ") << "[" << x << ", " << result([&] { return InverseCumulativeNormal()(x); })
                  << "]";
        first = false;
    }
    std::cout << "]\n}\n";
    return 0;
}
