// migration-harness/cpp/probes/java/processes/stochastic_process_array_probe.cpp
// Steps, covariance and correlation of five correlated Black-Scholes processes: how the products are added shows in the last digit.

#include "../common.hpp"
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/stochasticprocessarray.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using jqml_harness::json;

namespace {

    json rows(const Matrix& m) {
        json out = json::array();
        for (Size i = 0; i < m.rows(); ++i)
            out.push_back(std::vector<Real>(m.row_begin(i), m.row_end(i)));
        return out;
    }

}

int main() {
    jqml_harness::ReferenceWriter out("processes/stochastic/process/array", QL_VERSION, "stochastic_process_array_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const std::vector<Real> spots{100.0, 87.5, 110.25, 93.1, 101.7}, q{0.01, 0.05, 0.04, 0.03, 0.0},
        vols{0.30, 0.35, 0.25, 0.20, 0.17};
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.05, dc));
    std::vector<ext::shared_ptr<StochasticProcess1D>> processes;
    for (Size i = 0; i < spots.size(); ++i)
        processes.push_back(ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(spots[i])),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, q[i], dc)), r,
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), vols[i], dc))));
    const std::vector<std::vector<Real>> rho{{1.0, 0.5, 0.3, 0.1, -0.2},
                                             {0.5, 1.0, 0.2, 0.4, 0.15},
                                             {0.3, 0.2, 1.0, 0.6, 0.35},
                                             {0.1, 0.4, 0.6, 1.0, 0.05},
                                             {-0.2, 0.15, 0.35, 0.05, 1.0}};
    Matrix correlation(5, 5);
    for (Size i = 0; i < 5; ++i)
        for (Size j = 0; j < 5; ++j)
            correlation[i][j] = rho[i][j];
    const StochasticProcessArray array(processes, correlation);

    const std::vector<Time> grid{0.0, 0.25, 0.4, 1.0, 1.75};
    const std::vector<std::vector<Real>> dw{{0.31, -1.27, 0.55, 2.13, -0.08},
                                            {-0.77, 0.12, 1.41, -0.63, 0.94},
                                            {1.99, 0.35, -0.21, -1.08, 0.47},
                                            {-0.14, -2.45, 0.66, 0.29, 1.73}};
    json states = json::array();
    Array x = array.initialValues();
    for (Size i = 0; i < dw.size(); ++i) {
        x = array.evolve(grid[i], x, grid[i + 1] - grid[i], Array(dw[i].begin(), dw[i].end()));
        states.push_back(std::vector<Real>(x.begin(), x.end()));
    }
    out.addCase("five assets",
                {{"spots", spots}, {"q", q}, {"r", 0.05}, {"vols", vols}, {"correlation", rho}, {"grid", grid}, {"dw", dw}},
                {{"evolve", states},
                 {"covariance", rows(array.covariance(0.25, array.initialValues(), 0.5))},
                 {"correlation", rows(array.correlation())}});
    out.write();
    return 0;
}
