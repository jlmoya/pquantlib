// migration-harness/cpp/probes/termstructures/volatility/cms_market_probe.cpp
// CmsMarket and the three ways of CmsMarketCalibration to move the betas of a SABR cube, with and without mean
// reversion. An optimizer that only visits given points shows the objective functions without the noise of a fit.

#include <ql/version.hpp>
#include <ql/cashflows/conundrumpricer.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/math/optimization/problem.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/cmsmarket.hpp>
#include <ql/termstructures/volatility/swaption/cmsmarketcalibration.hpp>
#include <ql/termstructures/volatility/swaption/sabrswaptionvolatilitycube.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionvolmatrix.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015);

    json table(const Matrix& m) {
        json rows = json::array();
        for (Size i = 0; i < m.rows(); ++i)
            rows.push_back(std::vector<Real>(m.row_begin(i), m.row_end(i)));
        return rows;
    }

    json list(const Array& a) { return std::vector<Real>(a.begin(), a.end()); }

    Handle<YieldTermStructure> curve(Spread spread) {
        std::vector<Rate> rates{0.020, 0.023, 0.027, 0.031, 0.034, 0.036};
        for (Rate& r : rates)
            r += spread;
        return Handle<YieldTermStructure>(ext::make_shared<ZeroCurve>(
            std::vector<Date>{today, Date(16, September, 2016), Date(17, September, 2018), Date(16, September, 2021),
                              Date(16, September, 2025), Date(16, September, 2041)},
            rates, Actual365Fixed()));
    }

    Handle<Quote> quote(Real x) { return Handle<Quote>(ext::make_shared<SimpleQuote>(x)); }

    // Visits the guess and points around it, and stays at the last one.
    struct Visits : OptimizationMethod {
        json visited = json::array();
        EndCriteria::Type minimize(Problem& P, const EndCriteria&) override {
            Array x = P.currentValue();
            for (int step = 0; step < 3; ++step) {
                const Real value = P.value(x);
                visited.push_back({{"x", list(x)}, {"value", value}, {"values", list(P.values(x))}});
                P.setCurrentValue(x);
                for (Size i = 0; i < x.size(); ++i)
                    x[i] += 0.01 * Real(i + 1);
            }
            return EndCriteria::StationaryPoint;
        }
    };

    // a pricer that does not know mean reversion
    struct Plain : CmsCouponPricer {
        Real swapletPrice() const override { return 0.0; }
        Rate swapletRate() const override { return 0.0; }
        Real capletPrice(Rate) const override { return 0.0; }
        Rate capletRate(Rate) const override { return 0.0; }
        Real floorletPrice(Rate) const override { return 0.0; }
        Rate floorletRate(Rate) const override { return 0.0; }
        void initialize(const FloatingRateCoupon&) override {}
    };

    struct Setup {
        std::vector<Period> swapTenors, swapLengths;
        ext::shared_ptr<SimpleQuote> firstBid = ext::make_shared<SimpleQuote>();
        std::vector<ext::shared_ptr<CmsCouponPricer>> pricers;
        ext::shared_ptr<CmsMarket> market;
        Handle<SwaptionVolatilityStructure> cube;
        Matrix weights;

        explicit Setup(std::vector<Period> tenors = {2 * Years, 5 * Years},
                       std::vector<Period> lengths = {1 * Years, 2 * Years, 3 * Years}, bool atmCalibrated = false,
                       const std::vector<Real>& mids = {})
        : swapTenors(std::move(tenors)), swapLengths(std::move(lengths)), weights(swapLengths.size(), swapTenors.size()) {
            Settings::instance().evaluationDate() = today;
            const Handle<YieldTermStructure> forwarding = curve(0.0), discounting = curve(-0.004);
            const Handle<SwaptionVolatilityStructure> constant(ext::make_shared<ConstantSwaptionVolatility>(
                0, TARGET(), Following, quote(0.3), Actual365Fixed()));
            std::vector<ext::shared_ptr<SwapIndex>> indexes;
            for (const Period& p : swapTenors) {
                indexes.push_back(ext::make_shared<EuriborSwapIsdaFixA>(p, forwarding));
                pricers.push_back(ext::make_shared<AnalyticHaganPricer>(constant, GFunctionFactory::NonParallelShifts,
                                                                        quote(0.01)));
            }
            std::vector<std::vector<Handle<Quote>>> spreads;
            for (Size i = 0; i < swapLengths.size(); ++i) {
                spreads.emplace_back();
                for (Size j = 0; j < swapTenors.size(); ++j) {
                    const Real bid = mids.empty() ? 0.0010 + 0.0008 * Real(j) + 0.0003 * Real(i) :
                                                    mids[i * swapTenors.size() + j] - 0.0001;
                    if (i + j == 0)
                        firstBid->setValue(bid);
                    spreads.back().push_back(i + j == 0 ? Handle<Quote>(firstBid) : quote(bid));
                    spreads.back().push_back(quote(bid + 0.0002 + 0.0001 * Real(i * j)));
                    weights[i][j] = 1.0 + 0.5 * Real(i) + 0.25 * Real(j);
                }
            }
            market = ext::make_shared<CmsMarket>(swapLengths, indexes, ext::make_shared<Euribor6M>(forwarding),
                                                 spreads, pricers, discounting);

            const Handle<SwaptionVolatilityStructure> atm(ext::make_shared<SwaptionVolatilityMatrix>(
                today, TARGET(), Following, std::vector<Period>{6 * Months, 1 * Years, 2 * Years, 3 * Years},
                std::vector<Period>{1 * Years, 2 * Years, 3 * Years, 5 * Years},
                Matrix{{0.31, 0.30, 0.285, 0.27},
                       {0.30, 0.29, 0.275, 0.262},
                       {0.28, 0.272, 0.26, 0.25},
                       {0.262, 0.255, 0.246, 0.238}},
                Actual365Fixed()));
            std::vector<std::vector<Handle<Quote>>> volSpreads, guess;
            for (const auto& row : std::vector<std::vector<Real>>{{0.071, 0.024, 0.001, -0.009, -0.007},
                                                                  {0.064, 0.022, 0.0, -0.008, -0.006},
                                                                  {0.052, 0.019, 0.0, -0.007, -0.0065},
                                                                  {0.047, 0.017, -0.001, -0.0065, -0.006}}) {
                volSpreads.emplace_back();
                for (Real x : row)
                    volSpreads.back().push_back(quote(x));
            }
            for (const auto& row : std::vector<std::vector<Real>>{{0.05, 0.5, 0.45, -0.1},
                                                                  {0.045, 0.55, 0.4, -0.15},
                                                                  {0.048, 0.45, 0.35, -0.05},
                                                                  {0.04, 0.5, 0.3, -0.2}}) {
                guess.emplace_back();
                for (Real x : row)
                    guess.back().push_back(quote(x));
            }
            // With fixed parameters the cube is a function of the betas without the noise of a fit.
            const auto volCube = ext::make_shared<SabrSwaptionVolatilityCube>(
                atm, std::vector<Period>{1 * Years, 3 * Years}, std::vector<Period>{2 * Years, 5 * Years},
                std::vector<Spread>{-0.015, -0.0075, 0.0, 0.0075, 0.015}, volSpreads,
                ext::make_shared<EuriborSwapIsdaFixA>(5 * Years, forwarding),
                ext::make_shared<EuriborSwapIsdaFixA>(1 * Years, forwarding), false, guess,
                std::vector<bool>(4, true), atmCalibrated, ext::shared_ptr<EndCriteria>(), 10.0);
            volCube->enableExtrapolation();
            volCube->sparseSabrParameters();
            cube = Handle<SwaptionVolatilityStructure>(volCube);
        }

        CmsMarketCalibration calibration(CmsMarketCalibration::CalibrationType type = CmsMarketCalibration::OnSpread) {
            return CmsMarketCalibration(cube, market, weights, type);
        }
    };

    json state(Setup& s) {
        return {{"browse", table(s.market->browse())},
                {"spreads", table(s.market->impliedCmsSpreads())},
                {"spread_errors", table(s.market->spreadErrors())},
                {"errors",
                 {s.market->weightedSpreadError(s.weights), s.market->weightedSpotNpvError(s.weights),
                  s.market->weightedFwdNpvError(s.weights)}},
                {"weighted",
                 {list(s.market->weightedSpreadErrors(s.weights)), list(s.market->weightedSpotNpvErrors(s.weights)),
                  list(s.market->weightedFwdNpvErrors(s.weights))}}};
    }

    json calibrated(const CmsMarketCalibration& c, json result, const Visits& v) {
        CmsMarketCalibration copy = c;
        return {{"visited", v.visited},
                {"result", std::move(result)},
                {"error", c.error()},
                {"end_criteria", Integer(copy.endCriteria())},
                {"sparse", table(c.sparseSabrParameters_)},
                {"dense", table(c.denseSabrParameters_)},
                {"browse", table(c.browseCmsMarket_)}};
    }

}

int main() {
    ReferenceWriter out("termstructures/volatility/cms_market", QL_VERSION, "cms_market_probe");
    const auto end = ext::make_shared<EndCriteria>(100, 10, 1e-8, 1e-8, 1e-8);
    const Null<Real> none;

    {
        Setup s;
        out.addCase("market: as built", json::object(), state(s));
        s.market->reprice(s.cube, 0.03);
        out.addCase("market: repriced with mean reversion", json::object(), state(s));
        s.market->reprice(s.cube, none);
        out.addCase("market: repriced without mean reversion", json::object(), state(s));
        s.firstBid->setValue(0.0030);
        out.addCase("market: another bid", json::object(), state(s));
    }

    const auto one = [&](const std::string& name, CmsMarketCalibration::CalibrationType type, const Array& guess,
                         bool fixed, bool atmCalibrated = false) {
        Setup s({2 * Years, 5 * Years}, {1 * Years, 2 * Years, 3 * Years}, atmCalibrated);
        CmsMarketCalibration c = s.calibration(type);
        const auto v = ext::make_shared<Visits>();
        const json result = list(c.compute(end, v, guess, fixed));
        out.addCase("calibration: " + name, json::object(), calibrated(c, result, *v));
    };
    one("a beta per tenor", CmsMarketCalibration::OnSpread, {0.5, 0.6, 0.02}, false);
    one("a beta per tenor, fixed mean reversion", CmsMarketCalibration::OnPrice, {0.5, 0.6, 0.02}, true);
    one("a beta per tenor, no mean reversion", CmsMarketCalibration::OnForwardCmsPrice, {0.5, 0.6}, true, true);

    const auto grid = [&](const std::string& name, CmsMarketCalibration::CalibrationType type, bool fixed,
                          Real reversion) {
        Setup s;
        CmsMarketCalibration c = s.calibration(type);
        const auto v = ext::make_shared<Visits>();
        const Matrix guess{{0.5, 0.6}, {0.45, 0.55}, {0.4, 0.65}};
        const json result = table(c.compute(end, v, guess, fixed, reversion));
        out.addCase("calibration: " + name, json::object(), calibrated(c, result, *v));
    };
    grid("a beta per tenor and length", CmsMarketCalibration::OnForwardCmsPrice, false, 0.02);
    grid("a beta per tenor and length, fixed mean reversion", CmsMarketCalibration::OnSpread, true, 0.02);
    grid("a beta per tenor and length, no mean reversion", CmsMarketCalibration::OnPrice, true, none);

    const auto parametric = [&](const std::string& name, CmsMarketCalibration::CalibrationType type, Setup s,
                                const Matrix& guess, bool fixed, Real reversion) {
        CmsMarketCalibration c = s.calibration(type);
        const auto v = ext::make_shared<Visits>();
        const json result = table(c.computeParametric(end, v, guess, fixed, reversion));
        out.addCase("calibration: " + name, json::object(), calibrated(c, result, *v));
    };
    const Matrix single{{0.5}, {0.7}, {0.3}}, both{{0.5, 0.6}, {0.7, 0.45}, {0.3, 0.2}};
    parametric("parametric betas, fixed mean reversion", CmsMarketCalibration::OnSpread, Setup({5 * Years}), single,
               true, 0.02);
    parametric("parametric betas, no mean reversion", CmsMarketCalibration::OnPrice, Setup({5 * Years}), single, true,
               none);
    parametric("parametric betas, free mean reversion", CmsMarketCalibration::OnSpread, Setup({5 * Years}), single,
               false, 0.02);
    parametric("two curves of betas, fixed mean reversion", CmsMarketCalibration::OnForwardCmsPrice, Setup(), both,
               true, 0.02);
    parametric("two curves of betas, no mean reversion", CmsMarketCalibration::OnSpread, Setup(), both, true, none);
    parametric("two curves of betas, free mean reversion", CmsMarketCalibration::OnPrice, Setup(), both, false, 0.02);
    parametric("two curves of betas, four swap lengths", CmsMarketCalibration::OnSpread,
               Setup({2 * Years, 5 * Years}, {1 * Years, 2 * Years, 3 * Years, 5 * Years}), both, false, 0.02);

    {
        Setup s({5 * Years});
        CmsMarketCalibration c = s.calibration();
        const auto v = ext::make_shared<Visits>();
        const json result = table(c.compute(end, v, Matrix{{0.5}, {0.45}, {0.4}}, false, 0.02));
        out.addCase("calibration: one tenor, free mean reversion", json::object(), calibrated(c, result, *v));
    }

    {
        // quotes that betas inside of (0, 1) can reach
        Setup s({2 * Years, 5 * Years}, {1 * Years, 2 * Years, 3 * Years}, false,
                {0.004195, 0.00844, 0.00403, 0.00782, 0.003535, 0.00693});
        CmsMarketCalibration c = s.calibration();
        const Array result =
            c.compute(end, ext::make_shared<LevenbergMarquardt>(1e-8, 1e-10, 1e-10), Array{0.7, 0.7, 0.02}, true);
        out.addCase("fit", json::object(),
                    {{"result", list(result)}, {"error", c.error()}, {"end_criteria", Integer(c.endCriteria())},
                     {"browse", table(c.browseCmsMarket_)}});
    }

    const auto refused = [&](const std::string& name, const std::function<void(Setup&)>& f) {
        Setup s;
        try {
            f(s);
            out.addCase("refused: " + name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase("refused: " + name, json::object(), e.what());
        }
    };
    const auto market = [](Setup& s, Size rows, Size columns, Size pricers,
                           const ext::shared_ptr<CmsCouponPricer>& last = {}) {
        const Handle<YieldTermStructure> forwarding = curve(0.0);
        std::vector<ext::shared_ptr<SwapIndex>> indexes{ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, forwarding),
                                                        ext::make_shared<EuriborSwapIsdaFixA>(5 * Years, forwarding)};
        std::vector<ext::shared_ptr<CmsCouponPricer>> p(pricers, s.pricers[0]);
        if (last)
            p.back() = last;
        return CmsMarket({1 * Years, 2 * Years}, indexes, ext::make_shared<Euribor6M>(forwarding),
                         std::vector<std::vector<Handle<Quote>>>(
                             rows, std::vector<Handle<Quote>>(columns, quote(0.001))),
                         p, forwarding);
    };
    refused("columns of spreads", [&](Setup& s) { market(s, 3, 3, 1); });
    refused("rows of spreads", [&](Setup& s) { market(s, 3, 4, 1); });
    refused("pricers", [&](Setup& s) { market(s, 2, 4, 1); });
    refused("mean reversion of another pricer",
            [&](Setup& s) { market(s, 2, 4, 2, ext::make_shared<Plain>()).reprice(s.cube, 0.02); });
    refused("rows of weights", [&](Setup& s) {
        CmsMarketCalibration(s.cube, s.market, Matrix(2, 3, 1.0), CmsMarketCalibration::OnSpread);
    });
    refused("columns of weights", [&](Setup& s) {
        CmsMarketCalibration(s.cube, s.market, Matrix(3, 3, 1.0), CmsMarketCalibration::OnSpread);
    });
    const auto visit = ext::make_shared<Visits>();
    refused("no guess of the mean reversion", [&](Setup& s) { s.calibration().compute(end, visit, Array(2, 0.5), false); });
    refused("size of the guess", [&](Setup& s) { s.calibration().compute(end, visit, Array(4, 0.5), true); });
    refused("grid without guess of the mean reversion",
            [&](Setup& s) { s.calibration().compute(end, visit, Matrix(3, 2, 0.5), false); });
    refused("columns of the grid", [&](Setup& s) { s.calibration().compute(end, visit, Matrix(2, 3, 0.5), true); });
    refused("rows of the grid", [&](Setup& s) { s.calibration().compute(end, visit, Matrix(2, 2, 0.5), true); });
    refused("parametric without guess of the mean reversion",
            [&](Setup& s) { s.calibration().computeParametric(end, visit, Matrix(3, 2, 0.5), false); });
    refused("columns of the parameters",
            [&](Setup& s) { s.calibration().computeParametric(end, visit, Matrix(2, 3, 0.5), true); });
    refused("rows of the parameters",
            [&](Setup& s) { s.calibration().computeParametric(end, visit, Matrix(2, 2, 0.5), true); });
    out.write();
    return 0;
}
