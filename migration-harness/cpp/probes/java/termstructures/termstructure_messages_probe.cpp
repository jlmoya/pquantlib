// migration-harness/cpp/probes/termstructures/termstructure_messages_probe.cpp
// What curves, futures helpers and volatility surfaces refuse, and what they take.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/math/interpolations/all.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/interpolateddefaultdensitycurve.hpp>
#include <ql/termstructures/credit/interpolatedhazardratecurve.hpp>
#include <ql/termstructures/credit/interpolatedsurvivalprobabilitycurve.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/termstructures/volatility/capfloor/capfloortermvolsurface.hpp>
#include <ql/termstructures/volatility/equityfx/piecewiseblackvariancesurface.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/volatility/swaption/zabrswaptionvolatilitycube.hpp>
#include <ql/termstructures/volatility/zabrsmilesection.hpp>
#include <ql/termstructures/yield/discountcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/forwardcurve.hpp>
#include <ql/termstructures/yield/interpolatedsimplezerocurve.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/termstructures/yield/spreaddiscountcurve.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    typedef std::vector<Date> Dates;
    typedef std::vector<Real> Reals;
    typedef std::vector<std::vector<Handle<Quote>>> Quotes;
}

int main() {
    ReferenceWriter out("termstructures/termstructure_messages", QL_VERSION, "termstructure_messages_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;
    const Thirty360 thirty(Thirty360::European);
    const auto message = [&](const std::string& name, const std::function<void()>& f) {
        std::string text = "none";
        try {
            f();
        } catch (const Error& e) {
            text = e.what();
        }
        out.addCase("refused: " + name, json::object(), {{"message", text}});
    };

    // curves
    const Handle<YieldTermStructure> flat(ext::make_shared<FlatForward>(today, 0.02, dc));
    const Handle<YieldTermStructure> flat360(ext::make_shared<FlatForward>(today, 0.02, thirty));
    typedef std::function<void(const Dates&, const Reals&, const DayCounter&)> Make;
    const std::vector<std::pair<std::string, Make>> curves = {
        {"discount", [](const Dates& d, const Reals& x, const DayCounter& c) { DiscountCurve(d, x, c); }},
        {"zero", [](const Dates& d, const Reals& x, const DayCounter& c) { ZeroCurve(d, x, c); }},
        {"simple zero",
         [](const Dates& d, const Reals& x, const DayCounter& c) { InterpolatedSimpleZeroCurve<Linear>(d, x, c); }},
        {"forward", [](const Dates& d, const Reals& x, const DayCounter& c) { ForwardCurve(d, x, c); }},
        {"linear forward",
         [](const Dates& d, const Reals& x, const DayCounter& c) { InterpolatedForwardCurve<Linear>(d, x, c); }},
        {"spread discount",
         [&](const Dates& d, const Reals& x, const DayCounter& c) {
             InterpolatedSpreadDiscountCurve<LogLinear>(c == thirty ? flat360 : flat, d, x);
         }},
        {"survival",
         [](const Dates& d, const Reals& x, const DayCounter& c) {
             InterpolatedSurvivalProbabilityCurve<LogLinear>(d, x, c);
         }},
        {"hazard",
         [](const Dates& d, const Reals& x, const DayCounter& c) {
             InterpolatedHazardRateCurve<BackwardFlat>(d, x, c);
         }},
        {"density",
         [](const Dates& d, const Reals& x, const DayCounter& c) {
             InterpolatedDefaultDensityCurve<Linear>(d, x, c);
         }},
        {"zero inflation",
         [&](const Dates& d, const Reals& x, const DayCounter& c) {
             InterpolatedZeroInflationCurve<Linear>(today, d, x, Monthly, c);
         }},
        {"year-on-year inflation",
         [&](const Dates& d, const Reals& x, const DayCounter& c) {
             InterpolatedYoYInflationCurve<Linear>(today, d, x, Monthly, c);
         }},
    };
    const Date a = today + 100, b = today + 200, thirtieth(30, January, 2016), thirtyFirst(31, January, 2016);
    for (const auto& curve : curves) {
        const auto& make = curve.second;
        const std::string name = curve.first + ", ";
        message(name + "good", [&] { make({today, a, b}, {1.0, 0.9, 0.8}, dc); });
        message(name + "one date", [&] { make({today}, {1.0}, dc); });
        message(name + "less data", [&] { make({today, a, b}, {1.0, 0.9}, dc); });
        message(name + "first below one", [&] { make({today, a, b}, {0.99, 0.9, 0.8}, dc); });
        message(name + "rising", [&] { make({today, a, b}, {1.0, 0.9, 0.95}, dc); });
        message(name + "zero", [&] { make({today, a, b}, {1.0, 0.0, 0.95}, dc); });
        message(name + "negative", [&] { make({today, a, b}, {1.0, -0.1, 0.95}, dc); });
        message(name + "minus two", [&] { make({today, a, b}, {1.0, -2.0, 0.95}, dc); });
        message(name + "not sorted", [&] { make({today, b, a}, {1.0, 0.9, 0.8}, dc); });
        message(name + "not sorted and negative", [&] { make({today, b, a}, {1.0, -2.0, 0.8}, dc); });
        message(name + "twice the same date", [&] { make({today, a, a}, {1.0, 0.9, 0.8}, dc); });
        message(name + "twice the same time", [&] { make({today, thirtieth, thirtyFirst}, {1.0, 0.9, 0.8}, thirty); });
        message(name + "first date in the past", [&] { make({today - 30, a, b}, {1.0, 0.9, 0.8}, dc); });
    }
    {
        const ForwardCurve one({today}, {0.03}, dc);
        out.addCase("forward curve of one date", json::object(),
                    {{"discounts", {one.discount(0.0), one.discount(1.0, true), one.discount(3.0, true)}}});
    }

    // futures
    const Date imm(16, December, 2015), asx(11, December, 2015);
    const auto euribor = ext::make_shared<Euribor3M>(flat);
    const auto futures = [&](const std::string& name, const std::function<ext::shared_ptr<FuturesRateHelper>()>& f) {
        json e = json::object();
        try {
            const auto h = f();
            FlatForward curve(today, 0.02, dc);
            h->setTermStructure(&curve);
            e["maturity"] = h->maturityDate().serialNumber();
            e["quote"] = h->impliedQuote();
        } catch (const Error& error) {
            e["message"] = error.what();
        }
        out.addCase("futures: " + name, json::object(), e);
    };
    for (const Futures::Type type : {Futures::IMM, Futures::ASX, Futures::Custom}) {
        const std::string t = type == Futures::IMM ? "IMM" : type == Futures::ASX ? "ASX" : "Custom";
        for (const Date& start : {imm, asx}) {
            const std::string s = t + (start == imm ? " from an IMM date" : " from an ASX date");
            futures(s + ", months", [&] {
                return ext::make_shared<FuturesRateHelper>(98.0, start, 3, TARGET(), ModifiedFollowing, false, dc, 0.0, type);
            });
            futures(s + ", no end", [&] {
                return ext::make_shared<FuturesRateHelper>(98.0, start, Date(), dc, 0.001, type);
            });
            futures(s + ", end", [&] {
                return ext::make_shared<FuturesRateHelper>(98.0, start, start + 80, dc, 0.001, type);
            });
            futures(s + ", end before", [&] {
                return ext::make_shared<FuturesRateHelper>(98.0, start, start - 10, dc, 0.001, type);
            });
            futures(s + ", end at the start", [&] {
                return ext::make_shared<FuturesRateHelper>(98.0, start, start, dc, 0.001, type);
            });
            futures(s + ", index", [&] {
                return ext::make_shared<FuturesRateHelper>(98.0, start, euribor, 0.001, type);
            });
        }
    }

    // cap surface
    const std::vector<Period> tenors = {1 * Years, 2 * Years, 3 * Years};
    const Reals strikes = {0.01, 0.02, 0.03};
    const auto quotes = [](const std::vector<Size>& columns) {
        Quotes q;
        for (const Size n : columns)
            q.emplace_back(n, Handle<Quote>(ext::make_shared<SimpleQuote>(0.2)));
        return q;
    };
    const auto surface = [&](const std::vector<Period>& t, const Reals& k, const Quotes& q) {
        CapFloorTermVolSurface(today, TARGET(), Following, t, k, q, dc);
    };
    message("cap surface, good", [&] { surface(tenors, strikes, quotes({3, 3, 3})); });
    message("cap surface, no tenors", [&] { surface({}, strikes, quotes({3})); });
    message("cap surface, two rows", [&] { surface(tenors, strikes, quotes({3, 3})); });
    message("cap surface, first tenor negative", [&] { surface({-1 * Years, 2 * Years, 3 * Years}, strikes, quotes({3, 3, 3})); });
    message("cap surface, tenors not rising", [&] { surface({1 * Years, 3 * Years, 2 * Years}, strikes, quotes({3, 3, 3})); });
    message("cap surface, short first row", [&] { surface(tenors, strikes, quotes({2, 3, 3})); });
    message("cap surface, short second row", [&] { surface(tenors, strikes, quotes({3, 2, 3})); });
    message("cap surface, long third row", [&] { surface(tenors, strikes, quotes({3, 3, 4})); });
    message("cap surface, strikes not rising and short second row", [&] { surface(tenors, {0.01, 0.03, 0.02}, quotes({3, 2, 3})); });
    message("cap surface, short row of numbers", [&] {
        CapFloorTermVolSurface(today, TARGET(), Following, tenors, strikes, Matrix(3, 2, 0.2), dc);
    });

    // piecewise Black surface
    const auto smile = [&](const Date& d) { return ext::make_shared<FlatSmileSection>(d, 0.2, dc, today, 0.02); };
    typedef std::vector<ext::shared_ptr<SmileSection>> Smiles;
    const auto piecewise = [&](const Dates& d, const Smiles& s) { PiecewiseBlackVarianceSurface(today, d, s, dc); };
    message("piecewise surface, no dates", [&] { piecewise({}, {}); });
    message("piecewise surface, one smile", [&] { piecewise({a, b}, {smile(a)}); });
    message("piecewise surface, first date is today", [&] { piecewise({today, b}, {smile(a), smile(b)}); });
    message("piecewise surface, not sorted", [&] { piecewise({b, a}, {smile(b), smile(a)}); });
    message("piecewise surface, null smile", [&] { piecewise({a, b}, {smile(a), nullptr}); });
    const auto grid = [&](const Dates& d, const Reals& k, const Matrix& m) {
        return PiecewiseBlackVarianceSurface::makeFromGrid(today, d, k, m, dc);
    };
    Matrix vols(3, 2);
    for (Size i = 0; i < 3; ++i)
        for (Size j = 0; j < 2; ++j)
            vols[i][j] = 0.2 + 0.03 * i * i - 0.01 * j;
    message("grid, strikes", [&] { grid({a, b}, {90.0, 100.0}, vols); });
    message("grid, dates", [&] { grid({a, b, b + 1}, {90.0, 100.0, 110.0}, vols); });
    message("grid, date in the past", [&] { grid({today - 1, b}, {90.0, 100.0, 110.0}, vols); });
    message("grid, not sorted", [&] { grid({b, a}, {90.0, 100.0, 110.0}, vols); });
    message("grid, no dates", [&] { grid({}, {90.0, 100.0, 110.0}, Matrix(3, 0)); });
    {
        const auto s = grid({a, b}, {90.0, 100.0, 110.0}, vols);
        json e = json::object();
        for (const Time t : {0.1, 100 / 365.0, 0.4, 200 / 365.0, 0.9})
            for (const Real k : {90.0, 97.0, 110.0})
                e["variances"].push_back(s->blackVariance(t, k, true));
        const auto section = s->smileSection(a, true);
        e["smile"] = {section->volatility(95.0), section->minStrike(), section->maxStrike(), section->exerciseTime()};
        e["max_date"] = s->maxDate().serialNumber();
        out.addCase("grid", json::object(), e);
        message("grid, strike outside", [&] { s->blackVariance(0.4, 120.0); });
    }

    // ZABR cube
    const auto cube = [&](const std::vector<bool>& fixed) {
        const Handle<SwaptionVolatilityStructure> atm(
            ext::make_shared<ConstantSwaptionVolatility>(today, TARGET(), Following, 0.2, dc));
        const std::vector<Period> two = {1 * Years, 5 * Years};
        Quotes guess;
        for (Size i = 0; i < 4; ++i) {
            guess.emplace_back();
            for (const Real x : {0.05, 0.7, 0.4, -0.1, 1.0})
                guess.back().emplace_back(ext::make_shared<SimpleQuote>(x));
        }
        Quotes spreads;
        for (Size i = 0; i < 4; ++i) {
            spreads.emplace_back();
            for (const Real x : {0.03, 0.01, 0.0, 0.005, 0.02})
                spreads.back().emplace_back(ext::make_shared<SimpleQuote>(x));
        }
        const ZabrSwaptionVolatilityCube c(atm, two, two, {-0.01, -0.005, 0.0, 0.005, 0.01}, spreads,
                                           ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, flat),
                                           ext::make_shared<EuriborSwapIsdaFixA>(1 * Years, flat), false, guess, fixed,
                                           false);
        c.volatility(1.0, 1.0, 0.02);
    };
    message("ZABR cube with three flags", [&] { cube({false, true, false}); });
    message("ZABR cube with five flags", [&] { cube({true, true, true, true, true}); });
    message("ZABR cube with six flags", [&] { cube({true, true, true, true, true, false}); });

    // ZABR smiles
    const auto zabr = [&](const std::string& name, Time t, Rate forward, const Reals& p) {
        json e = json::object();
        try {
            const ZabrSmileSection<ZabrShortMaturityLognormal> lognormal(t, forward, p);
            const ZabrSmileSection<ZabrShortMaturityNormal> normal(t, forward, p);
            const ZabrModel model(t, forward, p[0], p[1], p[2], p[3], p[4]);
            const auto value = [&](const std::string& what, const std::function<Real()>& f) {
                try {
                    e[what].push_back(f());
                } catch (const Error& error) {
                    e[what].push_back(error.what());
                }
            };
            for (const Real k : {0.0, 0.01, 0.03, 0.05}) {
                value("lognormal", [&] { return lognormal.volatility(k); });
                value("normal", [&] { return normal.volatility(k); });
                value("lognormal price", [&] { return lognormal.optionPrice(k); });
                value("normal price", [&] { return normal.optionPrice(k); });
                value("local", [&] { return model.localVolatility(k); });
            }
            e["max_strike"] = lognormal.maxStrike();
        } catch (const Error& error) {
            e["message"] = error.what();
        }
        out.addCase("ZABR smile, " + name, json::object(), e);
    };
    zabr("good", 2.0, 0.03, {0.04, 0.5, 0.4, -0.1, 0.75});
    zabr("beta of one", 2.0, 0.03, {0.2, 1.0, 0.4, -0.1, 0.75});
    zabr("beta and gamma of one", 2.0, 0.03, {0.2, 1.0, 0.4, -0.1, 1.0});
    zabr("forward of zero", 2.0, 0.0, {0.04, 0.5, 0.4, -0.1, 1.0});
    zabr("negative forward", 2.0, -0.01, {0.04, 0.5, 0.4, -0.1, 0.75});
    zabr("negative gamma", 2.0, 0.03, {0.04, 0.5, 0.4, -0.1, -1.0});
    zabr("no time", 0.0, 0.03, {0.04, 0.5, 0.4, -0.1, 0.75});
    zabr("beta above one", 2.0, 0.03, {0.04, 1.5, 0.4, -0.1, 0.75});
    message("local ZABR smile with three parameters",
            [] { ZabrSmileSection<ZabrLocalVolatility>(2.0, 0.03, {0.04, 0.5, 0.4}); });

    out.write();
    return 0;
}
