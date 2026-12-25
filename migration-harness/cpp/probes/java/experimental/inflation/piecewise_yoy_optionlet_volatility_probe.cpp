// migration-harness/cpp/probes/experimental/inflation/piecewise_yoy_optionlet_volatility_probe.cpp
// A curve of year-on-year caplet volatilities found from caps over 1 to 5 years: its nodes, the nodes after a quote or
// the evaluation date has changed, and the errors of the bootstrap.

#include <cstdio>
#include <ql/version.hpp>
#include "../../common.hpp"

#include <ql/currencies/europe.hpp>
#include <ql/experimental/inflation/genericindexes.hpp>
#include <ql/experimental/inflation/piecewiseyoyoptionletvolatility.hpp>
#include <ql/experimental/inflation/yoyoptionlethelpers.hpp>
#include <ql/indexes/region.hpp>
#include <ql/instruments/inflationcapfloor.hpp>
#include <ql/instruments/makeyoyinflationcapfloor.hpp>
#include <ql/pricingengines/inflation/inflationcapfloorengines.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/inflation/inflationhelpers.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/volatility/inflation/yoyinflationoptionletvolatilitystructure.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>

using namespace jqml_harness;
using namespace QuantLib;

namespace {

    typedef PiecewiseYoYOptionletVolatilityCurve<Linear> Curve;

    json nodes(const Curve& curve) {
        json dates = json::array();
        try {
            for (const Date& d : curve.dates())
                dates.push_back(d.serialNumber());
        } catch (const std::exception& e) {
            return {{"throws", e.what()}};
        }
        json volatilities = json::array();
        for (int months = 6; months <= 60; months += 9)
            volatilities.push_back(curve.volatility(Period(months, Months), 0.03, Period(3, Months), true));
        return {{"dates", dates}, {"data", curve.data()}, {"volatilities", volatilities}};
    }
}

int main() {
    ReferenceWriter out("experimental/inflation/piecewise_yoy_optionlet_volatility", QL_VERSION,
                        "piecewise_yoy_optionlet_volatility_probe");

    // ---------- common setup (mirrors InflationCapFloorEnginesTest setup) ----------
    Date evalDate(13, August, 2007);
    Settings::instance().evaluationDate() = evalDate;

    Calendar cal = UnitedKingdom();
    BusinessDayConvention bdc = ModifiedFollowing;
    DayCounter dc = ActualActual(ActualActual::ISDA);
    Frequency freq = Monthly;
    Period observationLag(3, Months);
    Date refDate = cal.adjust(evalDate, bdc);

    // YoY curve
    std::vector<Date> nodeDates = {
        Date(1,  May,    2007),
        Date(13, August, 2008),
        Date(13, August, 2009),
        Date(13, August, 2010),
        Date(13, August, 2012),
        Date(13, August, 2017)
    };
    std::vector<Rate> nodeRates = {0.025, 0.027, 0.029, 0.031, 0.034, 0.036};
    ext::shared_ptr<YoYInflationTermStructure> yoyCurve(
        new InterpolatedYoYInflationCurve<Linear>(refDate, nodeDates,
                                                  nodeRates, freq, dc));
    yoyCurve->enableExtrapolation();
    Handle<YoYInflationTermStructure> ts(yoyCurve);
    // Construct YoY index manually with 2-month availability lag (matches
    // Java YYUKRPI default; mirrors the Phase 2r probe pattern for
    // inflation_cap_floor_engines_probe so Java reproduces the result).
    ext::shared_ptr<YoYInflationIndex> yyIndex(
        new YoYInflationIndex("YY_RPI", UKRegion(), false,
                              Monthly, Period(2, Months),
                              GBPCurrency(), ts));

    // Seed historic fixings (mirror the cap-floor-engines probe set)
    std::vector<Date> fixDates = {
        Date(1, January,   2005), Date(1, February,  2005),
        Date(1, March,     2005), Date(1, April,     2005),
        Date(1, May,       2005), Date(1, June,      2005),
        Date(1, July,      2005), Date(1, August,    2005),
        Date(1, September, 2005), Date(1, October,   2005),
        Date(1, November,  2005), Date(1, December,  2005),
        Date(1, January,   2006), Date(1, February,  2006),
        Date(1, March,     2006), Date(1, April,     2006),
        Date(1, May,       2006), Date(1, June,      2006),
        Date(1, July,      2006), Date(1, August,    2006),
        Date(1, September, 2006), Date(1, October,   2006),
        Date(1, November,  2006), Date(1, December,  2006),
        Date(1, January,   2007), Date(1, February,  2007),
        Date(1, March,     2007), Date(1, April,     2007),
        Date(1, May,       2007), Date(1, June,      2007),
        Date(1, July,      2007),
    };
    for (const Date& d : fixDates) {
        yyIndex->addFixing(d, 0.025, true);
    }

    // Nominal curve (flat 5%) for engine
    Handle<YieldTermStructure> nominalTS(
        ext::shared_ptr<YieldTermStructure>(
            new FlatForward(refDate, 0.05, dc, Compounded, Annual)));

    // Flat vol surface (reusable across helpers)
    Volatility flatVol = 0.20;
    ext::shared_ptr<YoYOptionletVolatilitySurface> volSurface(
        new ConstantYoYOptionletVolatility(flatVol, 0, cal, bdc, dc,
                                           observationLag, freq, false));
    Handle<YoYOptionletVolatilitySurface> hVS(volSurface);

    // Black cap/floor engine
    ext::shared_ptr<YoYInflationCapFloorEngine> blackEngine(
        new YoYInflationBlackCapFloorEngine(yyIndex, hVS, nominalTS));

    std::vector<ext::shared_ptr<SimpleQuote>> quotes;
    const auto helper = [&](Size n) {
        quotes.push_back(ext::make_shared<SimpleQuote>(1.0));
        return ext::make_shared<YoYOptionletHelper>(Handle<Quote>(quotes.back()), 10000.0, YoYInflationCapFloor::Cap,
                                                    observationLag, dc, cal, 0, yyIndex, CPI::Flat, 0.03, n,
                                                    blackEngine);
    };
    std::vector<ext::shared_ptr<BootstrapHelper<YoYOptionletVolatilitySurface>>> helpers;
    json prices = json::array();
    for (Size n = 1; n <= 5; ++n) {
        const auto h = helper(n);
        ConstantYoYOptionletVolatility flat(0.19 + 0.002 * n, 0, cal, bdc, dc, observationLag, freq, false);
        h->setTermStructure(&flat);
        const Real price = h->impliedQuote();
        quotes.back()->setValue(price);
        prices.push_back(price);
        helpers.push_back(h);
    }
    const auto curve = [&](const std::vector<ext::shared_ptr<BootstrapHelper<YoYOptionletVolatilitySurface>>>& h) {
        return Curve(0, cal, bdc, dc, observationLag, freq, false, 0.0, 0.1, 0.19, h);
    };
    const json inputs = {{"prices", prices}};

    {
        const Curve c = curve(helpers);
        json steps = json::array();
        steps.push_back(nodes(c));
        quotes[2]->setValue(prices[2].get<Real>() * 1.004);
        steps.push_back(nodes(c));
        Settings::instance().evaluationDate() = evalDate + 1;
        steps.push_back(nodes(c));
        Settings::instance().evaluationDate() = evalDate;
        quotes[2]->setValue(prices[2].get<Real>());
        steps.push_back(nodes(c));
        out.addCase("changes", inputs, steps);
    }
    {
        quotes[2]->setValue(prices[2].get<Real>() * 1.5);
        out.addCase("price too high", inputs, json::array({nodes(curve(helpers))}));
        quotes[2]->setValue(prices[2].get<Real>());
    }
    {
        auto twice = helpers;
        twice.push_back(helper(2));
        out.addCase("same maturity", inputs, json::array({nodes(curve(twice))}));
    }
    {
        json result;
        try {
            curve({});
        } catch (const std::exception& e) {
            result = {{"throws", e.what()}};
        }
        out.addCase("no helpers", inputs, json::array({result}));
    }
    out.write();
    return 0;
}
