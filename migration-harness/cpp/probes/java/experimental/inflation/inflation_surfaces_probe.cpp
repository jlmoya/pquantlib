// migration-harness/cpp/probes/java/experimental/inflation/inflation_surfaces_probe.cpp
// Surfaces of cap and floor prices on inflation: short maturities, halves of years and refusals.

#include <ql/version.hpp>
#include <ql/experimental/inflation/cpicapfloortermpricesurface.hpp>
#include <ql/experimental/inflation/interpolatedyoyoptionletstripper.hpp>
#include <ql/experimental/inflation/yoycapfloortermpricesurface.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/math/interpolations/bicubicsplineinterpolation.hpp>
#include <ql/math/interpolations/bilinearinterpolation.hpp>
#include <ql/pricingengines/inflation/inflationcapfloorengines.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    typedef InterpolatedYoYCapFloorTermPriceSurface<Bicubic, Linear> YoYSurface;
    typedef InterpolatedCPICapFloorTermPriceSurface<Bilinear> CPISurface;

    json outcome(const std::function<json()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    const Date today(23, November, 2007);
    const DayCounter bond = Thirty360(Thirty360::BondBasis);

    Matrix matrix(const std::vector<std::vector<Real>>& rows) {
        Matrix m(rows.size(), rows[0].size());
        for (Size i = 0; i < m.rows(); ++i)
            for (Size j = 0; j < m.columns(); ++j)
                m[i][j] = rows[i][j];
        return m;
    }

    ext::shared_ptr<YoYInflationIndex> yoyIndex() {
        const auto curve = ext::make_shared<InterpolatedYoYInflationCurve<Linear>>(today, std::vector<Date>{Date(1, October, 2007), Date(23, November, 2047)},
                                                                                   std::vector<Rate>{0.0238, 0.0277}, Monthly, bond);
        return ext::make_shared<YoYInflationIndex>(ext::make_shared<EUHICP>(), Handle<YoYInflationTermStructure>(curve));
    }

    const std::vector<std::vector<Real>> floors = {{0.5, 2.0, 7.0, 31.6}, {1.0, 6.0, 16.0, 56.08}, {3.0, 21.0, 43.0, 114.355}},
                                         caps = {{6.0, 100.0, 185.0, 434.29}, {1.5, 30.0, 64.0, 184.33}, {0.6, 6.0, 17.0, 66.42}};

    ext::shared_ptr<YoYSurface> surface(const std::vector<Period>& maturities, const std::vector<std::vector<Real>>& floorPrices = floors,
                                        const std::vector<std::vector<Real>>& capPrices = caps, const Date& reference = today) {
        const Handle<YieldTermStructure> nominal(ext::make_shared<FlatForward>(reference, 0.045, bond));
        return ext::make_shared<YoYSurface>(0, 3 * Months, yoyIndex(), CPI::Flat, nominal, bond, TARGET(), ModifiedFollowing,
                                            std::vector<Rate>{0.02, 0.025, 0.03}, std::vector<Rate>{0.01, 0.015, 0.02}, maturities, matrix(capPrices),
                                            matrix(floorPrices));
    }

    json described(const ext::shared_ptr<YoYSurface>& s) {
        json dates = json::array(), rates = json::array(), prices = json::array();
        for (const Date& d : s->atmYoYSwapDateRates().first)
            dates.push_back(d.serialNumber());
        for (Size i = 1; i <= 9; ++i)
            rates.push_back(s->YoYTS()->yoyRate(today + i * Years - 3 * Months));
        const YoYCapFloorTermPriceSurface& base = *s;
        for (Rate k : {0.005, 0.0175, 0.0225, 0.035})
            prices.push_back({base.price(4 * Years, k), base.capPrice(4 * Years, k), base.floorPrice(4 * Years, k)});
        return {{"times", s->atmYoYSwapTimeRates().first},
                {"swap rates", s->atmYoYSwapTimeRates().second},
                {"dates", dates},
                {"rates", rates},
                {"prices", prices},
                {"base date", s->baseDate().serialNumber()},
                {"last date", s->maxDate().serialNumber()}};
    }

    ext::shared_ptr<CPISurface> cpi(const std::vector<std::vector<Real>>& capPrices, const Handle<ZeroInflationTermStructure>& curve) {
        return ext::make_shared<CPISurface>(1.0, 0.02, 3 * Months, TARGET(), ModifiedFollowing, bond, ext::make_shared<EUHICP>(curve), CPI::Flat,
                                            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.045, bond)), std::vector<Rate>{0.02, 0.025, 0.03},
                                            std::vector<Rate>{0.01, 0.015, 0.02}, std::vector<Period>{1 * Years, 3 * Years, 5 * Years, 10 * Years},
                                            matrix(capPrices), matrix(floors));
    }
}

int main() {
    ReferenceWriter out("experimental/inflation/inflation_surfaces", QL_VERSION, "inflation_surfaces_probe");
    Settings::instance().evaluationDate() = today;

    const std::vector<Period> common = {1 * Years, 3 * Years, 5 * Years, 10 * Years}, halves = {6 * Months, 30 * Months, 54 * Months, 102 * Months},
                              brief = {3 * Months, 30 * Months, 54 * Months, 10 * Years};
    out.addCase("years", json::object(), described(surface(common)));
    out.addCase("halves of years", json::object(), described(surface(halves)));
    out.addCase("three months", json::object(), described(surface(brief)));

    auto high = caps, low = floors, apart = caps, under = floors;
    for (auto& row : apart)
        row[3] += 2000.0;
    high[0][3] = 0.9;
    high[1][3] = 0.5;
    high[2][3] = 0.4;
    low[0][3] = 0.3;
    low[1][3] = 0.5;
    low[2][3] = 1.0;
    out.addCase("refused", json::object(),
                {{"no intersection", outcome([&]() -> json { return described(surface(common, floors, apart)); })},
                 {"below the bound", outcome([&]() -> json { return described(surface(common, low, high)); })},
                 {"another reference date", outcome([&]() -> json { return described(surface(common, floors, caps, today + 9 * Months)); })}});

    const auto moved = surface(common);
    json reference = {moved->referenceDate().serialNumber()};
    Settings::instance().evaluationDate() = today + 30;
    reference.push_back(moved->referenceDate().serialNumber());
    Settings::instance().evaluationDate() = today;
    out.addCase("another evaluation date", json::object(), {{"reference dates", reference}});

    const auto strip = [&](const ext::shared_ptr<YoYSurface>& s) {
        return outcome([&]() -> json {
            const auto index = yoyIndex();
            const auto engine = ext::make_shared<YoYInflationUnitDisplacedBlackCapFloorEngine>(index, Handle<YoYOptionletVolatilitySurface>(),
                                                                                              Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.045, bond)));
            const InterpolatedYoYOptionletStripper<Linear> stripper;
            stripper.initialize(s, engine, -0.5);
            return stripper.slice(today + 2 * Years).second;
        });
    };
    out.addCase("stripped", json::object(), {{"years", strip(surface(common))}, {"three months", strip(surface(brief))}});

    const Handle<ZeroInflationTermStructure> zero(ext::make_shared<InterpolatedZeroInflationCurve<Linear>>(
        today, std::vector<Date>{Date(1, October, 2007), Date(23, November, 2047)}, std::vector<Rate>{0.0238, 0.0277}, Monthly, bond));
    EUHICP history;
    for (Integer i = 0; i < 12; ++i)
        history.addFixing(Date(1, October, 2007) - i * Months, 104.0 - 0.2 * i, true);
    auto rising = caps;
    rising[2][1] = 31.5;
    out.addCase("consumer prices", json::object(),
                {{"base date", outcome([&]() -> json { return cpi(caps, zero)->baseDate().serialNumber(); })},
                 {"at the money", outcome([&]() -> json { return cpi(caps, zero)->atmRate(today + 4 * Years); })},
                 {"price", outcome([&]() -> json { return cpi(caps, zero)->price(today + 4 * Years, 0.0275); })},
                 {"rising cap prices", outcome([&]() -> json { return cpi(rising, zero)->nominal(); })}});
    out.write();
    return 0;
}
