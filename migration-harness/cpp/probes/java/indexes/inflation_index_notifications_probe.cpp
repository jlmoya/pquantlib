// migration-harness/cpp/probes/indexes/inflation_index_notifications_probe.cpp
// Whom an inflation index tells about a change of its curve, of its fixings or of its underlying index.

#include <ql/version.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/inflationhelpers.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/termstructures/inflation/seasonality.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015);

    struct Flag : Observer {
        bool up = false;
        void update() override { up = true; }
    };

    template <class Curve>
    ext::shared_ptr<Curve> curve(Rate rate) {
        return ext::make_shared<Curve>(today, std::vector<Date>{Date(1, July, 2015), Date(1, July, 2025)},
                                       std::vector<Rate>{rate, rate}, Monthly, Actual365Fixed());
    }

    ext::shared_ptr<Seasonality> seasonality() {
        return ext::make_shared<MultiplicativePriceSeasonality>(Date(1, January, 2015), Monthly,
                                                                std::vector<Rate>(12, 1.0));
    }

    struct Market {
        Handle<Quote> quote{ext::make_shared<SimpleQuote>(0.02)};
        RelinkableHandle<ZeroInflationTermStructure> zero{curve<ZeroInflationCurve>(0.02)};
        RelinkableHandle<YoYInflationTermStructure> yoy{curve<YoYInflationCurve>(0.02)};
        ext::shared_ptr<ZeroInflationIndex> level = ext::make_shared<EUHICP>(zero);
        ext::shared_ptr<YoYInflationIndex> quoted = ext::make_shared<YYEUHICP>(yoy);
        ext::shared_ptr<YoYInflationIndex> ratio = ext::make_shared<YoYInflationIndex>(level, yoy);
        Handle<YieldTermStructure> nominal{ext::make_shared<FlatForward>(today, 0.01, Actual365Fixed())};
        ext::shared_ptr<ZeroCouponInflationSwapHelper> levelHelper =
            ext::make_shared<ZeroCouponInflationSwapHelper>(
                quote, 3 * Months, Date(16, September, 2020), TARGET(), ModifiedFollowing, Actual365Fixed(), level,
                CPI::Flat);
        ext::shared_ptr<YearOnYearInflationSwapHelper> quotedHelper =
            ext::make_shared<YearOnYearInflationSwapHelper>(
                quote, 3 * Months, Date(16, September, 2020), TARGET(), ModifiedFollowing, Actual365Fixed(), quoted,
                CPI::Flat, nominal);
        ext::shared_ptr<YearOnYearInflationSwapHelper> ratioHelper =
            ext::make_shared<YearOnYearInflationSwapHelper>(
                quote, 3 * Months, Date(16, September, 2020), TARGET(), ModifiedFollowing, Actual365Fixed(), ratio,
                CPI::Flat, nominal);
    };

}

int main() {
    ReferenceWriter out("indexes/inflation_index_notifications", QL_VERSION, "inflation_index_notifications_probe");
    Settings::instance().evaluationDate() = today;

    const auto told = [&](const std::string& change, const std::function<void(Market&)>& make, bool relinked = false) {
        Market m;
        const auto before = m.zero.currentLink();
        if (relinked)
            m.zero.linkTo(curve<ZeroInflationCurve>(0.03));
        Flag level, quoted, ratio, levelHelper, quotedHelper, ratioHelper;
        level.registerWith(m.level);
        quoted.registerWith(m.quoted);
        ratio.registerWith(m.ratio);
        levelHelper.registerWith(m.levelHelper);
        quotedHelper.registerWith(m.quotedHelper);
        ratioHelper.registerWith(m.ratioHelper);
        if (relinked)
            before->setSeasonality(seasonality());
        make(m);
        out.addCase(change, json::object(),
                    {{"level", level.up}, {"quoted", quoted.up}, {"ratio", ratio.up},
                     {"level helper", levelHelper.up}, {"quoted helper", quotedHelper.up},
                     {"ratio helper", ratioHelper.up}});
        m.level->clearFixings();
        m.quoted->clearFixings();
    };
    told("another zero curve", [](Market& m) { m.zero.linkTo(curve<ZeroInflationCurve>(0.03)); });
    told("no zero curve", [](Market& m) { m.zero.reset(); });
    told("change of the zero curve", [](Market& m) { m.zero->setSeasonality(seasonality()); });
    told("change of the zero curve it had before", [](Market&) {}, true);
    told("another yoy curve", [](Market& m) { m.yoy.linkTo(curve<YoYInflationCurve>(0.03)); });
    told("change of the yoy curve", [](Market& m) { m.yoy->setSeasonality(seasonality()); });
    told("fixing of the level", [](Market& m) { m.level->addFixing(Date(1, June, 2015), 100.0); });
    told("fixing of the quoted rate", [](Market& m) { m.quoted->addFixing(Date(1, June, 2015), 0.01); });
    told("curve under construction of the level helper",
         [](Market& m) { m.levelHelper->setTermStructure(curve<ZeroInflationCurve>(0.03).get()); });
    told("curve under construction of the ratio helper",
         [](Market& m) { m.ratioHelper->setTermStructure(curve<YoYInflationCurve>(0.03).get()); });
    // the curves stay alive while the helpers hold them
    const auto level = curve<ZeroInflationCurve>(0.03);
    const auto rate = curve<YoYInflationCurve>(0.03);
    told("change of the curves under construction", [&](Market& m) {
        m.levelHelper->setTermStructure(level.get());
        m.quotedHelper->setTermStructure(rate.get());
        m.ratioHelper->setTermStructure(rate.get());
        level->setSeasonality(seasonality());
        rate->setSeasonality(seasonality());
    });
    out.write();
    return 0;
}
