// migration-harness/cpp/probes/cashflows/inflation_coupons_probe.cpp
// Whom inflation cash flows and their pricers tell about a change, the caplets and floorlets of the pricers, and
// what they refuse.

#include <ql/version.hpp>
#include <ql/cashflows/capflooredinflationcoupon.hpp>
#include <ql/cashflows/cashflows.hpp>
#include <ql/cashflows/cpicoupon.hpp>
#include <ql/cashflows/cpicouponpricer.hpp>
#include <ql/cashflows/inflationcouponpricer.hpp>
#include <ql/cashflows/yoyinflationcoupon.hpp>
#include <ql/cashflows/zeroinflationcashflow.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/inflation/interpolatedzeroinflationcurve.hpp>
#include <ql/termstructures/volatility/inflation/constantcpivolatility.hpp>
#include <ql/termstructures/volatility/inflation/yoyinflationoptionletvolatilitystructure.hpp>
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

    // a caplet of this model shows what the pricer gives to its model
    class Plain : public CPICouponPricer {
      public:
        using CPICouponPricer::CPICouponPricer;

      protected:
        Real optionletPriceImp(Option::Type type, Real strike, Real forward, Real stdDev) const override {
            return Real(type) * (forward - strike) + 100.0 * stdDev;
        }
    };

    struct Market {
        ext::shared_ptr<SimpleQuote> vol = ext::make_shared<SimpleQuote>(0.2);
        ext::shared_ptr<SimpleQuote> otherVol = ext::make_shared<SimpleQuote>(0.3);
        ext::shared_ptr<SimpleQuote> rate = ext::make_shared<SimpleQuote>(0.01);
        ext::shared_ptr<ZeroInflationIndex> level;
        ext::shared_ptr<YoYInflationIndex> quoted;
        Handle<YieldTermStructure> nominal{
            ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed())};

        Market() {
            const std::vector<Date> nodes{Date(1, June, 2015), Date(1, June, 2016), Date(1, June, 2025)};
            const auto zero = ext::make_shared<ZeroInflationCurve>(today, nodes, std::vector<Rate>{0.01, 0.015, 0.02},
                                                                   Monthly, Actual365Fixed());
            const auto yoy = ext::make_shared<YoYInflationCurve>(today, nodes, std::vector<Rate>{0.012, 0.016, 0.021},
                                                                 Monthly, Actual365Fixed());
            level = ext::make_shared<EUHICP>(Handle<ZeroInflationTermStructure>(zero));
            quoted = ext::make_shared<YYEUHICP>(Handle<YoYInflationTermStructure>(yoy));
            for (Integer i = 0; i < 24; ++i) {
                const Date d = Date(1, July, 2013) + i * Months;
                level->addFixing(d, 100.0 + 0.1 * i, true);
                quoted->addFixing(d, 0.01 + 0.0001 * i, true);
            }
        }
        ~Market() {
            level->clearFixings();
            quoted->clearFixings();
        }
        Handle<YoYOptionletVolatilitySurface> yoyVol(const ext::shared_ptr<SimpleQuote>& v) const {
            return Handle<YoYOptionletVolatilitySurface>(ext::make_shared<ConstantYoYOptionletVolatility>(
                Handle<Quote>(v), 0, TARGET(), Following, Actual365Fixed(), 3 * Months, Monthly, false));
        }
        Handle<CPIVolatilitySurface> cpiVol(const ext::shared_ptr<SimpleQuote>& v) const {
            return Handle<CPIVolatilitySurface>(ext::make_shared<ConstantCPIVolatility>(
                Handle<Quote>(v), 0, TARGET(), Following, Actual365Fixed(), 3 * Months, Monthly, false));
        }
        ext::shared_ptr<CPICoupon> cpi(Year start) const {
            return ext::make_shared<CPICoupon>(100.0, Date(20, September, start + 1), 1000.0,
                                               Date(16, September, start), Date(16, September, start + 1), level,
                                               3 * Months, CPI::Flat, Actual365Fixed(), 0.02);
        }
        ext::shared_ptr<YoYInflationCoupon> yoy(Year start, Real gearing = 1.0) const {
            return ext::make_shared<YoYInflationCoupon>(
                Date(20, September, start + 1), 1000.0, Date(16, September, start), Date(16, September, start + 1), 2,
                quoted, 3 * Months, CPI::Flat, Actual365Fixed(), gearing, 0.001);
        }
        ext::shared_ptr<CappedFlooredYoYInflationCoupon> capped(Year start, Rate cap, Rate floor,
                                                                Real gearing = 1.0) const {
            return ext::make_shared<CappedFlooredYoYInflationCoupon>(
                Date(20, September, start + 1), 1000.0, Date(16, September, start), Date(16, September, start + 1), 2,
                quoted, 3 * Months, CPI::Flat, Actual365Fixed(), gearing, 0.001, cap, floor);
        }
    };

}

int main() {
    ReferenceWriter out("cashflows/inflation_coupons", QL_VERSION, "inflation_coupons_probe");
    Settings::instance().evaluationDate() = today;

    const auto told = [&](const std::string& change, const std::function<void(Market&)>& make) {
        Settings::instance().evaluationDate() = today;
        Market m;
        const auto cpiPricer = ext::make_shared<CPICouponPricer>(m.cpiVol(m.vol), m.nominal);
        const auto yoyPricer = ext::make_shared<BlackYoYInflationCouponPricer>(m.yoyVol(m.vol), m.nominal);
        if (change == "the volatility that the pricers had before") {
            cpiPricer->setCapletVolatility(m.cpiVol(m.otherVol));
            yoyPricer->setCapletVolatility(m.yoyVol(m.otherVol));
        }
        const auto cpi = m.cpi(2015);
        const auto yoy = m.yoy(2015);
        const auto capped = ext::make_shared<CappedFlooredYoYInflationCoupon>(m.yoy(2015), 0.03);
        cpi->setPricer(cpiPricer);
        yoy->setPricer(yoyPricer);
        capped->setPricer(yoyPricer);
        const auto flow = ext::make_shared<ZeroInflationCashFlow>(1000.0, m.level, CPI::Flat, today,
                                                                  Date(16, September, 2016), 3 * Months,
                                                                  Date(16, September, 2016));
        const auto cpiFlow = ext::make_shared<CPICashFlow>(1000.0, m.level, Date(), 100.0, Date(16, September, 2016),
                                                           3 * Months, CPI::Flat, Date(16, September, 2016));
        // what was never calculated has nothing to tell
        cpi->amount();
        yoy->amount();
        capped->amount();
        flow->amount();
        cpiFlow->amount();
        const std::vector<std::pair<std::string, ext::shared_ptr<Observable>>> subjects{
            {"cpi coupon", cpi}, {"yoy coupon", yoy}, {"capped coupon", capped}, {"zero inflation flow", flow},
            {"cpi flow", cpiFlow}, {"cpi pricer", cpiPricer}, {"yoy pricer", yoyPricer}};
        std::vector<Flag> flags(subjects.size());
        for (Size i = 0; i < subjects.size(); ++i)
            flags[i].registerWith(subjects[i].second);
        if (change == "another pricer") {
            cpi->setPricer(ext::make_shared<CPICouponPricer>(m.nominal));
            yoy->setPricer(ext::make_shared<YoYInflationCouponPricer>(m.nominal));
            capped->setPricer(yoyPricer);
        } else if (change == "another volatility of the pricers") {
            cpiPricer->setCapletVolatility(m.cpiVol(m.otherVol));
            yoyPricer->setCapletVolatility(m.yoyVol(m.otherVol));
        } else {
            make(m);
        }
        json expected = json::object();
        for (Size i = 0; i < subjects.size(); ++i)
            expected[subjects[i].first] = flags[i].up;
        out.addCase("told: " + change, json::object(), expected);
    };
    const auto nothing = [](Market&) {};
    told("fixing of the level", [](Market& m) { m.level->addFixing(Date(1, July, 2015), 103.0); });
    told("fixing of the rate", [](Market& m) { m.quoted->addFixing(Date(1, July, 2015), 0.013); });
    told("evaluation date", [](Market&) { Settings::instance().evaluationDate() = today + 1; });
    told("nominal curve", [](Market& m) { m.rate->setValue(0.02); });
    told("volatility", [](Market& m) { m.vol->setValue(0.25); });
    told("another pricer", nothing);
    told("another volatility of the pricers", nothing);
    told("the volatility that the pricers had before", [](Market& m) { m.vol->setValue(0.25); });
    Settings::instance().evaluationDate() = today;

    const Market m;
    const auto rates = [&](const std::string& name, const auto& coupon, const auto& pricer) {
        coupon->setPricer(pricer);
        coupon->rate();
        pricer->initialize(*coupon);
        json expected = json::array();
        for (Rate strike : {0.005, 0.015, 0.03})
            expected.push_back({pricer->capletRate(strike), pricer->floorletRate(strike), pricer->capletPrice(strike),
                                pricer->floorletPrice(strike)});
        out.addCase("optionlets: " + name, json::object(), expected);
    };
    for (Year start : {2013, 2014, 2015, 2018}) {
        const std::string year = " " + std::to_string(start);
        rates("black" + year, m.yoy(start),
              ext::make_shared<BlackYoYInflationCouponPricer>(m.yoyVol(m.vol), m.nominal));
        rates("displaced" + year, m.yoy(start, -0.5),
              ext::make_shared<UnitDisplacedBlackYoYInflationCouponPricer>(m.yoyVol(m.vol), m.nominal));
        rates("bachelier" + year, m.yoy(start, 2.0),
              ext::make_shared<BachelierYoYInflationCouponPricer>(m.yoyVol(m.vol), m.nominal));
        rates("cpi" + year, m.cpi(start), ext::make_shared<Plain>(m.cpiVol(m.vol), m.nominal));
    }
    for (Real gearing : {1.0, -1.0}) {
        const auto coupon = m.capped(2016, 0.017, 0.012, gearing);
        coupon->setPricer(ext::make_shared<BachelierYoYInflationCouponPricer>(m.yoyVol(m.vol), m.nominal));
        out.addCase(gearing > 0 ? "capped" : "capped, negative gearing", json::object(),
                    {coupon->rate(), coupon->cap(), coupon->floor(), coupon->effectiveCap(),
                     coupon->effectiveFloor()});
    }

    // the schedule has periods at both ends that are not regular
    const auto leg = [&](const std::function<void(CPILeg&)>& set, bool tenor = true) {
        const std::vector<Date> dates{Date(16, December, 2015), Date(16, September, 2016), Date(18, September, 2017),
                                      Date(16, February, 2018)};
        CPILeg cpi(Schedule(dates, TARGET(), Following, ext::nullopt, tenor ? 1 * Years : ext::optional<Period>(),
                            ext::nullopt, ext::nullopt, std::vector<bool>{false, true, false}),
                   m.level, 100.0, 3 * Months);
        cpi.withNotionals(1000.0).withFixedRates(0.02);
        set(cpi);
        return Leg(cpi);
    };
    const auto dates = [&](const std::string& name, const std::function<void(CPILeg&)>& set) {
        json expected = json::array();
        for (const auto& flow : leg(set)) {
            const auto c = ext::dynamic_pointer_cast<Coupon>(flow);
            if (c != nullptr)
                expected.push_back({c->date().serialNumber(), c->referencePeriodStart().serialNumber(),
                                    c->referencePeriodEnd().serialNumber(), c->exCouponDate().serialNumber()});
        }
        out.addCase("leg: " + name, json::object(), expected);
    };
    dates("no ex-coupon period", [](CPILeg&) {});
    dates("empty ex-coupon period", [](CPILeg& l) { l.withExCouponPeriod(Period(), TARGET(), Preceding); });
    dates("ex-coupon period", [](CPILeg& l) { l.withExCouponPeriod(5 * Days, TARGET(), Preceding); });
    dates("ex-coupon months", [](CPILeg& l) { l.withExCouponPeriod(1 * Months, TARGET(), Unadjusted, true); });

    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        std::string message = "none";
        try {
            f();
        } catch (const Error& e) {
            message = e.what();
        }
        out.addCase("refused: " + name, json::object(), message);
    };
    refused("coupon without pricer", [&] { m.yoy(2015)->rate(); });
    refused("no pricer", [&] { m.yoy(2015)->setPricer(ext::shared_ptr<InflationCouponPricer>()); });
    refused("another kind of pricer", [&] { m.yoy(2015)->setPricer(ext::make_shared<CPICouponPricer>()); });
    refused("another kind of coupon", [&] { YoYInflationCouponPricer().initialize(*m.cpi(2015)); });
    refused("capped coupon without pricer", [&] { m.capped(2015, 0.02, 0.01)->rate(); });
    refused("cap below floor", [&] { m.capped(2015, 0.01, 0.02); });
    refused("pricer of the leg for the coupon under a capped one", [&] {
        const auto capped = ext::make_shared<CappedFlooredYoYInflationCoupon>(m.yoy(2015), 0.03);
        setCouponPricer(Leg{capped}, ext::make_shared<YoYInflationCouponPricer>(m.nominal));
        capped->rate();
    });
    refused("empty volatility of the yoy pricer",
            [&] { YoYInflationCouponPricer().setCapletVolatility(Handle<YoYOptionletVolatilitySurface>()); });
    refused("empty volatility of the cpi pricer",
            [&] { CPICouponPricer().setCapletVolatility(Handle<CPIVolatilitySurface>()); });
    const auto priced = [&](const auto& coupon, const auto& pricer, bool price) {
        pricer->initialize(*coupon);
        price ? pricer->capletPrice(0.02) : pricer->floorletRate(0.02);
    };
    refused("yoy caplet without curve", [&] { priced(m.yoy(2015), ext::make_shared<YoYInflationCouponPricer>(), true); });
    refused("yoy caplet without volatility",
            [&] { priced(m.yoy(2015), ext::make_shared<BlackYoYInflationCouponPricer>(m.nominal), true); });
    refused("yoy caplet without model",
            [&] { priced(m.yoy(2015), ext::make_shared<YoYInflationCouponPricer>(m.yoyVol(m.vol), m.nominal), false); });
    refused("cpi caplet without curve", [&] { priced(m.cpi(2015), ext::make_shared<CPICouponPricer>(), true); });
    refused("cpi caplet without volatility",
            [&] { priced(m.cpi(2015), ext::make_shared<CPICouponPricer>(m.nominal), false); });
    refused("cpi caplet without model",
            [&] { priced(m.cpi(2015), ext::make_shared<CPICouponPricer>(m.cpiVol(m.vol), m.nominal), false); });
    refused("schedule of a leg without tenor", [&] { leg([](CPILeg&) {}, false); });
    out.write();
    return 0;
}
