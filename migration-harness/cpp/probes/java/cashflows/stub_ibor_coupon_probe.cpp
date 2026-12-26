// migration-harness/cpp/probes/cashflows/stub_ibor_coupon_probe.cpp
// Which indices an irregular Ibor coupon fixes on, with their weights, what such a coupon pays, and what the
// selection, the weighted index and the leg refuse.

#include <ql/version.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/stubiborcoupon.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/currencies/america.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/bespokecalendar.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>
#include <functional>
#include <sstream>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    typedef ext::shared_ptr<IborIndex> IndexPtr;

    json described(const StubIborCoupon& c) {
        const auto index = ext::dynamic_pointer_cast<StubIborCoupon::WeightedIndex>(c.iborIndex());
        json components = json::array();
        for (const auto& component : index->components())
            components.push_back({{"index", component.first->name()}, {"weight", component.second}});
        std::ostringstream tenor;
        tenor << io::short_period(index->tenor());
        return {{"components", components},
                {"name", index->name()},
                {"family", index->familyName()},
                {"tenor", tenor.str()},
                {"fixingDate", c.fixingDate().serialNumber()},
                {"valueDate", c.fixingValueDate().serialNumber()},
                {"maturityDate", c.fixingMaturityDate().serialNumber()},
                {"endDate", c.fixingEndDate().serialNumber()},
                {"spanningTime", c.spanningTime()},
                {"hasFixed", c.hasFixed()},
                {"indexFixing", c.indexFixing()},
                {"rate", c.rate()},
                {"amount", c.amount()}};
    }
}

int main() {
    ReferenceWriter out("cashflows/stub_ibor_coupon", QL_VERSION, "stub_ibor_coupon_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto curve = [&](Rate r) {
        return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, Actual365Fixed()));
    };
    const auto euribor = [&](const Period& tenor, Rate r) { return IndexPtr(ext::make_shared<Euribor>(tenor, curve(r))); };
    const IndexPtr m1 = euribor(1 * Months, 0.01), m2 = euribor(2 * Months, 0.015), m3 = euribor(3 * Months, 0.02),
                m6 = euribor(6 * Months, 0.03);
    const std::vector<IndexPtr> candidates = {m3, m1, m6, m2}; // the order does not matter
    const Date start(30, October, 2015);

    const auto pricer = [](bool indexed) {
        return ext::make_shared<BlackIborCouponPricer>(Handle<OptionletVolatilityStructure>(),
                                                       BlackIborCouponPricer::Black76,
                                                       Handle<Quote>(ext::make_shared<SimpleQuote>(1.0)), indexed);
    };
    const auto stub = [&](const StubIndexSelection& selection, const Date& from, const Date& to, Natural fixingDays = 2) {
        auto coupon = ext::make_shared<StubIborCoupon>(to, 100.0, from, to, fixingDays, selection, 1.5, 0.001);
        coupon->setPricer(pricer(true));
        return coupon;
    };

    for (auto convention : {StubIndexSelection::ClosestIndex, StubIndexSelection::Interpolated})
        for (const Date& end : {Date(6, November, 2015), Date(30, November, 2015), Date(14, December, 2015),
                                Date(15, December, 2015), Date(16, December, 2015), Date(30, December, 2015),
                                Date(20, January, 2016), Date(29, January, 2016), Date(15, March, 2016),
                                Date(29, April, 2016), Date(1, June, 2016)}) {
            const std::string name = std::string("coupon: ") +
                                     (convention == StubIndexSelection::ClosestIndex ? "closest " : "interpolated ") +
                                     std::to_string(end.serialNumber());
            const json inputs = {{"end", end.serialNumber()},
                                 {"closest", convention == StubIndexSelection::ClosestIndex}};
            try {
                out.addCase(name, inputs, described(*stub({convention, candidates}, start, end)));
            } catch (const Error& e) {
                out.addCase(name, inputs, e.what());
            }
        }

    // 30 December is 30 days after the maturity of one month and 30 days before that of three: the shorter one wins.
    out.addCase("tie", json::object(),
                described(*stub({StubIndexSelection::ClosestIndex, {m3, m1}}, start, Date(30, December, 2015))));

    // Par coupons would forecast to the end of the accrual period; a stub coupon never does.
    {
        auto coupon = stub({StubIndexSelection::Interpolated, candidates}, start, Date(20, January, 2016));
        coupon->setPricer(pricer(false));
        out.addCase("par pricer", json::object(), described(*coupon));
        const Handle<OptionletVolatilityStructure> vol(
            ext::make_shared<ConstantOptionletVolatility>(today, TARGET(), Following, 0.2, Actual365Fixed()));
        BlackIborCouponPricer black(vol);
        black.initialize(*coupon);
        json prices = {{"capletRate", black.capletRate(0.02)}, {"floorletRate", black.floorletRate(0.02)}};
        try {
            black.swapletPrice();
        } catch (const Error& e) {
            prices["swapletPrice"] = e.what();
        }
        out.addCase("optionlets", json::object(), prices);
    }

    // A leg: every kind of coupon keeps what the schedule and the builder gave it.
    {
        const Schedule schedule({Date(30, October, 2015), Date(14, December, 2015), Date(14, March, 2016),
                                 Date(14, June, 2016), Date(22, July, 2016)},
                                TARGET(), ModifiedFollowing, ModifiedFollowing, 3 * Months, DateGeneration::Backward,
                                false, {false, true, true, false});
        const auto leg = [&](const std::vector<Real>& gearings) {
            return Leg(IborLeg(schedule, m3)
                           .withNotionals({100.0, 90.0, 80.0, 70.0})
                           .withGearings(gearings)
                           .withSpreads({0.001, 0.002, 0.003, 0.004})
                           .withPaymentDayCounter(Actual365Fixed())
                           .withPaymentLag(2)
                           .withPaymentCalendar(TARGET())
                           .withExCouponPeriod(5 * Days, TARGET(), Preceding)
                           .withIndexedCoupons()
                           .withStubIndexSelection({StubIndexSelection::Interpolated, {m1, m2, m3}}));
        };
        const auto rows = [&](const Leg& l) {
            json result = json::array();
            for (const auto& c : l) {
                const auto coupon = ext::dynamic_pointer_cast<Coupon>(c);
                const auto ibor = ext::dynamic_pointer_cast<IborCoupon>(c);
                result.push_back({{"stub", ext::dynamic_pointer_cast<StubIborCoupon>(c) != nullptr},
                                  {"index", ibor ? ibor->iborIndex()->name() : "none"},
                                  {"date", c->date().serialNumber()},
                                  {"nominal", coupon->nominal()},
                                  {"accrualStart", coupon->accrualStartDate().serialNumber()},
                                  {"accrualEnd", coupon->accrualEndDate().serialNumber()},
                                  {"referenceStart", coupon->referencePeriodStart().serialNumber()},
                                  {"referenceEnd", coupon->referencePeriodEnd().serialNumber()},
                                  {"exCouponDate", coupon->exCouponDate().serialNumber()},
                                  {"dayCounter", coupon->dayCounter().name()},
                                  {"rate", coupon->rate()},
                                  {"amount", c->amount()}});
            }
            return result;
        };
        out.addCase("leg", json::object(), rows(leg({1.1, 1.2, 1.3, 1.4})));
        out.addCase("leg that starts with a fixed coupon", json::object(), rows(leg({0.0, 1.2, 1.3, 1.4})));
    }

    // The weighted index by itself: past fixings, one missing, and a component that has fixed today.
    {
        StubIborCoupon::WeightedIndex index({{m1, 0.25}, {m3, 0.75}});
        const Date yesterday(15, September, 2015);
        m1->addFixing(yesterday, 0.04);
        const bool missing = index.pastFixing(yesterday) == Null<Real>();
        m3->addFixing(yesterday, 0.06);
        const Real past = index.fixing(yesterday), forecast = index.fixing(today);
        m1->addFixing(today, 0.05);
        const Real oneToday = index.fixing(today);
        json expected = {{"missing", missing},
                         {"past", past},
                         {"forecast", forecast},
                         {"oneToday", oneToday},
                         {"name", index.name()},
                         {"maturityDate", index.maturityDate(start).serialNumber()},
                         {"nativeFixings", index.allowsNativeFixings()}};
        m1->clearFixings();
        m3->clearFixings();
        out.addCase("weighted index", json::object(), expected);
    }

    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        std::string message = "none";
        try {
            f();
        } catch (const Error& e) {
            message = e.what();
        }
        out.addCase("refused: " + name, json::object(), message);
    };
    const auto custom = [&](const std::string& family, Natural fixingDays, const Currency& currency,
                            const Calendar& calendar, const DayCounter& dayCounter) {
        return IndexPtr(ext::make_shared<IborIndex>(family, 1 * Months, fixingDays, currency, calendar, ModifiedFollowing,
                                                 false, dayCounter, curve(0.01)));
    };
    const Date end(20, January, 2016);
    const auto interpolated = [](const std::vector<IndexPtr>& indices) {
        return StubIndexSelection(StubIndexSelection::Interpolated, indices);
    };

    refused("selection without indices", [&] { interpolated({}); });
    refused("selection with a null index", [&] { interpolated({m1, nullptr}); });
    refused("coupon with an empty selection", [&] { stub(StubIndexSelection(), start, end); });
    refused("coupon in arrears", [&] {
        StubIborCoupon(end, 100.0, start, end, 2, interpolated({m1, m3}), 1.0, 0.0, Date(), Date(), DayCounter(), true);
    });
    refused("coupon that starts on a holiday", [&] { stub(interpolated({m1, m3}), start + 1, end); });
    refused("coupon with other fixing days", [&] { stub(interpolated({m1, m3}), start, end, 1); });
    refused("coupon without a gearing", [&] {
        StubIborCoupon(end, 100.0, start, end, 2, interpolated({m1, m3}), 0.0);
    });
    refused("duplicate maturities", [&] { stub(interpolated({m1, m3, m1}), start, end); });
    refused("duplicate maturities, closest", [&] {
        stub({StubIndexSelection::ClosestIndex, {m1, m3, m1}}, start, end);
    });
    refused("end before the maturities", [&] { stub(interpolated({m1, m3}), start, start + 7); });
    refused("end after the maturities", [&] { stub(interpolated({m1, m3}), start, Date(29, April, 2016)); });
    // The candidates are asked for the fixing date by the calendar of the first of them, which has one holiday more
    // than that of the second. The coupon takes the second and with it the calendar without the holiday.
    refused("fixing date by another calendar", [&] {
        BespokeCalendar other("other");
        other.addWeekend(Saturday);
        other.addWeekend(Sunday);
        other.addHoliday(Date(28, October, 2015));
        const IndexPtr first = custom("First", 2, EURCurrency(), other, Actual360());
        const IndexPtr second = IndexPtr(ext::make_shared<IborIndex>("Second", 3 * Months, 3, EURCurrency(), WeekendsOnly(),
                                                               ModifiedFollowing, false, Actual360(), curve(0.01)));
        stub({StubIndexSelection::ClosestIndex, {first, second}}, start, end);
    });

    refused("weighted index without components", [] { StubIborCoupon::WeightedIndex({}); });
    refused("weighted index with other fixing days", [&] {
        StubIborCoupon::WeightedIndex({{m3, 0.5}, {custom("Other", 0, EURCurrency(), TARGET(), Actual360()), 0.5}});
    });
    refused("weighted index with another calendar", [&] {
        StubIborCoupon::WeightedIndex({{m3, 0.5}, {custom("Other", 2, EURCurrency(), NullCalendar(), Actual360()), 0.5}});
    });
    refused("weighted index with another day counter", [&] {
        StubIborCoupon::WeightedIndex({{m3, 0.5}, {custom("Other", 2, EURCurrency(), TARGET(), Actual365Fixed()), 0.5}});
    });
    refused("weighted index with another currency", [&] {
        StubIborCoupon::WeightedIndex({{m3, 0.5}, {custom("Other", 2, USDCurrency(), TARGET(), Actual360()), 0.5}});
    });
    refused("clone", [&] { StubIborCoupon::WeightedIndex({{m1, 0.5}, {m3, 0.5}}).clone(curve(0.01)); });
    refused("fixing of a weighted index", [&] {
        StubIborCoupon::WeightedIndex({{m1, 0.5}, {m3, 0.5}}).addFixing(today, 0.01);
    });
    refused("missing fixing", [&] { StubIborCoupon::WeightedIndex({{m1, 0.5}, {m3, 0.5}}).fixing(today - 1); });
    refused("missing component fixing today", [&] {
        Settings::instance().enforcesTodaysHistoricFixings() = true;
        try {
            StubIborCoupon::WeightedIndex({{m1, 0.5}, {m3, 0.5}}).fixing(today);
        } catch (...) {
            Settings::instance().enforcesTodaysHistoricFixings() = false;
            throw;
        }
    });

    const Schedule irregular({start, end}, TARGET(), ModifiedFollowing, ModifiedFollowing, 3 * Months,
                             DateGeneration::Backward, false, {false});
    const StubIndexSelection selection = interpolated({m1, m3});
    const auto build = [](const IborLeg& leg) { const Leg built = leg; };
    refused("leg with caps", [&] {
        build(IborLeg(irregular, m3).withNotionals(100.0).withCaps(0.03).withIndexedCoupons()
                  .withStubIndexSelection(selection));
    });
    refused("leg with floors", [&] {
        build(IborLeg(irregular, m3).withNotionals(100.0).withFloors(0.03).withIndexedCoupons()
                  .withStubIndexSelection(selection));
    });
    refused("leg in arrears", [&] {
        build(IborLeg(irregular, m3).withNotionals(100.0).inArrears().withIndexedCoupons()
                  .withStubIndexSelection(selection));
    });
    refused("leg with par coupons", [&] {
        build(IborLeg(irregular, m3).withNotionals(100.0).withAtParCoupons().withStubIndexSelection(selection));
    });
    refused("leg with the default coupons", [&] {
        build(IborLeg(irregular, m3).withNotionals(100.0).withStubIndexSelection(selection));
    });
    refused("leg with a list of dates", [&] {
        build(IborLeg(Schedule({start, end}), m3).withNotionals(100.0).withIndexedCoupons()
                  .withStubIndexSelection(selection));
    });
    refused("leg with caps and an empty selection", [&] {
        build(IborLeg(irregular, m3).withNotionals(100.0).withCaps(0.03).withStubIndexSelection(StubIndexSelection()));
    });

    out.write();
    return 0;
}
