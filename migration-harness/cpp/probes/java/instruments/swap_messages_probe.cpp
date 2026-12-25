// migration-harness/cpp/probes/instruments/swap_messages_probe.cpp
// The errors of swaps and of what is built from them, and the plain values next to them.

#include <ql/version.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/inflationcouponpricer.hpp>
#include <ql/cashflows/simplecashflow.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/indexes/equityindex.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/instruments/bondforward.hpp>
#include <ql/instruments/bonds/btp.hpp>
#include <ql/instruments/bonds/fixedratebond.hpp>
#include <ql/instruments/callabilityschedule.hpp>
#include <ql/instruments/compositeinstrument.hpp>
#include <ql/instruments/cpiswap.hpp>
#include <ql/instruments/equitytotalreturnswap.hpp>
#include <ql/instruments/makecms.hpp>
#include <ql/instruments/makemultipleresetsswap.hpp>
#include <ql/instruments/makeois.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/instruments/yearonyearinflationswap.hpp>
#include <ql/instruments/zerocouponinflationswap.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct BareArguments : PricingEngine::arguments {
        void validate() const override {}
    };

    //! an engine that gives fixed results
    template <class S>
    struct Given : S::engine {
        void calculate() const override {
            this->results_.value = 3.0;
            this->results_.fairRate = 0.0123;
            this->results_.fairSpread = 0.0045;
        }
    };

    //! an instrument that is told whether it is expired
    struct Switch : Instrument {
        bool expired = true;
        bool isExpired() const override { return expired; }
        void performCalculations() const override { NPV_ = 2.0; }
    };

    struct Listener : Observer {
        int heard = 0;
        void update() override { ++heard; }
    };

    FixedVsFloatingSwap::arguments swapArguments(Size n) {
        FixedVsFloatingSwap::arguments a;
        a.fixedNominals = a.fixedCoupons = std::vector<Real>(n);
        a.fixedResetDates = a.fixedPayDates = std::vector<Date>(n);
        a.floatingNominals = a.floatingAccrualTimes = a.floatingSpreads = a.floatingCoupons = std::vector<Real>(n);
        a.floatingResetDates = a.floatingFixingDates = a.floatingPayDates = std::vector<Date>(n);
        return a;
    }

    YearOnYearInflationSwap::arguments yoyArguments(Size n) {
        YearOnYearInflationSwap::arguments a;
        a.nominal = 1.0;
        a.fixedCoupons = std::vector<Real>(n);
        a.fixedResetDates = a.fixedPayDates = std::vector<Date>(n);
        a.yoyAccrualTimes = a.yoySpreads = a.yoyCoupons = std::vector<Real>(n);
        a.yoyResetDates = a.yoyFixingDates = a.yoyPayDates = std::vector<Date>(n);
        return a;
    }

    json serials(const std::vector<Date>& dates) {
        json result = json::array();
        for (const auto& d : dates)
            result.push_back(d.serialNumber());
        return result;
    }

}

int main() {
    ReferenceWriter out("instruments/swap_messages", QL_VERSION, "swap_messages_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto given = [&](const std::string& name, const std::function<json()>& f) {
        try {
            out.addCase(name, json::object(), f());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), json{{"error", e.what()}});
        }
    };
    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        given(name, [&]() -> json { f(); return "no error"; });
    };
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const Handle<YieldTermStructure> noCurve;
    const auto euribor = ext::make_shared<Euribor6M>(curve);
    const Date start(18, September, 2015), end(18, September, 2018);
    const auto schedule = [&](const Period& tenor) {
        return Schedule(start, end, tenor, TARGET(), ModifiedFollowing, ModifiedFollowing, DateGeneration::Forward,
                        false);
    };
    const DayCounter thirty = Thirty360(Thirty360::BondBasis);

    // swaps of any two legs
    {
        const Leg one(1, ext::make_shared<SimpleCashFlow>(1.0, today + 100));
        Swap swap(one, one);
        refused("swap/sizes", [&] { Swap(std::vector<Leg>{one, one}, std::vector<bool>{true}); });
        refused("swap/leg", [&] { swap.leg(2); });
        refused("swap/payer", [&] { swap.payer(3); });
        refused("swap/leg npv", [&] { swap.legNPV(2); });
        refused("swap/leg bps", [&] { swap.legBPS(2); });
        refused("swap/start discounts", [&] { swap.startDiscounts(2); });
        refused("swap/end discounts", [&] { swap.endDiscounts(2); });
        refused("swap/argument type", [&] {
            BareArguments a;
            swap.setupArguments(&a);
        });
        refused("swap/arguments", [&] {
            Swap::arguments a;
            a.legs.resize(2);
            a.payer.resize(1);
            a.validate();
        });
        refused("swap/start of no legs", [&] { Swap(std::vector<Leg>(), std::vector<bool>()).startDate(); });
        refused("swap/maturity of no legs", [&] { Swap(std::vector<Leg>(), std::vector<bool>()).maturityDate(); });
        swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(noCurve));
        refused("swap/no curve", [&] { swap.NPV(); });
        swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(curve, false, today - 1));
        refused("swap/settlement date", [&] { swap.NPV(); });
        swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(curve, false, today + 1, today - 2));
        refused("swap/npv date", [&] { swap.NPV(); });
        given("swap/type", [&] {
            std::ostringstream s;
            s << Swap::Payer << " " << Swap::Receiver;
            return s.str();
        });
    }

    // fixed against floating
    refused("fixed/no index", [&] {
        VanillaSwap(Swap::Payer, 1.0, schedule(1 * Years), 0.02, thirty, schedule(6 * Months), nullptr, 0.0,
                    Actual360());
    });
    {
        using A = FixedVsFloatingSwap::arguments;
        const auto check = [&](const std::string& name, const std::function<void(A&)>& f) {
            refused("fixed/arguments/" + name, [&] {
                A a = swapArguments(2);
                f(a);
                a.validate();
            });
        };
        check("nothing wrong", [](A&) {});
        check("fixed nominals", [](A& a) { a.fixedNominals.resize(1); });
        check("fixed reset dates", [](A& a) { a.fixedResetDates.resize(1); });
        check("fixed coupons", [](A& a) { a.fixedCoupons.resize(1); });
        check("floating nominals", [](A& a) { a.floatingNominals.resize(1); });
        check("floating reset dates", [](A& a) { a.floatingResetDates.resize(1); });
        check("floating fixing dates", [](A& a) { a.floatingFixingDates.resize(1); });
        check("floating accrual times", [](A& a) { a.floatingAccrualTimes.resize(1); });
        check("floating spreads", [](A& a) { a.floatingSpreads.resize(1); });
        check("floating coupons", [](A& a) { a.floatingCoupons.resize(1); });
    }

    // inflation
    const auto hicp = ext::make_shared<EUHICP>();
    const auto yoyCurve = ext::make_shared<InterpolatedYoYInflationCurve<Linear>>(
        today, std::vector<Date>{Date(1, June, 2015), Date(1, June, 2020)}, std::vector<Rate>{0.02, 0.03}, Monthly,
        Actual365Fixed());
    const auto yoyIndex = ext::make_shared<YoYInflationIndex>(hicp, Handle<YoYInflationTermStructure>(yoyCurve));
    const auto blind = ext::make_shared<YoYInflationIndex>(hicp);
    const auto yoySwap = [&](const ext::shared_ptr<YoYInflationIndex>& index) {
        return ext::make_shared<YearOnYearInflationSwap>(Swap::Payer, 100.0, schedule(1 * Years), 0.02, thirty,
                                                         schedule(1 * Years), index, 3 * Months, CPI::Flat, 0.001,
                                                         Actual360(), TARGET());
    };
    {
        using A = YearOnYearInflationSwap::arguments;
        const auto check = [&](const std::string& name, const std::function<void(A&)>& f) {
            refused("yoy/arguments/" + name, [&] {
                A a = yoyArguments(2);
                f(a);
                a.validate();
            });
        };
        check("nothing wrong", [](A&) {});
        check("nominal", [](A& a) { a.nominal = Null<Real>(); });
        check("fixed reset dates", [](A& a) { a.fixedResetDates.resize(1); });
        check("fixed coupons", [](A& a) { a.fixedCoupons.resize(1); });
        check("yoy reset dates", [](A& a) { a.yoyResetDates.resize(1); });
        check("yoy fixing dates", [](A& a) { a.yoyFixingDates.resize(1); });
        check("yoy accrual times", [](A& a) { a.yoyAccrualTimes.resize(1); });
        check("yoy spreads", [](A& a) { a.yoySpreads.resize(1); });
        check("yoy coupons", [](A& a) { a.yoyCoupons.resize(1); });
        given("yoy/filled arguments", [&]() -> json {
            A a;
            yoySwap(yoyIndex)->setupArguments(&a);
            return {{"nominal", a.nominal},
                    {"type", int(a.type)},
                    {"fixed_reset_dates", serials(a.fixedResetDates)},
                    {"fixed_pay_dates", serials(a.fixedPayDates)},
                    {"fixed_coupons", a.fixedCoupons},
                    {"yoy_accrual_times", a.yoyAccrualTimes},
                    {"yoy_reset_dates", serials(a.yoyResetDates)},
                    {"yoy_fixing_dates", serials(a.yoyFixingDates)},
                    {"yoy_pay_dates", serials(a.yoyPayDates)},
                    {"yoy_spreads", a.yoySpreads},
                    {"yoy_coupons", a.yoyCoupons}};
        });
        given("yoy/coupons without a curve", [&]() -> json {
            A a;
            yoySwap(blind)->setupArguments(&a);
            json nulls = json::array();
            for (Real c : a.yoyCoupons)
                nulls.push_back(c == Null<Real>());
            return nulls;
        });
        given("yoy/results of the engine", [&]() -> json {
            const auto swap = yoySwap(yoyIndex);
            swap->setPricingEngine(ext::make_shared<Given<YearOnYearInflationSwap>>());
            return {swap->NPV(), swap->fairRate(), swap->fairSpread()};
        });
        refused("yoy/no leg results", [&] {
            const auto swap = yoySwap(yoyIndex);
            swap->setPricingEngine(ext::make_shared<Given<YearOnYearInflationSwap>>());
            swap->fixedLegNPV();
        });
    }
    {
        const auto cpiSwap = [&](const Schedule& floating, const Schedule& fixed) {
            return ext::make_shared<CPISwap>(Swap::Payer, 100.0, true, 0.001, Actual360(), floating,
                                             ModifiedFollowing, 2, euribor, 0.01, 100.0, thirty, fixed,
                                             ModifiedFollowing, 3 * Months, hicp, CPI::Flat);
        };
        refused("cpi/no float schedule", [&] { cpiSwap(Schedule(), schedule(1 * Years)); });
        refused("cpi/no fixed schedule", [&] { cpiSwap(schedule(6 * Months), Schedule()); });
        given("cpi/results of the engine", [&]() -> json {
            const auto swap = cpiSwap(schedule(6 * Months), schedule(1 * Years));
            swap->setPricingEngine(ext::make_shared<Given<CPISwap>>());
            return {swap->NPV(), swap->fairRate(), swap->fairSpread()};
        });
    }
    {
        // a Saturday, the last one of the month
        const Date maturity(31, October, 2020);
        const std::vector<std::pair<std::string, BusinessDayConvention>> conventions = {
            {"Following", Following}, {"ModifiedFollowing", ModifiedFollowing}, {"Preceding", Preceding},
            {"Unadjusted", Unadjusted}};
        for (const auto& fixed : conventions)
            for (const auto& inflation : conventions)
                for (bool ownCalendar : {false, true})
                    given("zero/dates/" + fixed.first + "/" + inflation.first + (ownCalendar ? "/own" : "/none"),
                          [&]() -> json {
                              ZeroCouponInflationSwap swap(Swap::Payer, 100.0, start, maturity, TARGET(),
                                                           fixed.second, Actual365Fixed(), 0.02, hicp, 3 * Months,
                                                           CPI::Flat, false,
                                                           ownCalendar ? Calendar(NullCalendar()) : Calendar(),
                                                           inflation.second);
                              return {swap.fixedLeg()[0]->date().serialNumber(),
                                      swap.inflationLeg()[0]->date().serialNumber()};
                          });
        const auto zero = [&](const Period& lag, CPI::InterpolationType interpolation) {
            ZeroCouponInflationSwap(Swap::Payer, 100.0, start, maturity, TARGET(), Following, Actual365Fixed(), 0.02,
                                    hicp, lag, interpolation);
        };
        refused("zero/linear lag", [&] { zero(1 * Months, CPI::Linear); });
        refused("zero/flat lag", [&] { zero(2 * Weeks, CPI::Flat); });
        refused("zero/fixed leg bps", [&] {
            ZeroCouponInflationSwap swap(Swap::Payer, 100.0, start, maturity, TARGET(), Following, Actual365Fixed(),
                                         0.02, hicp, 3 * Months, CPI::Flat);
            struct NoDiscounts : Swap::engine {
                void calculate() const override { results_.value = 1.0; }
            };
            swap.setPricingEngine(ext::make_shared<NoDiscounts>());
            swap.fixedLegBPS();
        });
    }

    // the total return of an equity index
    {
        const auto equity = ext::make_shared<EquityIndex>("eqIndex", TARGET(), EURCurrency(), curve);
        const Schedule bare(std::vector<Date>{start, Date(18, March, 2016)}, Calendar());
        const auto total = [&](Real nominal, const Schedule& s, const Calendar& payment) {
            return EquityTotalReturnSwap(Swap::Payer, nominal, s, equity, euribor, Actual360(), 0.0, 1.0, payment);
        };
        refused("equity/negative nominal", [&] { total(-1.0, schedule(6 * Months), Calendar()); });
        refused("equity/no calendar", [&] { total(1.0, bare, Calendar()); });
        given("equity/payment calendar", [&] {
            return total(1.0, bare, TARGET()).equityLeg()[0]->date().serialNumber();
        });
        given("equity/calendar of the schedule", [&] {
            return total(1.0, schedule(6 * Months), Calendar()).equityLeg()[0]->date().serialNumber();
        });
    }

    // composite instruments
    {
        CompositeInstrument composite;
        refused("composite/none", [&] { composite.add(nullptr); });
        const auto component = ext::make_shared<Switch>();
        composite.add(component, 2.0);
        Listener listener;
        listener.registerWith(ext::shared_ptr<Observable>(&composite, [](Observable*) {}));
        given("composite/expired", [&] { return composite.NPV(); });
        component->expired = false;
        component->update();
        given("composite/heard", [&] { return listener.heard; });
        given("composite/alive", [&] { return composite.NPV(); });
        listener.unregisterWithAll();
    }

    // CMS swaps
    {
        const auto swapIndex = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve);
        const auto blindIndex = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, noCurve);
        refused("cms/no spread", [&] {
            ext::shared_ptr<Swap> swap = MakeCms(5 * Years, swapIndex, euribor, Null<Spread>());
        });
        refused("cms/at the money without an Ibor curve", [&] {
            ext::shared_ptr<Swap> swap =
                MakeCms(5 * Years, swapIndex, ext::make_shared<Euribor6M>()).withAtmSpread();
        });
        refused("cms/at the money without a swap curve",
                [&] { ext::shared_ptr<Swap> swap = MakeCms(5 * Years, blindIndex, euribor).withAtmSpread(); });
        refused("cms/at the money without a pricer",
                [&] { ext::shared_ptr<Swap> swap = MakeCms(5 * Years, swapIndex, euribor).withAtmSpread(); });
        refused("cms/swap without a curve",
                [&] { ext::shared_ptr<Swap> swap = MakeCms(5 * Years, blindIndex, euribor); });
        refused("cms/value without a curve", [&] {
            ext::shared_ptr<Swap> swap = MakeCms(5 * Years, blindIndex, euribor);
            swap->NPV();
        });
    }

    // baskets of BTPs and callable bonds
    {
        const auto btp = ext::make_shared<BTP>(Date(1, March, 2022), 0.05);
        const auto quote = Handle<Quote>(ext::make_shared<SimpleQuote>(101.0));
        using B = std::vector<ext::shared_ptr<BTP>>;
        using Q = std::vector<Handle<Quote>>;
        refused("btp/none", [&] { RendistatoBasket(B(), {}, Q()); });
        refused("btp/outstandings", [&] { RendistatoBasket(B{btp}, {1.0, 2.0}, Q{quote}); });
        refused("btp/quotes", [&] { RendistatoBasket(B{btp}, {1.0}, Q{quote, quote}); });
        refused("btp/negative outstanding",
                [&] { RendistatoBasket(B{btp, btp}, {1.0, -1.0}, Q{quote, quote}); });
        given("btp/weights", [&]() -> json {
            return {RendistatoBasket(B{btp, btp}, {1.0, 3.0}, Q{quote, quote}).weights(),
                    RendistatoBasket(B{btp, btp}, {0.0, 0.0}, Q{quote, quote}).weights()};
        });
        refused("call/price", [&] { Callability(Bond::Price(), Callability::Call, today).price().amount(); });
        json occurred = json::array();
        for (int days : {-1, 0, 1})
            for (bool setting : {false, true}) {
                Settings::instance().includeReferenceDateEvents() = setting;
                const Callability c(Bond::Price(100.0, Bond::Price::Clean), Callability::Call, today + days);
                occurred.push_back({days, setting, c.hasOccurred(), c.hasOccurred(today), c.hasOccurred(today, true),
                                    c.hasOccurred(today, false)});
            }
        Settings::instance().includeReferenceDateEvents() = false;
        out.addCase("call/occurred", json::object(), occurred);
    }

    // forwards on bonds
    {
        const auto bond = ext::make_shared<FixedRateBond>(2, 100.0,
                                                          Schedule(Date(18, March, 2015), Date(18, March, 2020),
                                                                   6 * Months, TARGET(), Following, Following,
                                                                   DateGeneration::Forward, false),
                                                          std::vector<Rate>{0.05}, thirty);
        bond->setPricingEngine(ext::make_shared<DiscountingBondEngine>(curve));
        const Handle<YieldTermStructure> income(ext::make_shared<FlatForward>(today, 0.01, Actual365Fixed()));
        const auto forward = [&](const Date& delivery, const Handle<YieldTermStructure>& discount,
                                 const Handle<YieldTermStructure>& other) {
            return ext::make_shared<BondForward>(start, delivery, Position::Long, 95.0, 2, Actual365Fixed(), TARGET(),
                                                 Following, bond, discount, other);
        };
        const auto values = [&](const ext::shared_ptr<BondForward>& f) -> json {
            return {{"forward_value", f->forwardValue()},
                    {"clean_forward_price", f->cleanForwardPrice()},
                    {"npv", f->NPV()},
                    {"spot_income", f->spotIncome(income)},
                    {"implied_yield", f->impliedYield(105.0, 107.0, today, Simple, Actual365Fixed()).rate()}};
        };
        const Date beforeCoupon(1, February, 2016), afterCoupon(1, June, 2016);
        given("forward/two curves", [&] { return values(forward(afterCoupon, curve, income)); });
        given("forward/no income, no curve for it", [&]() -> json {
            const auto f = forward(beforeCoupon, curve, noCurve);
            return {{"forward_value", f->forwardValue()}, {"npv", f->NPV()}};
        });
        refused("forward/income but no curve for it", [&] { forward(afterCoupon, curve, noCurve)->NPV(); });
        refused("forward/no discount curve", [&] { forward(afterCoupon, noCurve, income)->NPV(); });
        refused("forward/valuation date", [&] { forward(afterCoupon, curve, income)->valuationDate(); });
        refused("forward/error estimate", [&] { forward(afterCoupon, curve, income)->errorEstimate(); });
        refused("forward/strike", [&] {
            BondForward(start, afterCoupon, Position::Long, -1.0, 2, Actual365Fixed(), TARGET(), Following, bond);
        });
    }
    // what a swap takes when an argument is left empty, and swaps made without a curve
    {
        const auto estr = ext::make_shared<Estr>(curve);
        const auto monthly = ext::make_shared<Euribor1M>(curve);
        const auto describe = [](FixedVsFloatingSwap& swap) {
            json pay = json::array(), counters = json::array();
            for (const Leg& leg : swap.legs()) {
                for (const auto& c : leg)
                    pay.push_back(c->date().serialNumber());
                counters.push_back(ext::dynamic_pointer_cast<Coupon>(leg[0])->dayCounter().name());
            }
            return json{{"dates", pay}, {"day counters", counters}, {"fixed", swap.fixedDayCount().name()},
                        {"convention", swap.paymentConvention()}, {"rate", swap.fairRate()}};
        };
        const auto engine = ext::make_shared<DiscountingSwapEngine>(curve);
        given("defaults/vanilla", [&]() -> json {
            VanillaSwap swap(Swap::Payer, 100.0, schedule(1 * Years), 0.02, DayCounter(), schedule(6 * Months),
                             euribor, 0.001, DayCounter());
            swap.setPricingEngine(engine);
            return describe(swap);
        });
        given("defaults/overnight", [&]() -> json {
            OvernightIndexedSwap swap(Swap::Payer, 100.0, schedule(1 * Years), 0.02, DayCounter(), estr, 0.001, 3,
                                      Following, Calendar());
            swap.setPricingEngine(engine);
            return describe(swap);
        });
        given("defaults/multiple resets", [&]() -> json {
            MultipleResetsSwap swap(Swap::Payer, 100.0, schedule(1 * Years), 0.02, DayCounter(),
                                    schedule(1 * Months), monthly, 3, 0.001, RateAveraging::Compound,
                                    ext::nullopt, 3, Calendar());
            swap.setPricingEngine(engine);
            return describe(swap);
        });
        const auto blind = ext::make_shared<Euribor6M>();
        const auto blindMonthly = ext::make_shared<Euribor1M>();
        const auto blindEstr = ext::make_shared<Estr>();
        const Period five = 5 * Years;
        refused("makers/vanilla without a curve", [&] {
            ext::shared_ptr<VanillaSwap>(MakeVanillaSwap(five, blind, 0.02))->NPV(); });
        refused("makers/overnight without a curve", [&] {
            ext::shared_ptr<OvernightIndexedSwap>(MakeOIS(five, blindEstr, 0.02))->NPV(); });
        refused("makers/multiple resets without a curve", [&] {
            ext::shared_ptr<MultipleResetsSwap>(MakeMultipleResetsSwap(five, blindMonthly, 3).withFixedRate(0.02))->NPV(); });
        refused("makers/vanilla without a curve and a rate", [&] {
            ext::shared_ptr<VanillaSwap>(MakeVanillaSwap(five, blind)); });
        refused("makers/overnight without a curve and a rate", [&] {
            ext::shared_ptr<OvernightIndexedSwap>(MakeOIS(five, blindEstr)); });
        refused("makers/multiple resets without a curve and a rate", [&] {
            ext::shared_ptr<MultipleResetsSwap>(MakeMultipleResetsSwap(five, blindMonthly, 3)); });
    }
    out.write();
    return 0;
}
