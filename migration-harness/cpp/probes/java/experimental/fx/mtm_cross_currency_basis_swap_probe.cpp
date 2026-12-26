// migration-harness/cpp/probes/java/experimental/fx/mtm_cross_currency_basis_swap_probe.cpp
// Reference values for the FX-reset cash flows, MtMCrossCurrencyBasisSwap and its discounting engine.
//
//   "swap/..."        each argument of the swap and of the engine off its default: flows, results and inspectors
//   "coupon/..."      FxResetCoupon over an Ibor and an overnight coupon
//   "pricer/..."      FX rates of the past, of today and of the future
//   "convention/..."  fixing and value dates
//   "forwards/..."    what the objects pass on to their observers
//   "error/..."       what they refuse

#include <ql/version.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/cashflows/simplecashflow.hpp>
#include <ql/cashflows/stubiborcoupon.hpp>
#include <ql/currencies/america.hpp>
#include <ql/currencies/asia.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/currencies/exchangeratemanager.hpp>
#include <ql/experimental/fx/discountingmtmcrosscurrencybasisswapengine.hpp>
#include <ql/experimental/fx/fxresetcashflows.hpp>
#include <ql/experimental/fx/mtmcrosscurrencybasisswap.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/pricingengines/swap/discountingconstnotionalcrosscurrencyswapengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    using Swp = MtMCrossCurrencyBasisSwap;

    const Date today(28, January, 2026);

    struct Overnight {
        bool compoundSpread = false;
        Natural lookback = Null<Natural>();
        bool shift = false;
        Natural lockout = 0;
        bool simple = false;
    };

    struct Config {
        std::string name;
        bool payBase = true;
        bool resetBase = false;
        bool overnight = false;
        Date start = Date(30, January, 2026), end = Date(29, September, 2027);
        Natural fixingDays = 0;
        std::string calendar = "none"; // target or us
        Integer baseLag = 0, quoteLag = 0;
        BusinessDayConvention baseConvention = Following, quoteConvention = Following;
        Overnight base, quote;
        bool telescopic = false;
        std::optional<bool> indexed;
        std::string baseStub = "none", quoteStub = "none"; // closest or interpolated
        bool domesticBase = false;
        std::optional<bool> include;
        Date settlement, npvDate, fxDate;
        bool unadjusted = false;
    };

    json serial(const Date& d) { return d == Date() ? json(nullptr) : json(d.serialNumber()); }
    json real(Real x) { return x == Null<Real>() ? json(nullptr) : json(x); }
    json flag(const std::optional<bool>& b) { return b ? json(*b) : json(nullptr); }

    json options(const Overnight& o) {
        return json{{"compound_spread", o.compoundSpread},
                    {"lookback_days", o.lookback == Null<Natural>() ? json(nullptr) : json(o.lookback)},
                    {"observation_shift", o.shift},
                    {"lockout_days", o.lockout},
                    {"simple", o.simple}};
    }

    json inputs(const Config& c) {
        return json{{"pay_base", c.payBase},
                    {"reset_base", c.resetBase},
                    {"overnight", c.overnight},
                    {"start", serial(c.start)},
                    {"end", serial(c.end)},
                    {"fixing_days", c.fixingDays},
                    {"calendar", c.calendar},
                    {"lags", {c.baseLag, c.quoteLag}},
                    {"conventions", {int(c.baseConvention), int(c.quoteConvention)}},
                    {"base", options(c.base)},
                    {"quote", options(c.quote)},
                    {"telescopic", c.telescopic},
                    {"indexed", flag(c.indexed)},
                    {"stubs", {c.baseStub, c.quoteStub}},
                    {"domestic_base", c.domesticBase},
                    {"include", flag(c.include)},
                    {"settlement", serial(c.settlement)},
                    {"npv_date", serial(c.npvDate)},
                    {"fx_date", serial(c.fxDate)},
                    {"unadjusted", c.unadjusted}};
    }

    struct Market {
        ext::shared_ptr<YieldTermStructure> eur, usd;
        ext::shared_ptr<SimpleQuote> spot = ext::make_shared<SimpleQuote>(1.17); // USD per EUR
        ext::shared_ptr<IborIndex> euribor, libor;
        ext::shared_ptr<OvernightIndex> estr, sofr;

        Market() {
            const auto curve = [](Rate r1, Rate r2, Rate r3) {
                return ext::make_shared<ZeroCurve>(std::vector<Date>{today, today + 3 * Years, today + 40 * Years},
                                                   std::vector<Rate>{r1, r2, r3}, Actual365Fixed());
            };
            eur = curve(0.010, 0.025, 0.040);
            usd = curve(0.030, 0.035, 0.045);
            euribor = ext::make_shared<Euribor>(3 * Months, handle(eur));
            libor = ext::make_shared<USDLibor>(3 * Months, handle(usd));
            estr = ext::make_shared<Estr>(handle(eur));
            sofr = ext::make_shared<Sofr>(handle(usd));
        }

        static Handle<YieldTermStructure> handle(const ext::shared_ptr<YieldTermStructure>& c) {
            return Handle<YieldTermStructure>(c);
        }

        StubIndexSelection selection(const std::string& kind, bool american) const {
            if (kind == "none")
                return StubIndexSelection();
            std::vector<ext::shared_ptr<IborIndex>> indices;
            for (Integer months : {1, 3}) {
                if (american)
                    indices.push_back(ext::make_shared<USDLibor>(months * Months, handle(usd)));
                else
                    indices.push_back(ext::make_shared<Euribor>(months * Months, handle(eur)));
            }
            return StubIndexSelection(
                kind == "closest" ? StubIndexSelection::ClosestIndex : StubIndexSelection::Interpolated, indices);
        }

        // the base leg is in euros, the quote leg in dollars
        ext::shared_ptr<Swp> swap(const Config& c, Real baseNominal = 100.0, Real quoteNominal = 118.0) const {
            const Calendar us = UnitedStates(UnitedStates::GovernmentBond);
            const auto schedule = [&](const Period& tenor, const Calendar& calendar) {
                return Schedule(c.start, c.end, tenor, calendar, c.unadjusted ? Unadjusted : ModifiedFollowing,
                                c.unadjusted ? Unadjusted : Following, DateGeneration::Backward, false);
            };
            const Calendar fixing = c.calendar == "none" ? Calendar() : c.calendar == "us" ? us : Calendar(TARGET());
            const ext::shared_ptr<IborIndex> base = c.overnight ? ext::shared_ptr<IborIndex>(estr) : euribor;
            const ext::shared_ptr<IborIndex> quote = c.overnight ? ext::shared_ptr<IborIndex>(sofr) : libor;
            const auto averaging = [](const Overnight& o) {
                return o.simple ? RateAveraging::Simple : RateAveraging::Compound;
            };
            return ext::make_shared<Swp>(
                c.payBase ? Swp::PayFxBaseCurrency : Swp::ReceiveFxBaseCurrency, baseNominal, EURCurrency(),
                schedule(3 * Months, TARGET()), base, 0.0015, 1.1, quoteNominal, USDCurrency(),
                schedule((c.overnight ? 6 : 3) * Months, us), quote, 0.0005, 0.9, c.resetBase, c.fixingDays, fixing,
                c.baseLag, c.quoteLag, c.baseConvention, c.quoteConvention, c.base.compoundSpread, c.base.lookback,
                c.base.shift, c.base.lockout, averaging(c.base), c.quote.compoundSpread, c.quote.lookback,
                c.quote.shift, c.quote.lockout, averaging(c.quote), c.telescopic, c.indexed,
                selection(c.baseStub, false), selection(c.quoteStub, true));
        }

        // the quote of the spot is always in units of the domestic currency
        Real spotFor(bool domesticBase) const { return domesticBase ? 1.0 / spot->value() : spot->value(); }

        ext::shared_ptr<PricingEngine> engine(const Config& c) const {
            const Handle<Quote> fx = makeQuoteHandle(spotFor(c.domesticBase));
            if (c.domesticBase)
                return ext::make_shared<DiscountingMtMCrossCurrencyBasisSwapEngine>(
                    EURCurrency(), handle(eur), USDCurrency(), handle(usd), fx, c.include, c.settlement, c.npvDate,
                    c.fxDate);
            return ext::make_shared<DiscountingMtMCrossCurrencyBasisSwapEngine>(
                USDCurrency(), handle(usd), EURCurrency(), handle(eur), fx, c.include, c.settlement, c.npvDate,
                c.fxDate);
        }

        ext::shared_ptr<DiscountingFxResetPricer> pricer(bool resetBase, const Date& settle = Date()) const {
            if (resetBase)
                return ext::make_shared<DiscountingFxResetPricer>(USDCurrency(), EURCurrency(), handle(usd),
                                                                  handle(eur), Handle<Quote>(spot), false, settle);
            return ext::make_shared<DiscountingFxResetPricer>(EURCurrency(), USDCurrency(), handle(eur), handle(usd),
                                                              Handle<Quote>(spot), true, settle);
        }
    };

    json reset(const std::optional<FxReset>& r) {
        return r ? json::array({serial(r->fixingDate()), serial(r->valueDate())}) : json(nullptr);
    }

    json flows(const Leg& leg) {
        json rows = json::array();
        for (const auto& cf : leg) {
            json row{{"date", serial(cf->date())}, {"amount", cf->amount()}};
            if (const auto c = ext::dynamic_pointer_cast<FxResetCoupon>(cf)) {
                row["kind"] = "reset coupon";
                row["reset"] = reset(c->fxReset());
            } else if (const auto e = ext::dynamic_pointer_cast<FxResetNotionalExchange>(cf)) {
                row["kind"] = "reset exchange";
                row["previous"] = reset(e->previousReset());
                row["current"] = reset(e->currentReset());
            } else if (ext::dynamic_pointer_cast<Coupon>(cf)) {
                row["kind"] = "coupon";
            } else {
                row["kind"] = "exchange";
            }
            if (const auto c = ext::dynamic_pointer_cast<Coupon>(cf)) {
                row["nominal"] = c->nominal();
                row["rate"] = c->rate();
            }
            rows.push_back(row);
        }
        return rows;
    }

    json results(const Swp& swap, const Market& market) {
        json legs = json::array();
        const Real npv = swap.NPV();
        setFxResetPricer(swap.resettingLeg(), market.pricer(swap.isFxBaseCurrencyLegResettable()));
        for (Size i = 0; i < 2; ++i) {
            const auto discount = [](const std::function<Real()>& f) -> json {
                try {
                    return f();
                } catch (const std::exception& e) {
                    return e.what();
                }
            };
            legs.push_back(json{{"flows", flows(swap.leg(i))},
                                {"payer", swap.payer(i)},
                                {"currency", swap.legCurrency(i).code()},
                                {"npv", swap.legNPV(i)},
                                {"bps", swap.legBPS(i)},
                                {"npv_in_currency", swap.inCcyLegNPV(i)},
                                {"bps_in_currency", swap.inCcyLegBPS(i)},
                                {"npv_date_discount", swap.npvDateDiscounts(i)},
                                {"start_discount", discount([&] { return swap.startDiscounts(i); })},
                                {"end_discount", discount([&] { return swap.endDiscounts(i); })}});
        }
        return json{{"npv", npv},
                    {"valuation_date", serial(swap.valuationDate())},
                    {"npv_date_discount", swap.npvDateDiscount()},
                    {"legs", legs},
                    {"rates", swap.fxResetRates()},
                    {"notionals", swap.fxResetNotionals()},
                    {"fair", {swap.fairFxBaseSpread(), swap.fairFxQuoteSpread(), swap.fairPaySpread(),
                              swap.fairRecSpread()}},
                    {"indices", {swap.resettingLegIndex(), swap.constantLegIndex()}},
                    {"constant_notional", swap.constantLegNotional()},
                    {"has_fixing_calendar", !swap.fxResetFixingCalendar().empty()},
                    {"pay", {swap.payNominal(), swap.payCurrency().code(), swap.payIndex()->name(), swap.paySpread(),
                             swap.payGearing(), swap.paySchedule().size()}},
                    {"rec", {swap.recNominal(), swap.recCurrency().code(), swap.recIndex()->name(), swap.recSpread(),
                             swap.recGearing(), swap.recSchedule().size()}}};
    }

    std::vector<Config> configs() {
        std::vector<Config> all;
        const auto add = [&](const std::string& name, const std::function<void(Config&)>& change) {
            for (const bool resetBase : {false, true}) {
                Config c;
                c.name = name + (resetBase ? "/base resets" : "/quote resets");
                c.resetBase = resetBase;
                change(c);
                all.push_back(c);
            }
        };
        const auto seasoned = [](Config& c) {
            c.start = Date(8, December, 2025);
            c.end = Date(8, December, 2026);
        };
        add("defaults", [](Config&) {});
        add("receive base", [](Config& c) { c.payBase = false; });
        // October 12th, 2026 is a holiday in one of the calendars
        const Date october(14, October, 2027);
        add("two fixing days", [&](Config& c) { c.fixingDays = 2; c.end = october; });
        add("two fixing days, target", [&](Config& c) { c.fixingDays = 2; c.end = october; c.calendar = "target"; });
        add("two fixing days, us", [&](Config& c) { c.fixingDays = 2; c.end = october; c.calendar = "us"; });
        add("no fixing days, target", [](Config& c) { c.calendar = "target"; });
        add("payment lags", [](Config& c) { c.baseLag = 2; c.quoteLag = 4; });
        add("payment conventions", [](Config& c) {
            c.start = Date(31, January, 2026); // a Saturday
            c.end = Date(31, October, 2027);   // a Sunday
            c.unadjusted = true;
            c.baseConvention = Preceding;
            c.quoteConvention = ModifiedFollowing;
        });
        add("indexed coupons", [](Config& c) { c.indexed = true; });
        add("par coupons", [](Config& c) { c.indexed = false; });
        add("stub on base", [](Config& c) { c.indexed = true; c.baseStub = "interpolated"; });
        add("stub on quote", [](Config& c) { c.indexed = true; c.quoteStub = "closest"; });
        add("domestic base", [](Config& c) { c.domesticBase = true; });
        add("domestic base, fixing days", [](Config& c) { c.domesticBase = true; c.fixingDays = 2; c.payBase = false; });
        add("npv date", [](Config& c) { c.npvDate = Date(15, June, 2026); });
        add("fx date", [](Config& c) { c.fxDate = Date(2, March, 2026); c.fixingDays = 2; });
        add("settlement", [](Config& c) { c.settlement = Date(30, March, 2026); });
        add("settlement on a flow", [](Config& c) { c.settlement = Date(30, January, 2026); c.include = false; });
        add("settlement on a flow, included", [](Config& c) {
            c.settlement = Date(30, January, 2026);
            c.include = true;
        });
        add("starts today", [](Config& c) { c.start = today; c.end = Date(28, October, 2026); c.include = true; });
        add("seasoned", seasoned);
        add("seasoned, fixing days", [&](Config& c) { seasoned(c); c.fixingDays = 2; c.calendar = "target"; });
        add("overnight", [&](Config& c) { seasoned(c); c.overnight = true; c.baseLag = 2; c.quoteLag = 1; });
        add("overnight, telescopic", [&](Config& c) { seasoned(c); c.overnight = true; c.telescopic = true; });
        add("overnight, options", [&](Config& c) {
            seasoned(c);
            c.overnight = true;
            c.base.compoundSpread = true;
            c.base.lookback = 5;
            c.base.shift = true;
            c.quote.lookback = 2;
            c.quote.lockout = 3;
        });
        add("overnight, options the other way", [&](Config& c) {
            seasoned(c);
            c.overnight = true;
            c.base.simple = true;
            c.quote.compoundSpread = true;
            c.quote.lookback = 5;
            c.quote.shift = true;
        });
        return all;
    }

    struct Ear : Observer {
        bool heard = false;
        void update() override { heard = true; }
    };

    //! an engine that knows only some of the results
    struct Some : Swp::engine {
        std::vector<Real> bps;
        explicit Some(std::vector<Real> b) : bps(std::move(b)) {}
        void calculate() const override {
            results_.value = 7.0;
            results_.legBPS = bps;
        }
    };

} // namespace

int main() {
    ReferenceWriter out("experimental/fx/mtm_cross_currency_basis_swap", QL_VERSION,
                        "mtm_cross_currency_basis_swap_probe");
    Settings::instance().evaluationDate() = today;
    const Market market;
    auto& manager = ExchangeRateManager::instance();
    Integer k = 0;
    for (Date d(1, November, 2025); d < today; ++d, ++k) {
        const auto fix = [&](const ext::shared_ptr<InterestRateIndex>& index, Rate r) {
            if (index->isValidFixingDate(d))
                index->addFixing(d, r);
        };
        fix(market.euribor, 0.0200 + 0.0001 * (k % 7));
        fix(market.libor, 0.0380 + 0.0001 * (k % 5));
        fix(market.estr, 0.0190 + 0.0001 * (k % 6));
        fix(market.sofr, 0.0360 + 0.0001 * (k % 4));
        manager.add(ExchangeRate(EURCurrency(), USDCurrency(), 1.12 + 0.001 * (k % 11)), d, d);
    }

    for (const Config& c : configs()) {
        const auto swap = market.swap(c);
        swap->setPricingEngine(market.engine(c));
        out.addCase("swap/" + c.name, inputs(c), results(*swap, market));
    }

    // coupons
    {
        const Schedule schedule(Date(8, December, 2025), Date(8, June, 2026), 3 * Months, TARGET(), Following,
                                Following, DateGeneration::Forward, false);
        const Leg ibor = IborLeg(schedule, market.euribor).withNotionals(250.0).withSpreads(0.001).withGearings(1.2);
        const Leg overnight =
            OvernightLeg(schedule, market.estr).withNotionals(250.0).withSpreads(0.001).withGearings(1.2);
        for (const bool isOvernight : {false, true})
            for (Size i = 0; i < 2; ++i) {
                const auto underlying =
                    ext::dynamic_pointer_cast<FloatingRateCoupon>((isOvernight ? overnight : ibor)[i]);
                const Date start = underlying->accrualStartDate();
                FxResetCoupon coupon(underlying, 1000.0, FxReset(start, start));
                coupon.setFxResetPricer(market.pricer(true));
                json accrued = json::array();
                for (const Date& d : {start, start + 1, today, start + 60, coupon.accrualEndDate(),
                                      coupon.date() + 1})
                    accrued.push_back(json::array({serial(d), coupon.accruedPeriod(d), coupon.accruedAmount(d)}));
                out.addCase(std::string("coupon/") + (isOvernight ? "overnight " : "ibor ") + std::to_string(i),
                            json{{"overnight", isOvernight}, {"number", i}},
                            json{{"nominal", coupon.nominal()},
                                 {"rate", coupon.rate()},
                                 {"amount", coupon.amount()},
                                 {"accrued", accrued},
                                 {"accrual_period", coupon.accrualPeriod()},
                                 {"fixing_date", serial(coupon.fixingDate())},
                                 {"index_fixing", coupon.indexFixing()},
                                 {"adjusted_fixing", coupon.adjustedFixing()},
                                 {"convexity_adjustment", coupon.convexityAdjustment()},
                                 {"price", coupon.price(Market::handle(market.eur))}});
            }
    }

    // FX rates
    {
        const Date past(15, January, 2026), next(30, January, 2026), later(28, January, 2027);
        const auto rates = [&](const std::string& name, const std::function<Real(const FxReset&)>& rate) {
            json rows = json::array();
            for (const FxReset& r : {FxReset(past, past), FxReset(past, next), FxReset(today, today),
                                     FxReset(today, next), FxReset(next, next), FxReset(later, later + 2)}) {
                json value;
                try {
                    value = rate(r);
                } catch (const std::exception& e) {
                    value = e.what();
                }
                rows.push_back(json::array({serial(r.fixingDate()), serial(r.valueDate()), value}));
            }
            out.addCase("pricer/" + name, json::object(), rows);
        };
        const auto all = [&](const std::string& name) {
            rates(name + ", dollars per euro", [&](const FxReset& r) { return market.pricer(false)->fxRate(r); });
            rates(name + ", euros per dollar", [&](const FxReset& r) { return market.pricer(true)->fxRate(r); });
            rates(name + ", settles later", [&](const FxReset& r) { return market.pricer(false, next)->fxRate(r); });
        };
        all("without the rate of today");
        Settings::instance().enforcesTodaysHistoricFixings() = true;
        all("today enforced and missing");
        manager.add(ExchangeRate(USDCurrency(), EURCurrency(), 0.8), today, today);
        all("today enforced and known");
        Settings::instance().enforcesTodaysHistoricFixings() = false;
        all("today known");
        manager.clear();
        all("no history");
        // through a third currency
        manager.add(ExchangeRate(USDCurrency(), GBPCurrency(), 0.75), past, past);
        manager.add(ExchangeRate(EURCurrency(), GBPCurrency(), 0.86), past, past);
        all("triangulated");
        manager.clear();
        manager.add(ExchangeRate(EURCurrency(), USDCurrency(), -1.1), past, past);
        all("negative");
        manager.clear();
        market.spot->setValue(0.0);
        all("no spot value");
        market.spot->setValue(1.17);
    }

    // dates
    for (const Natural days : {0U, 1U, 2U, 5U})
        for (const std::string calendar : {"none", "target", "us"}) {
            const Calendar fixing = calendar == "none"   ? Calendar() :
                                    calendar == "target" ? Calendar(TARGET()) :
                                                           Calendar(UnitedStates(UnitedStates::GovernmentBond));
            const FxResetConvention convention(days, fixing);
            json rows = json::array();
            for (Date d(10, April, 2026); d < Date(26, April, 2026); d += 3) {
                const auto attempt = [](const std::function<Date()>& f) -> json {
                    try {
                        return serial(f());
                    } catch (const std::exception& e) {
                        return e.what();
                    }
                };
                rows.push_back(json::array({serial(d), attempt([&] { return convention.reset(d).fixingDate(); }),
                                            attempt([&] { return convention.valueDate(d); })}));
            }
            out.addCase("convention/" + std::to_string(days) + " " + calendar,
                        json{{"days", days}, {"calendar", calendar}}, rows);
        }

    // notifications
    {
        const auto forwards =
            [&](const std::string& name, const ext::shared_ptr<Observable>& subject,
                const std::vector<std::pair<std::string, ext::shared_ptr<Observable>>>& sources,
                const std::function<void()>& calculate) {
                json heard = json::object();
                for (const auto& source : sources) {
                    calculate();
                    Ear ear;
                    ear.registerWith(subject);
                    source.second->notifyObservers();
                    heard[source.first] = ear.heard;
                }
                out.addCase("forwards/" + name, json::object(), heard);
            };
        const std::vector<std::pair<std::string, ext::shared_ptr<Observable>>> all = {
            {"eur curve", market.eur}, {"usd curve", market.usd}, {"spot", market.spot},
            {"euribor", market.euribor}, {"libor", market.libor}, {"estr", market.estr}};
        const auto pricer = market.pricer(false);
        forwards("pricer", pricer, all, [] {});
        const auto engine = ext::make_shared<DiscountingMtMCrossCurrencyBasisSwapEngine>(
            USDCurrency(), Market::handle(market.usd), EURCurrency(), Market::handle(market.eur),
            Handle<Quote>(market.spot));
        forwards("engine", engine, all, [] {});
        const auto swap = market.swap(Config());
        swap->setPricingEngine(engine);
        forwards("swap", swap, all, [&] { swap->NPV(); });
        const auto noEngine = market.swap(Config());
        const auto constantFlow = noEngine->constantLeg()[1], resetFlow = noEngine->resettingLeg()[1],
                   resetExchange = noEngine->resettingLeg()[0];
        forwards("swap, its flows", swap,
                 {{"constant coupon", swap->constantLeg()[1]}, {"reset coupon", swap->resettingLeg()[1]},
                  {"constant exchange", swap->constantLeg()[0]}, {"reset exchange", swap->resettingLeg()[0]}},
                 [&] { swap->NPV(); });
        setFxResetPricer(noEngine->resettingLeg(), pricer);
        const auto resetCoupon = ext::dynamic_pointer_cast<FxResetCoupon>(resetFlow);
        std::vector<std::pair<std::string, ext::shared_ptr<Observable>>> more = all;
        more.emplace_back("pricer", pricer);
        more.emplace_back("underlying", resetCoupon->underlying());
        forwards("reset coupon", resetFlow, more, [&] { resetFlow->amount(); });
        forwards("reset exchange", resetExchange, more, [&] { resetExchange->amount(); });
        forwards("reset coupon, not calculated", resetFlow, more, [&] { resetFlow->update(); });
        setFxResetPricer(noEngine->resettingLeg(), market.pricer(false));
        forwards("former pricer", resetFlow, {{"pricer", pricer}}, [&] { resetFlow->amount(); });
    }

    // refused
    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase("error/" + name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase("error/" + name, json::object(), e.what());
        }
    };
    const Handle<YieldTermStructure> eur = Market::handle(market.eur), usd = Market::handle(market.usd), none;
    const Handle<Quote> spot(market.spot), noSpot;
    refused("reset, no fixing date", [] { FxReset(Date(), today); });
    refused("reset, no value date", [] { FxReset(today, Date()); });
    refused("reset, fixing after value", [] { FxReset(today + 1, today); });
    refused("convention, no value date", [] { FxResetConvention(2).reset(Date()); });
    refused("convention, no fixing date", [] { FxResetConvention(2).valueDate(Date()); });
    refused("pricer, no constant curve", [&] {
        DiscountingFxResetPricer(EURCurrency(), USDCurrency(), none, usd, spot, true);
    });
    refused("pricer, no resettable curve", [&] {
        DiscountingFxResetPricer(EURCurrency(), USDCurrency(), eur, none, noSpot, true);
    });
    refused("pricer, no spot", [&] {
        DiscountingFxResetPricer(EURCurrency(), USDCurrency(), eur, usd, noSpot, true);
    });
    refused("exchange, no date", [&] { FxResetNotionalExchange(Date(), 1.0, FxReset(today, today), std::nullopt); });
    refused("exchange, no reset", [&] { FxResetNotionalExchange(today, 1.0, std::nullopt, std::nullopt); });
    refused("swap, no constant notional", [&] { market.swap(Config(), Null<Real>()); });
    refused("swap, zero constant notional", [&] { market.swap(Config(), 0.0); });
    refused("swap, zero resettable notional", [&] { market.swap(Config(), 100.0, 0.0); });
    {
        const auto swap = market.swap(Config());
        refused("flows, coupon without pricer", [&] { swap->resettingLeg()[1]->amount(); });
        refused("flows, nominal without pricer", [&] {
            ext::dynamic_pointer_cast<Coupon>(swap->resettingLeg()[1])->nominal();
        });
        refused("flows, exchange without pricer", [&] { swap->resettingLeg()[0]->amount(); });
        refused("swap, no engine", [&] { swap->NPV(); });
        const auto with = [&](const ext::shared_ptr<PricingEngine>& engine, const std::function<void()>& f) {
            swap->setPricingEngine(engine);
            f();
        };
        const auto price = [&] { swap->NPV(); };
        refused("swap, engine of a plain swap",
                [&] { with(ext::make_shared<DiscountingSwapEngine>(eur), price); });
        refused("swap, engine of constant notionals", [&] {
            with(ext::make_shared<DiscountingConstNotionalCrossCurrencySwapEngine>(USDCurrency(), usd, EURCurrency(),
                                                                                  eur, spot),
                 price);
        });
        refused("swap, zero base BPS",
                [&] { with(ext::make_shared<Some>(std::vector<Real>{0.0, 1.0}), price); });
        refused("swap, zero quote BPS",
                [&] { with(ext::make_shared<Some>(std::vector<Real>{1.0, 0.0}), price); });
        refused("swap, no BPS, base spread",
                [&] { with(ext::make_shared<Some>(std::vector<Real>()), [&] { swap->fairFxBaseSpread(); }); });
        refused("swap, no BPS, quote spread",
                [&] { with(ext::make_shared<Some>(std::vector<Real>()), [&] { swap->fairFxQuoteSpread(); }); });
        const auto engine = [&](const Handle<YieldTermStructure>& domestic, const Handle<YieldTermStructure>& foreign,
                                const Handle<Quote>& fx, const Date& settlement = Date(),
                                const Date& npvDate = Date(), const Date& fxDate = Date(),
                                const Currency& other = EURCurrency()) {
            with(ext::make_shared<DiscountingMtMCrossCurrencyBasisSwapEngine>(
                     USDCurrency(), domestic, other, foreign, fx, std::nullopt, settlement, npvDate, fxDate),
                 price);
        };
        refused("engine, no domestic curve", [&] { engine(none, eur, noSpot); });
        refused("engine, no foreign curve", [&] { engine(usd, none, noSpot); });
        refused("engine, no spot", [&] { engine(usd, eur, noSpot); });
        refused("engine, two reference dates", [&] {
            engine(usd, Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today + 1, 0.02, Actual365Fixed())),
                   spot);
        });
        refused("engine, early settlement", [&] { engine(usd, eur, spot, today - 1); });
        refused("engine, early npv date", [&] { engine(usd, eur, spot, Date(), today - 1); });
        refused("engine, early fx date", [&] { engine(usd, eur, spot, Date(), Date(), today - 1); });
        refused("engine, third currency",
                [&] { engine(usd, eur, spot, Date(), Date(), Date(), JPYCurrency()); });
        Config seasoned;
        seasoned.start = Date(8, December, 2025);
        const auto old = market.swap(seasoned);
        old->setPricingEngine(market.engine(seasoned));
        refused("engine, no exchange rate", [&] { old->NPV(); });
        Settings::instance().evaluationDate() = today - 7;
        Config early;
        early.fixingDays = 2;
        const auto dated = market.swap(early);
        dated->setPricingEngine(market.engine(early));
        refused("engine, spot settles before the curves", [&] { dated->NPV(); });
        Settings::instance().evaluationDate() = today;
    }
    {
        const auto validate = [&](const std::string& name, const std::function<void(Swp::arguments&)>& change) {
            Swp::arguments a;
            const Leg leg{ext::make_shared<SimpleCashFlow>(1.0, today)};
            a.legs = {leg, leg};
            a.payer = {1.0, -1.0};
            a.currencies = {EURCurrency(), USDCurrency()};
            a.resettingLegIndex = 0;
            a.constantLegIndex = 1;
            a.fxBaseSpread = a.fxQuoteSpread = 0.0;
            change(a);
            refused("arguments, " + name, [&] { a.validate(); });
        };
        validate("complete", [](Swp::arguments&) {});
        validate("currencies", [](Swp::arguments& a) { a.currencies.pop_back(); });
        validate("no resetting leg", [](Swp::arguments& a) { a.resettingLegIndex = Null<Size>(); });
        validate("no constant leg", [](Swp::arguments& a) { a.constantLegIndex = Null<Size>(); });
        validate("resetting leg out of range", [](Swp::arguments& a) { a.resettingLegIndex = 2; });
        validate("constant leg out of range", [](Swp::arguments& a) { a.constantLegIndex = 3; });
        validate("same leg", [](Swp::arguments& a) { a.constantLegIndex = 0; });
        validate("no base spread", [](Swp::arguments& a) { a.fxBaseSpread = Null<Spread>(); });
        validate("no quote spread", [](Swp::arguments& a) { a.fxQuoteSpread = Null<Spread>(); });
    }
    out.write();
    return 0;
}
