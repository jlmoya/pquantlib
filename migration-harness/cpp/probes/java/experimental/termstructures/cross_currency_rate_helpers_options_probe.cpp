// migration-harness/cpp/probes/java/experimental/termstructures/cross_currency_rate_helpers_options_probe.cpp
// The options of the three cross-currency rate helpers (QuantLib v1.44.1): coupons that are indexed or at par, stub
// indices, a payment lag on the notional exchanges, FX fixings before the resets, the payment frequency of the floating
// leg; and the swap that each helper exposes, its messages without curves, and what the helper observes.

#include <ql/version.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/currencies/america.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/currencies/exchangeratemanager.hpp>
#include <ql/experimental/termstructures/crosscurrencyratehelpers.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(28, January, 2026);

    struct Terms {
        std::string kind;       // const_basis, mtm_basis or fixed_float
        bool overnight = false; // Estr and Sofr instead of the 3M Ibor indices
        Integer months = 62;    // a first period of two months
        std::string calendar = "us";
        BusinessDayConvention convention = ModifiedFollowing;
        bool endOfMonth = false;
        std::optional<Frequency> frequency = std::nullopt; // of the base or of the floating leg
        std::optional<Frequency> quoteFrequency = std::nullopt;
        Integer lag = 2;
        bool collateralOnBase = false; // on the fixed leg for fixed_float
        bool basisOnBase = true;
        bool baseResettable = false;
        std::optional<bool> indexed = std::nullopt;
        bool lagOnExchanges = false;
        Natural fixingDays = 0;
        std::string fixingCalendar = "none";
        std::string baseStubs = "none"; // of the floating leg for fixed_float
        std::string quoteStubs = "none";
    };

    json inputs(const Terms& t) {
        const auto text = [](std::optional<Frequency> f) { return f ? json(Integer(*f)) : json(nullptr); };
        return json{{"kind", t.kind},
                    {"overnight", t.overnight},
                    {"months", t.months},
                    {"calendar", t.calendar},
                    {"convention", Integer(t.convention)},
                    {"end_of_month", t.endOfMonth},
                    {"frequency", text(t.frequency)},
                    {"quote_frequency", text(t.quoteFrequency)},
                    {"lag", t.lag},
                    {"collateral_on_base", t.collateralOnBase},
                    {"basis_on_base", t.basisOnBase},
                    {"base_resettable", t.baseResettable},
                    {"indexed", t.indexed ? json(*t.indexed) : json(nullptr)},
                    {"lag_on_exchanges", t.lagOnExchanges},
                    {"fixing_days", t.fixingDays},
                    {"fixing_calendar", t.fixingCalendar},
                    {"stubs", {t.baseStubs, t.quoteStubs}}};
    }

    Calendar calendarOf(const std::string& name) {
        if (name == "target")
            return TARGET();
        if (name == "us")
            return UnitedStates(UnitedStates::GovernmentBond);
        return Calendar();
    }

    ext::shared_ptr<YieldTermStructure> curve(Rate r1, Rate r2, Rate r3) {
        return ext::make_shared<ZeroCurve>(std::vector<Date>{today, today + 3 * Years, today + 40 * Years},
                                           std::vector<Rate>{r1, r2, r3}, Actual365Fixed());
    }

    struct Market {
        Handle<YieldTermStructure> baseForecast{curve(0.010, 0.025, 0.040)};
        Handle<YieldTermStructure> quoteForecast{curve(0.030, 0.035, 0.045)};
        Handle<YieldTermStructure> collateral{curve(0.028, 0.033, 0.042)};
        ext::shared_ptr<YieldTermStructure> solved = curve(0.012, 0.030, 0.043);
        ext::shared_ptr<IborIndex> base1M = ext::make_shared<Euribor>(1 * Months, baseForecast);
        ext::shared_ptr<IborIndex> base3M = ext::make_shared<Euribor>(3 * Months, baseForecast);
        ext::shared_ptr<IborIndex> quote1M = ext::make_shared<USDLibor>(1 * Months, quoteForecast);
        ext::shared_ptr<IborIndex> quote3M = ext::make_shared<USDLibor>(3 * Months, quoteForecast);
        ext::shared_ptr<IborIndex> estr = ext::make_shared<Estr>(baseForecast);
        ext::shared_ptr<IborIndex> sofr = ext::make_shared<Sofr>(quoteForecast);

        static StubIndexSelection selection(const std::string& kind,
                                            const ext::shared_ptr<IborIndex>& first,
                                            const ext::shared_ptr<IborIndex>& second) {
            if (kind == "none")
                return {};
            return {kind == "closest" ? StubIndexSelection::ClosestIndex : StubIndexSelection::Interpolated,
                    {first, second}};
        }

        ext::shared_ptr<RateHelper> make(const Terms& t, bool withCollateral = true) const {
            const Handle<Quote> q(ext::make_shared<SimpleQuote>(0.0));
            const Calendar calendar = calendarOf(t.calendar);
            const auto base = t.overnight ? estr : base3M;
            const auto quote = t.overnight ? sofr : quote3M;
            const auto baseStubs = selection(t.baseStubs, base1M, base3M);
            const auto quoteStubs = selection(t.quoteStubs, quote1M, quote3M);
            const auto discount = withCollateral ? collateral : Handle<YieldTermStructure>();
            if (t.kind == "const_basis")
                return ext::make_shared<ConstNotionalCrossCurrencyBasisSwapRateHelper>(
                    q, t.months * Months, 2, calendar, t.convention, t.endOfMonth, base, quote, discount,
                    t.collateralOnBase, t.basisOnBase, t.frequency, t.lag, t.quoteFrequency, t.indexed,
                    t.lagOnExchanges, baseStubs, quoteStubs);
            if (t.kind == "mtm_basis")
                return ext::make_shared<MtMCrossCurrencyBasisSwapRateHelper>(
                    q, t.months * Months, 2, calendar, t.convention, t.endOfMonth, base, quote, discount,
                    t.collateralOnBase, t.basisOnBase, t.baseResettable, t.frequency, t.lag, t.quoteFrequency,
                    t.fixingDays, calendarOf(t.fixingCalendar), t.indexed, baseStubs, quoteStubs);
            return ext::make_shared<ConstNotionalCrossCurrencySwapRateHelper>(
                q, t.months * Months, 2, calendar, t.convention, t.endOfMonth, Semiannual,
                Thirty360(Thirty360::BondBasis), base, discount, t.collateralOnBase, t.lag, t.indexed, t.frequency,
                baseStubs);
        }
    };

    json dates(const RateHelper& h) {
        return {h.earliestDate().serialNumber(), h.maturityDate().serialNumber(),
                h.latestRelevantDate().serialNumber(), h.pillarDate().serialNumber(), h.latestDate().serialNumber()};
    }

    std::string message(const std::function<void()>& f) {
        try {
            f();
        } catch (std::exception& e) {
            return e.what();
        }
        return "no error";
    }

    json ofLegs(const CrossCurrencySwap& swap, bool withAmounts) {
        json legs = json::array();
        for (Size i = 0; i < swap.legs().size(); ++i) {
            json flows = json::array();
            for (const auto& cf : swap.leg(i))
                flows.push_back({cf->date().serialNumber(), withAmounts ? json(cf->amount()) : json(nullptr)});
            legs.push_back(json{{"flows", flows},
                                {"payer", swap.payer(i)},
                                {"currency", swap.legCurrency(i).empty() ? "" : swap.legCurrency(i).code()},
                                {"npv", swap.legNPV(i)},
                                {"bps", swap.legBPS(i)}});
        }
        return legs;
    }

    json ofSwap(const RateHelper& h) {
        if (const auto* c = dynamic_cast<const ConstNotionalCrossCurrencyBasisSwapRateHelper*>(&h)) {
            const auto& s = *c->swap();
            return json{{"npv", s.NPV()}, {"fair", {s.fairPaySpread(), s.fairRecSpread()}}, {"legs", ofLegs(s, true)}};
        }
        if (const auto* m = dynamic_cast<const MtMCrossCurrencyBasisSwapRateHelper*>(&h)) {
            const auto& s = *m->swap();
            return json{{"npv", s.NPV()},
                        {"fair", {s.fairFxBaseSpread(), s.fairFxQuoteSpread()}},
                        {"rates", s.fxResetRates()},
                        {"notionals", s.fxResetNotionals()},
                        {"fixing_days", {m->fxResetFixingDays(), s.fxResetFixingDays()}},
                        {"no_calendar", {m->fxResetFixingCalendar().empty(), s.fxResetFixingCalendar().empty()}},
                        {"legs", ofLegs(s, false)}};
        }
        const auto& s = *dynamic_cast<const ConstNotionalCrossCurrencySwapRateHelper&>(h).swap();
        return json{{"npv", s.NPV()}, {"fair", {s.fairRate(), s.fairSpread()}}, {"legs", ofLegs(s, true)}};
    }

    const Instrument& instrument(const RateHelper& h) {
        if (const auto* c = dynamic_cast<const ConstNotionalCrossCurrencyBasisSwapRateHelper*>(&h))
            return *c->swap();
        if (const auto* m = dynamic_cast<const MtMCrossCurrencyBasisSwapRateHelper*>(&h))
            return *m->swap();
        return *dynamic_cast<const ConstNotionalCrossCurrencySwapRateHelper&>(h).swap();
    }

    using Cases = std::vector<std::pair<std::string, Terms>>;

    Cases terms() {
        Cases all;
        const auto add = [&](const std::string& name, const Terms& t) { all.emplace_back(name, t); };
        for (const std::string kind : {"const_basis", "mtm_basis", "fixed_float"}) {
            Terms d;
            d.kind = kind;
            const auto with = [&](const std::string& name, const std::function<void(Terms&)>& change) {
                Terms t = d;
                change(t);
                add(kind + ", " + name, t);
                if (kind != "fixed_float") {
                    t.basisOnBase = false;
                    add(kind + ", " + name + ", basis on the quote leg", t);
                }
            };
            with("defaults", [](Terms&) {});
            with("collateral on base", [](Terms& t) { t.collateralOnBase = true; });
            with("no lag", [](Terms& t) { t.lag = 0; });
            with("indexed", [](Terms& t) { t.indexed = true; });
            with("at par", [](Terms& t) { t.indexed = false; });
            // stub indices need indexed coupons
            with("closest base stub", [](Terms& t) { t.indexed = true; t.baseStubs = "closest"; });
            with("interpolated base stub", [](Terms& t) { t.indexed = true; t.baseStubs = "interpolated"; });
            with("overnight", [](Terms& t) { t.overnight = true; t.months = 14; t.frequency = Quarterly; });
            with("overnight with ignored options", [](Terms& t) {
                t.overnight = true;
                t.months = 14;
                t.frequency = Quarterly;
                t.indexed = true;
                t.baseStubs = t.quoteStubs = "interpolated";
            });
            with("semiannual", [](Terms& t) { t.frequency = Semiannual; });
            with("no frequency", [](Terms& t) { t.frequency = NoFrequency; });
            with("unadjusted", [](Terms& t) { t.convention = Unadjusted; });
            with("preceding, target", [](Terms& t) { t.convention = Preceding; t.calendar = "target"; });
            with("end of month", [](Terms& t) { t.endOfMonth = true; });
            if (kind == "fixed_float")
                continue;
            with("quarterly quote leg", [](Terms& t) { t.frequency = Semiannual; t.quoteFrequency = Quarterly; });
            with("closest quote stub", [](Terms& t) { t.indexed = true; t.quoteStubs = "closest"; });
            with("interpolated quote stub", [](Terms& t) { t.indexed = true; t.quoteStubs = "interpolated"; });
            with("both stubs", [](Terms& t) {
                t.indexed = true;
                t.baseStubs = "interpolated";
                t.quoteStubs = "closest";
            });
            if (kind == "const_basis") {
                with("lagged exchanges", [](Terms& t) { t.lagOnExchanges = true; });
                with("exchanges with no lag", [](Terms& t) { t.lagOnExchanges = true; t.lag = 0; });
                with("lagged exchanges, unadjusted", [](Terms& t) {
                    t.lagOnExchanges = true;
                    t.lag = 5;
                    t.convention = Unadjusted;
                });
            } else {
                with("base resets", [](Terms& t) { t.baseResettable = true; });
                with("base resets, collateral on base", [](Terms& t) { t.baseResettable = t.collateralOnBase = true; });
                with("fixed two days before", [](Terms& t) { t.fixingDays = 2; });
                with("fixed two days before on target", [](Terms& t) { t.fixingDays = 2; t.fixingCalendar = "target"; });
                with("fixed on target without days", [](Terms& t) { t.fixingCalendar = "target"; });
                with("first rate known", [](Terms& t) { t.fixingDays = 3; t.fixingCalendar = "us"; });
                with("base resets, first rate known", [](Terms& t) { t.fixingDays = 3; t.baseResettable = true; });
            }
        }
        return all;
    }

    struct Flag : Observer {
        bool up = false;
        void update() override { up = true; }
    };

} // namespace

int main() {
    ReferenceWriter out("experimental/termstructures/cross_currency_rate_helpers_options", QL_VERSION,
                        "cross_currency_rate_helpers_options_probe");
    Settings::instance().evaluationDate() = today;
    IborCoupon::Settings::instance().createAtParCoupons();
    const Market market;
    const auto record = [&](const std::string& name, const Terms& t) {
        const auto helper = market.make(t);
        helper->setTermStructure(market.solved.get());
        out.addCase(name, inputs(t),
                    json{{"dates", dates(*helper)}, {"quote", helper->impliedQuote()}, {"swap", ofSwap(*helper)}});
    };

    // the FX rate at which the first reset is fixed when that is before today
    ExchangeRateManager::instance().add(ExchangeRate(EURCurrency(), USDCurrency(), 1.02), today - 1, today - 1);
    for (const auto& c : terms())
        record("quote/" + c.first, c.second);

    // the option overrides the global setting
    IborCoupon::Settings::instance().createIndexedCoupons();
    for (const std::string kind : {"const_basis", "mtm_basis", "fixed_float"})
        for (const std::string name : {"defaults", "at par"}) {
            Terms t;
            t.kind = kind;
            if (name == "at par")
                t.indexed = false;
            record("quote/globally indexed, " + kind + ", " + name, t);
        }
    IborCoupon::Settings::instance().createAtParCoupons();

    // the swap is another one after a change of the evaluation date
    for (const std::string kind : {"const_basis", "mtm_basis", "fixed_float"}) {
        Terms t;
        t.kind = kind;
        t.indexed = true;
        t.baseStubs = "interpolated";
        t.lagOnExchanges = kind == "const_basis";
        const auto helper = market.make(t);
        helper->setTermStructure(market.solved.get());
        helper->impliedQuote();
        Settings::instance().evaluationDate() = today + 40;
        out.addCase("moved/" + kind, inputs(t),
                    json{{"dates", dates(*helper)}, {"quote", helper->impliedQuote()}, {"swap", ofSwap(*helper)}});
        Settings::instance().evaluationDate() = today;
    }

    // whom the helper listens to
    for (const std::string kind : {"const_basis", "mtm_basis", "fixed_float"}) {
        Terms t;
        t.kind = kind;
        t.indexed = true;
        t.baseStubs = t.quoteStubs = "interpolated";
        const auto helper = market.make(t);
        Flag flag;
        flag.registerWith(helper);
        json heard;
        for (const auto& source : std::map<std::string, ext::shared_ptr<IborIndex>>{{"base index", market.base3M},
                                                                                     {"quote index", market.quote3M},
                                                                                     {"base candidate", market.base1M},
                                                                                     {"quote candidate", market.quote1M},
                                                                                     {"other index", market.estr}}) {
            flag.up = false;
            source.second->notifyObservers();
            heard[source.first] = flag.up;
        }
        flag.up = false;
        market.collateral->notifyObservers();
        heard["collateral"] = flag.up;
        out.addCase("observed/" + kind, inputs(t), heard);
    }

    // messages
    for (const std::string kind : {"const_basis", "mtm_basis", "fixed_float"})
        for (bool collateralOnBase : {false, true}) {
            Terms t;
            t.kind = kind;
            t.collateralOnBase = collateralOnBase;
            const auto noCurve = market.make(t);
            const auto noCollateral = market.make(t, false);
            noCollateral->setTermStructure(market.solved.get());
            out.addCase("error/" + kind + (collateralOnBase ? ", collateral on base" : ", collateral on quote"),
                        inputs(t),
                        json{{"no curve", message([&] { noCurve->impliedQuote(); })},
                             {"no curve, swap", message([&] { instrument(*noCurve).NPV(); })},
                             {"no collateral", message([&] { noCollateral->impliedQuote(); })},
                             {"no collateral, swap", message([&] { instrument(*noCollateral).NPV(); })}});
        }
    const auto refused = [&](const std::string& name, const Terms& t) {
        out.addCase("refused/" + name, inputs(t), json{{"message", message([&] {
                        const auto helper = market.make(t);
                        helper->setTermStructure(market.solved.get());
                        helper->impliedQuote();
                    })}});
    };
    for (const std::string kind : {"const_basis", "mtm_basis", "fixed_float"}) {
        Terms t;
        t.kind = kind;
        t.frequency = Annual;
        t.months = 6;
        refused(kind + ", pays less often than it lasts", t);
        t.months = 14;
        t.overnight = true;
        t.frequency = NoFrequency;
        refused(kind + ", overnight without frequency", t);
        // four business days before the start there is no exchange rate; the others ignore it
        t = Terms();
        t.kind = kind;
        t.fixingDays = 4;
        refused(kind + ", first rate missing", t);
        t.fixingDays = 0;
        t.baseStubs = "closest";
        refused(kind + ", stub indices at par", t);
    }
    const Handle<Quote> rate(ext::make_shared<SimpleQuote>(0.0));
    out.addCase("refused/no floating index", json::object(), json{{"message", message([&] {
                    ConstNotionalCrossCurrencySwapRateHelper(rate, 5 * Years, 2, TARGET(), Following, false, Annual,
                                                             Actual365Fixed(), {}, market.collateral, true);
                })}});
    out.write();
    return 0;
}
