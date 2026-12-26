// migration-harness/cpp/probes/pricingengines/engine_messages_probe.cpp
// The errors of pricing engines: missing curves and quotes, unsuitable volatilities and
// dates; and the values of partial-time barrier options of all types.

#include <ql/version.hpp>
#include <ql/cashflows/cashflows.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/floatingratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/simplecashflow.hpp>
#include <ql/currencies/america.hpp>
#include <ql/currencies/asia.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/exercise.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/instruments/asianoption.hpp>
#include <ql/instruments/bonds/fixedratebond.hpp>
#include <ql/instruments/capfloor.hpp>
#include <ql/instruments/constnotionalcrosscurrencyswap.hpp>
#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/instruments/doublebarrieroption.hpp>
#include <ql/instruments/fxforward.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/instruments/partialtimebarrieroption.hpp>
#include <ql/instruments/perpetualfutures.hpp>
#include <ql/instruments/simplechooseroption.hpp>
#include <ql/pricingengines/americanpayoffatexpiry.hpp>
#include <ql/pricingengines/americanpayoffathit.hpp>
#include <ql/pricingengines/asian/analytic_cont_geom_av_price.hpp>
#include <ql/pricingengines/barrier/analyticdoublebarrierengine.hpp>
#include <ql/pricingengines/barrier/analyticpartialtimebarrieroptionengine.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/pricingengines/capfloor/bacheliercapfloorengine.hpp>
#include <ql/pricingengines/capfloor/blackcapfloorengine.hpp>
#include <ql/pricingengines/credit/integralcdsengine.hpp>
#include <ql/pricingengines/credit/isdacdsengine.hpp>
#include <ql/pricingengines/credit/midpointcdsengine.hpp>
#include <ql/pricingengines/exotic/analyticsimplechooserengine.hpp>
#include <ql/pricingengines/forward/discountingfxforwardengine.hpp>
#include <ql/pricingengines/futures/discountingperpetualfuturesengine.hpp>
#include <ql/pricingengines/swap/cvaswapengine.hpp>
#include <ql/pricingengines/swap/discountingconstnotionalcrosscurrencyswapengine.hpp>
#include <ql/pricingengines/vanilla/analytichestonengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/engine_messages", QL_VERSION, "engine_messages_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto tried = [&](const std::string& name, const std::function<Real()>& f) {
        try {
            out.addCase(name, json::object(), f());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    const DayCounter dc = Actual365Fixed();
    const auto flat = [&](const Date& d, Rate r, const DayCounter& c) {
        return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(d, r, c));
    };
    const Handle<YieldTermStructure> none;
    const Handle<Quote> noQuote;
    const auto curve = flat(today, 0.03, dc);
    const auto other = flat(today, 0.01, dc);
    const auto later = flat(today + 10, 0.01, dc);
    const Handle<Quote> spot(ext::make_shared<SimpleQuote>(1.2));

    // foreign exchange forward
    {
        FxForward forward(1.0e6, EURCurrency(), 1.1e6, USDCurrency(), today + 365, true);
        const auto value = [&](const Handle<YieldTermStructure>& source,
                               const Handle<YieldTermStructure>& target, const Handle<Quote>& fx) {
            forward.setPricingEngine(
                ext::make_shared<DiscountingFxForwardEngine>(source, target, fx));
            return forward.NPV();
        };
        tried("fx forward: all", [&] { return value(curve, other, spot); });
        tried("fx forward: nothing", [&] { return value(none, none, noQuote); });
        tried("fx forward: no target curve", [&] { return value(curve, none, noQuote); });
        tried("fx forward: no spot", [&] { return value(curve, other, noQuote); });
        tried("fx forward: late source curve", [&] { return value(later, later, spot); });
        tried("fx forward: late target curve", [&] { return value(curve, later, spot); });
        tried("fx forward: spot of zero", [&] {
            return value(curve, other, Handle<Quote>(ext::make_shared<SimpleQuote>(0.0)));
        });
        tried("fx forward: rate and currencies", [&] {
            return FxForward(1.0e6, EURCurrency(), EURCurrency(), -1.0, today + 365, true).NPV();
        });
        tried("fx forward: rate and nominal", [&] {
            return FxForward(-1.0e6, EURCurrency(), USDCurrency(), -1.0, today + 365, true).NPV();
        });
        tried("fx forward: rate", [&] {
            return FxForward(1.0e6, EURCurrency(), USDCurrency(), -1.0, today + 365, true).NPV();
        });
        FxForward::arguments a;
        a.settlementDate = today;
        a.maturityDate = today;
        a.sourceNominal = 1.0;
        a.targetNominal = Null<Real>();
        tried("fx forward: no target nominal", [&] { a.validate(); return 0.0; });
        a.targetNominal = 1.0;
        a.sourceCurrency = EURCurrency();
        tried("fx forward: no target currency", [&] { a.validate(); return 0.0; });
        a.targetCurrency = USDCurrency();
        a.settlementDate = Date();
        tried("fx forward: no settlement date", [&] { a.validate(); return 0.0; });
    }

    // perpetual futures
    {
        PerpetualFutures futures(PerpetualFutures::Linear);
        const auto value = [&](const Handle<YieldTermStructure>& domestic,
                               const Handle<YieldTermStructure>& foreign, const Handle<Quote>& s) {
            futures.setPricingEngine(ext::make_shared<DiscountingPerpetualFuturesEngine>(
                domestic, foreign, s, std::vector<Time>{0.0}, std::vector<Rate>{0.0001},
                std::vector<Spread>{0.0}, DiscountingPerpetualFuturesEngine::PiecewiseConstant,
                1.0));
            return futures.NPV();
        };
        tried("perpetual futures: nothing", [&] { return value(none, none, noQuote); });
        tried("perpetual futures: no foreign curve", [&] { return value(curve, none, noQuote); });
        tried("perpetual futures: no spot", [&] { return value(curve, other, noQuote); });
    }

    // credit default swaps
    {
        const Schedule schedule(today, today + 5 * Years, 3 * Months, TARGET(), Following,
                                Unadjusted, DateGeneration::Forward, false);
        CreditDefaultSwap cds(Protection::Buyer, 1.0e6, 0.01, schedule, Following, Actual360());
        const Handle<DefaultProbabilityTermStructure> noProbability;
        const Handle<DefaultProbabilityTermStructure> hazard(
            ext::make_shared<FlatHazardRate>(today, 0.02, dc));
        const auto value = [&](const ext::shared_ptr<PricingEngine>& engine) {
            cds.setPricingEngine(engine);
            return cds.NPV();
        };
        tried("mid-point: nothing", [&] {
            return value(ext::make_shared<MidPointCdsEngine>(noProbability, 0.4, none));
        });
        tried("mid-point: no probability", [&] {
            return value(ext::make_shared<MidPointCdsEngine>(noProbability, 0.4, curve));
        });
        tried("integral: null period", [&] {
            return value(ext::make_shared<IntegralCdsEngine>(Period(), noProbability, 0.4, none));
        });
        tried("integral: nothing", [&] {
            return value(ext::make_shared<IntegralCdsEngine>(1 * Days, noProbability, 0.4, none));
        });
        tried("integral: no probability", [&] {
            return value(ext::make_shared<IntegralCdsEngine>(1 * Days, noProbability, 0.4, curve));
        });
        tried("ISDA: nothing", [&] {
            return value(ext::make_shared<IsdaCdsEngine>(noProbability, 0.4, none));
        });
        tried("ISDA: no probability", [&] {
            return value(ext::make_shared<IsdaCdsEngine>(noProbability, 0.4, curve));
        });
        tried("ISDA: all", [&] {
            return value(ext::make_shared<IsdaCdsEngine>(hazard, 0.4, curve));
        });
        CreditDefaultSwap plain(Protection::Buyer, 1.0e6, 0.01, schedule, Following, Actual360());
        class Nothing : public PricingEngine {
          public:
            PricingEngine::arguments* getArguments() const override { return &arguments_; }
            const PricingEngine::results* getResults() const override { return &results_; }
            void reset() override { results_.reset(); }
            void calculate() const override {}
          private:
            mutable CreditDefaultSwap::arguments arguments_;
            mutable Instrument::results results_;
        };
        plain.setPricingEngine(ext::make_shared<Nothing>());
        tried("cds: other results", [&] { return plain.NPV(); });
        tried("cds: other arguments", [&] {
            Swap::arguments a;
            plain.setupArguments(&a);
            return 0.0;
        });
        class Idle : public CreditDefaultSwap::engine {
          public:
            void calculate() const override { results_.value = 0.0; }
        };
        plain.setPricingEngine(ext::make_shared<Idle>());
        tried("cds: accrual rebate", [&] { return plain.accrualRebateNPV(); });
        tried("cds: fair upfront", [&] { return plain.fairUpfront(); });
    }

    // bond
    {
        const Schedule schedule(today, today + 5 * Years, 1 * Years, TARGET(), Following,
                                Unadjusted, DateGeneration::Forward, false);
        FixedRateBond bond(0, 100.0, schedule, std::vector<Rate>{0.03}, dc);
        bond.setPricingEngine(ext::make_shared<DiscountingBondEngine>(none));
        tried("bond: no curve", [&] { return bond.NPV(); });
        bond.setPricingEngine(ext::make_shared<DiscountingBondEngine>(curve));
        tried("bond: error estimate", [&] { return bond.errorEstimate(); });
    }

    // caps
    {
        const auto index = ext::make_shared<Euribor6M>(curve);
        const Schedule schedule(today + 10, today + 10 + 3 * Years, 6 * Months, TARGET(),
                                Following, Unadjusted, DateGeneration::Forward, false);
        const Leg leg = IborLeg(schedule, index).withNotionals(100.0);
        Cap cap(leg, {0.03});
        const auto surface = [&](VolatilityType type, Real shift) {
            return Handle<OptionletVolatilityStructure>(
                ext::make_shared<ConstantOptionletVolatility>(0, NullCalendar(), Following, 0.2,
                                                              dc, type, shift));
        };
        tried("Black cap: normal volatility", [&] {
            BlackCapFloorEngine(curve, surface(Normal, 0.0));
            return 0.0;
        });
        tried("Bachelier cap: lognormal volatility", [&] {
            BachelierCapFloorEngine(curve, surface(ShiftedLognormal, 0.0));
            return 0.0;
        });
        tried("Black cap: other displacement", [&] {
            BlackCapFloorEngine(curve, surface(ShiftedLognormal, 0.01), 0.02);
            return 0.0;
        });
        cap.setPricingEngine(ext::make_shared<BlackCapFloorEngine>(none, 0.2));
        tried("Black cap: no curve", [&] { return cap.NPV(); });
        cap.setPricingEngine(ext::make_shared<BachelierCapFloorEngine>(none, 0.2));
        tried("Bachelier cap: no curve", [&] { return cap.NPV(); });
    }

    // swap with counterparty risk
    {
        const auto index = ext::make_shared<Euribor6M>(curve);
        const ext::shared_ptr<VanillaSwap> swap =
            MakeVanillaSwap(5 * Years, index, 0.03).withNominal(100.0);
        const Handle<DefaultProbabilityTermStructure> nobody;
        const Handle<DefaultProbabilityTermStructure> hazard(
            ext::make_shared<FlatHazardRate>(today, 0.02, dc));
        const Handle<PricingEngine> noEngine;
        const auto value = [&](const std::function<ext::shared_ptr<PricingEngine>()>& engine) {
            swap->setPricingEngine(engine());
            return swap->NPV();
        };
        tried("cva: nothing but the investor", [&] {
            return value([&] {
                return ext::make_shared<CounterpartyAdjSwapEngine>(none, noEngine, nobody, 0.4,
                                                                   hazard);
            });
        });
        tried("cva: no probability", [&] {
            return value([&] {
                return ext::make_shared<CounterpartyAdjSwapEngine>(curve, noEngine, nobody, 0.4,
                                                                   hazard);
            });
        });
        tried("cva: no probability at all", [&] {
            return value([&] {
                return ext::make_shared<CounterpartyAdjSwapEngine>(curve, noEngine, nobody, 0.4);
            });
        });
        tried("cva: no engine", [&] {
            return value([&] {
                return ext::make_shared<CounterpartyAdjSwapEngine>(curve, noEngine, hazard, 0.4);
            });
        });
        tried("cva: volatility without a curve", [&] {
            return value([&] {
                return ext::make_shared<CounterpartyAdjSwapEngine>(none, 0.2, hazard, 0.4);
            });
        });
        tried("cva: all", [&] {
            return value([&] {
                return ext::make_shared<CounterpartyAdjSwapEngine>(curve, 0.2, hazard, 0.4);
            });
        });
        tried("cva: floating leg of swap rates", [&] {
            CounterpartyAdjSwapEngine engine(curve, 0.2, hazard, 0.4);
            auto* a = dynamic_cast<VanillaSwap::arguments*>(engine.getArguments());
            swap->setupArguments(a);
            // paid in the past, so nobody asks for its rate
            a->legs[1].insert(a->legs[1].begin(),
                              ext::make_shared<FloatingRateCoupon>(
                                  today - 10, 100.0, today - 375, today - 10, 2,
                                  ext::make_shared<EuriborSwapIsdaFixA>(5 * Years, curve)));
            engine.calculate();
            return 0.0;
        });
    }

    // swap in two currencies
    {
        const Leg pay = {ext::make_shared<SimpleCashFlow>(100.0, today),
                         ext::make_shared<SimpleCashFlow>(100.0, today + 365)};
        const Leg receive = {ext::make_shared<SimpleCashFlow>(120.0, today),
                             ext::make_shared<SimpleCashFlow>(110.0, today + 365)};
        const Currency eur = EURCurrency(), usd = USDCurrency();
        ConstNotionalCrossCurrencySwap swap(pay, eur, receive, usd);
        const auto value = [&](const Handle<YieldTermStructure>& domestic,
                               const Handle<YieldTermStructure>& foreign, const Handle<Quote>& fx,
                               const ext::optional<bool>& include, const Date& settlement,
                               const Date& npvDate, const Date& fxDate) {
            swap.setPricingEngine(ext::make_shared<DiscountingConstNotionalCrossCurrencySwapEngine>(
                eur, domestic, usd, foreign, fx, include, settlement, npvDate, fxDate));
            return swap.NPV();
        };
        const ext::optional<bool> unset = ext::nullopt;
        const Date nil;
        tried("two currencies: nothing",
              [&] { return value(none, none, noQuote, unset, nil, nil, nil); });
        tried("two currencies: no foreign curve",
              [&] { return value(curve, none, noQuote, unset, nil, nil, nil); });
        tried("two currencies: no spot",
              [&] { return value(curve, other, noQuote, unset, nil, nil, nil); });
        tried("two currencies: other reference date",
              [&] { return value(curve, later, spot, unset, nil, nil, nil); });
        tried("two currencies: early settlement",
              [&] { return value(curve, other, spot, unset, today - 1, nil, nil); });
        tried("two currencies: early npv date",
              [&] { return value(curve, other, spot, unset, nil, today - 1, nil); });
        tried("two currencies: early fx date",
              [&] { return value(curve, other, spot, unset, nil, nil, today - 1); });
        tried("two currencies: without flows of today",
              [&] { return value(curve, other, spot, false, nil, nil, nil); });
        tried("two currencies: with flows of today",
              [&] { return value(curve, other, spot, true, nil, nil, nil); });
        tried("two currencies: as the settings say, without",
              [&] { return value(curve, other, spot, unset, nil, nil, nil); });
        Settings::instance().includeReferenceDateEvents() = true;
        tried("two currencies: as the settings say, with",
              [&] { return value(curve, other, spot, unset, nil, nil, nil); });
        Settings::instance().includeReferenceDateEvents() = false;
        ConstNotionalCrossCurrencySwap third(pay, eur, receive, JPYCurrency());
        third.setPricingEngine(ext::make_shared<DiscountingConstNotionalCrossCurrencySwapEngine>(
            eur, curve, usd, other, spot));
        tried("two currencies: third currency", [&] { return third.NPV(); });
        tried("two currencies: sizes of currencies", [&] {
            return ConstNotionalCrossCurrencySwap({pay, receive}, {true, false}, {eur}).NPV();
        });
        tried("two currencies: sizes of legs and currencies", [&] {
            return ConstNotionalCrossCurrencySwap({pay, receive}, {true}, {eur, usd}).NPV();
        });
        tried("two currencies: other arguments", [&] {
            Swap::arguments a;
            swap.setupArguments(&a);
            return 0.0;
        });
        class Plain : public GenericEngine<ConstNotionalCrossCurrencySwap::arguments, Swap::results> {
          public:
            void calculate() const override { results_.value = 0.0; }
        };
        swap.setPricingEngine(ext::make_shared<Plain>());
        tried("two currencies: other results", [&] { return swap.NPV(); });
        class Sizes : public ConstNotionalCrossCurrencySwap::engine {
          public:
            explicit Sizes(int n) : n_(n) {}
            void calculate() const override {
                results_.value = 0.0;
                (n_ == 0 ? results_.inCcyLegNPV :
                 n_ == 1 ? results_.inCcyLegBPS : results_.npvDateDiscounts).resize(3);
            }
          private:
            int n_;
        };
        for (int n = 0; n < 3; ++n) {
            swap.setPricingEngine(ext::make_shared<Sizes>(n));
            tried("two currencies: wrong number " + std::to_string(n), [&] { return swap.NPV(); });
        }
        ConstNotionalCrossCurrencySwap::arguments a;
        a.legs = {pay};
        a.payer = {1.0};
        tried("two currencies: arguments", [&] { a.validate(); return 0.0; });
    }

    // options
    const Date expiry = today + 365;
    const auto process = [&](Rate r, Rate q, const DayCounter& rc) {
        return ext::make_shared<GeneralizedBlackScholesProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), flat(today, q, dc),
            flat(today, r, rc),
            Handle<BlackVolTermStructure>(
                ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.25, dc)));
    };
    const auto european = ext::make_shared<EuropeanExercise>(expiry);
    {
        const auto call = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
        ContinuousAveragingAsianOption asian(Average::Geometric, today - 100, call, european);
        asian.setPricingEngine(
            ext::make_shared<AnalyticContinuousGeometricAveragePriceAsianEngine>(
                process(0.05, 0.02, dc)));
        tried("Asian: seasoned", [&] { return asian.NPV(); });
        const std::pair<DoubleBarrier::Type, std::string> types[] = {
            {DoubleBarrier::KIKO, "KIKO"}, {DoubleBarrier::KOKI, "KOKI"}};
        for (const auto& type : types) {
            for (const auto& side : {Option::Call, Option::Put}) {
                DoubleBarrierOption option(type.first, 80.0, 120.0, 0.0,
                                           ext::make_shared<PlainVanillaPayoff>(side, 100.0),
                                           european);
                option.setPricingEngine(
                    ext::make_shared<AnalyticDoubleBarrierEngine>(process(0.05, 0.02, dc)));
                tried("double barrier: " + type.second + (side == Option::Call ? " call" : " put"),
                      [&] { return option.NPV(); });
            }
        }
        for (const auto& side : {Option::Call, Option::Put}) {
            // the arguments alone, which nobody validates
            AnalyticDoubleBarrierEngine engine(process(0.05, 0.02, dc));
            auto* a = dynamic_cast<DoubleBarrierOption::arguments*>(engine.getArguments());
            a->payoff = ext::make_shared<PlainVanillaPayoff>(side, 100.0);
            a->exercise = european;
            a->barrier_lo = 80.0;
            a->barrier_hi = 120.0;
            tried(std::string("double barrier: no type") + (side == Option::Call ? " call" : " put"),
                  [&] { engine.calculate(); return 0.0; });
        }
        const auto digital = [](Option::Type side) { return ext::make_shared<CashOrNothingPayoff>(side, 110.0, 10.0); };
        for (const auto& [name, discount, dividend] : {std::tuple<std::string, Real, Real>("no discount", 0.0, 0.9),
                                                       {"no discounts", 0.0, 0.0},
                                                       {"no dividend discount", 0.9, 0.0}}) {
            tried("at hit: " + name, [&, discount = discount, dividend = dividend] {
                return AmericanPayoffAtHit(100.0, discount, dividend, 0.04, digital(Option::Call)).value();
            });
            tried("at expiry: " + name, [&, discount = discount, dividend = dividend] {
                return AmericanPayoffAtExpiry(100.0, discount, dividend, 0.04, digital(Option::Call), true).value();
            });
        }
        tried("at hit: no type", [&] {
            return AmericanPayoffAtHit(100.0, 0.9, 0.95, 0.04, digital(Option::Type(0))).value();
        });
        tried("at expiry: no type", [&] {
            return AmericanPayoffAtExpiry(100.0, 0.9, 0.95, 0.04, digital(Option::Type(0)), true).value();
        });
        SimpleChooserOption chooser(today + 100, 100.0, european);
        chooser.setPricingEngine(
            ext::make_shared<AnalyticSimpleChooserEngine>(process(0.05, 0.02, Actual360())));
        tried("chooser: day counters", [&] { return chooser.NPV(); });
        tried("Heston: no engine", [&] {
            AnalyticHestonEngine::AP_Helper(1.0, 100.0, 100.0, AnalyticHestonEngine::OptimalCV,
                                            nullptr);
            return 0.0;
        });
        tried("Heston: gaussian without an engine", [&] {
            AnalyticHestonEngine::AP_Helper(1.0, 100.0, 100.0, AnalyticHestonEngine::Gatheral,
                                            nullptr);
            return 0.0;
        });
    }

    // partial-time barrier options
    {
        PartialTimeBarrierOption noType(Barrier::Type(-1), PartialBarrier::Start, 120.0, 0.0, today + 180,
                                        ext::make_shared<PlainVanillaPayoff>(Option::Put, 90.0), european);
        noType.setPricingEngine(ext::make_shared<AnalyticPartialTimeBarrierOptionEngine>(process(0.05, 0.02, dc)));
        tried("partial without a type, start, put 90, barrier 120", [&] { return noType.NPV(); });
        const std::pair<Barrier::Type, std::string> types[] = {{Barrier::DownIn, "down-in"},
                                                               {Barrier::UpIn, "up-in"},
                                                               {Barrier::DownOut, "down-out"},
                                                               {Barrier::UpOut, "up-out"}};
        const std::pair<PartialBarrier::Range, std::string> ranges[] = {
            {PartialBarrier::Start, "start"},
            {PartialBarrier::EndB1, "end B1"},
            {PartialBarrier::EndB2, "end B2"}};
        const auto engine =
            ext::make_shared<AnalyticPartialTimeBarrierOptionEngine>(process(0.05, 0.02, dc));
        for (const auto& type : types) {
            for (const auto& range : ranges) {
                for (const auto& side : {Option::Call, Option::Put}) {
                    for (Real strike : {90.0, 110.0}) {
                        for (Real barrier : {85.0, 100.0, 120.0}) {
                            PartialTimeBarrierOption option(
                                type.first, range.first, barrier, 0.0, today + 180,
                                ext::make_shared<PlainVanillaPayoff>(side, strike), european);
                            option.setPricingEngine(engine);
                            tried("partial " + type.second + ", " + range.second +
                                      (side == Option::Call ? ", call " : ", put ") +
                                      std::to_string(int(strike)) + ", barrier " +
                                      std::to_string(int(barrier)),
                                  [&] { return option.NPV(); });
                        }
                    }
                }
            }
        }
    }

    out.write();
    return 0;
}
