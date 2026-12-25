// Every engine that prices with a Black-Scholes process, on a market in which the rates, the dividend yields and the
// volatilities are not flat and have different day counters. C++ asks each curve by date; an engine that measures the
// time once and uses it for all curves gives another price. Then the same options where the rates or the volatilities
// end before the expiry (an engine that extrapolates on its own gives a price where C++ refuses), where the
// volatilities depend on the strike, and where there is almost or exactly no volatility.

#include <ql/quantlib.hpp>
#include <cmath>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    // The market. Nothing is flat, and no two curves of an engine share a day counter, so that an engine that takes a
    // rate, a volatility or a time from the wrong curve gives another price.
    struct Market {
        Date today = Date(17, May, 2023);
        bool smile = false;
        Handle<Quote> spot1{ext::make_shared<SimpleQuote>(100.0)}, spot2{ext::make_shared<SimpleQuote>(95.0)};
        Handle<YieldTermStructure> r, q1, q2;
        Handle<BlackVolTermStructure> vol1, vol2;
        ext::shared_ptr<GeneralizedBlackScholesProcess> p1, p2;

        // Rates to 36 months and volatilities to 24 months, or one of them only to 8 months, which is before the options
        // expire. With a smile an engine that takes the volatility at another strike gives another price.
        explicit Market(const std::string& kind) {
            Settings::instance().evaluationDate() = today;
            const bool shortRates = kind == "short_rates", shortVols = kind == "short_vols";
            smile = kind.find("smile") != std::string::npos;
            const std::vector<Date> d =
                shortRates ? std::vector<Date>{today, today + 2 * Months, today + 5 * Months, today + 8 * Months}
                           : std::vector<Date>{today, today + 6 * Months, today + 12 * Months, today + 36 * Months};
            r = zero(d, {0.02, 0.035, 0.045, 0.04}, Actual360());
            q1 = zero(d, {0.01, 0.015, 0.025, 0.03}, Actual365Fixed());
            q2 = zero(d, {0.03, 0.02, 0.015, 0.01}, Thirty360(Thirty360::European));
            const std::vector<Date> v =
                shortVols ? std::vector<Date>{today + 2 * Months, today + 5 * Months, today + 8 * Months}
                          : std::vector<Date>{today + 3 * Months, today + 9 * Months, today + 24 * Months};
            // almost or exactly no volatility: some formulas divide zero by zero, and C++ gives the price of the limit
            // only where it takes std::max(0.0, NaN) = 0.0
            const Real c = kind == "tiny_vols" ? 1.0e-6 : kind == "zero_vols" ? 0.0 : 1.0;
            vol1 = vol(v, {0.22 * c, 0.27 * c, 0.30 * c}, Business252(TARGET()), kind == "narrow_smile");
            vol2 = vol(v, {0.30 * c, 0.28 * c, 0.33 * c}, Actual360(), kind == "narrow_smile");
            p1 = ext::make_shared<GeneralizedBlackScholesProcess>(spot1, q1, r, vol1);
            p2 = ext::make_shared<GeneralizedBlackScholesProcess>(spot2, q2, r, vol2);
        }
        static Handle<YieldTermStructure> zero(const std::vector<Date>& d, const std::vector<Rate>& y,
                                               const DayCounter& dc) {
            return Handle<YieldTermStructure>(ext::make_shared<ZeroCurve>(d, y, dc));
        }
        Handle<BlackVolTermStructure> vol(const std::vector<Date>& d, const std::vector<Volatility>& v,
                                          const DayCounter& dc, bool narrow) const {
            if (!smile)
                return Handle<BlackVolTermStructure>(ext::make_shared<BlackVarianceCurve>(today, d, v, dc));
            // the narrow smile ends before the strikes of the options
            const std::vector<Real> strikes = narrow ? std::vector<Real>{99.0, 100.0, 101.0}
                                                     : std::vector<Real>{0.5, 40.0, 80.0, 100.0, 120.0, 250.0, 2000.0},
                                    factors = narrow ? std::vector<Real>{1.01, 1.0, 0.99}
                                                     : std::vector<Real>{2.0, 1.5, 1.15, 1.0, 0.92, 1.1, 1.3};
            Matrix vols(strikes.size(), d.size());
            for (Size i = 0; i < strikes.size(); ++i)
                for (Size j = 0; j < d.size(); ++j)
                    vols[i][j] = factors[i] * v[j];
            return Handle<BlackVolTermStructure>(
                ext::make_shared<BlackVarianceSurface>(today, TARGET(), d, strikes, vols, dc));
        }
    };

    void put(json& j, const std::string& name, const std::function<Real()>& f) {
        try {
            const Real x = f();
            if (std::isfinite(x) && x != Null<Real>())
                j[name] = x;
        } catch (const std::exception&) {
        }
    }

    // price and greeks, or "refused" if there is no price
    json results(Instrument& i) {
        json j = json::object();
        try {
            j["npv"] = i.NPV();
        } catch (const std::exception& e) {
            return json{{"refused", e.what()}};
        }
        if (auto* o = dynamic_cast<OneAssetOption*>(&i)) {
            put(j, "delta", [&] { return o->delta(); });
            put(j, "gamma", [&] { return o->gamma(); });
            put(j, "theta", [&] { return o->theta(); });
            put(j, "vega", [&] { return o->vega(); });
            put(j, "rho", [&] { return o->rho(); });
            put(j, "dividendRho", [&] { return o->dividendRho(); });
        }
        return j;
    }

    void run(const Market& m, const std::function<void(const std::string&, const json&)>& emit) {
        const Date today = m.today, T = today + 10 * Months, T2 = today + 14 * Months, reset = today + 4 * Months;
        const auto p1 = m.p1, p2 = m.p2;
        const Real rho = 0.4;
        const Handle<Quote> rhoQ(ext::make_shared<SimpleQuote>(rho));
        const auto eu = ext::make_shared<EuropeanExercise>(T), eu2 = ext::make_shared<EuropeanExercise>(T2);
        const auto am = ext::make_shared<AmericanExercise>(today, T);
        const auto amAtExpiry = ext::make_shared<AmericanExercise>(today, T, true);
        const auto call = ext::make_shared<PlainVanillaPayoff>(Option::Call, 105.0);
        const auto put = ext::make_shared<PlainVanillaPayoff>(Option::Put, 98.0);
        const auto cash = ext::make_shared<CashOrNothingPayoff>(Option::Call, 115.0, 10.0);
        const DividendSchedule dividends = DividendVector({today + 2 * Months, today + 7 * Months}, {1.5, 2.0});

        const auto price = [&](const std::string& name, Instrument&& i, const ext::shared_ptr<PricingEngine>& e) {
            i.setPricingEngine(e);
            emit(name, results(i));
        };

        // vanilla
        for (const auto& [side, payoff] : {std::pair{"call", call}, std::pair{"put", put}}) {
            const std::string s = side;
            price("european_" + s, VanillaOption(payoff, eu), ext::make_shared<AnalyticEuropeanEngine>(p1));
            price("dividend_european_" + s, VanillaOption(payoff, eu),
                  ext::make_shared<AnalyticDividendEuropeanEngine>(p1, dividends));
            price("cash_dividend_european_" + s, VanillaOption(payoff, eu),
                  ext::make_shared<CashDividendEuropeanEngine>(p1, dividends));
            price("integral_" + s, VanillaOption(payoff, eu), ext::make_shared<IntegralEngine>(p1));
            price("binomial_" + s, VanillaOption(payoff, am),
                  ext::make_shared<BinomialVanillaEngine<CoxRossRubinstein>>(p1, 101));
            price("fd_european_" + s, VanillaOption(payoff, eu),
                  ext::make_shared<FdBlackScholesVanillaEngine>(p1, 50, 100));
            price("fd_dividend_" + s, VanillaOption(payoff, am),
                  ext::make_shared<FdBlackScholesVanillaEngine>(p1, dividends, 50, 100));
            price("fd_american_" + s, VanillaOption(payoff, am),
                  ext::make_shared<FdBlackScholesVanillaEngine>(p1, 50, 100));
            price("fd_shout_" + s, VanillaOption(payoff, am),
                  ext::make_shared<FdBlackScholesShoutEngine>(p1, 50, 100));
            price("barone_adesi_whaley_" + s, VanillaOption(payoff, am),
                  ext::make_shared<BaroneAdesiWhaleyApproximationEngine>(p1));
            price("bjerksund_stensland_" + s, VanillaOption(payoff, am),
                  ext::make_shared<BjerksundStenslandApproximationEngine>(p1));
            price("ju_quadratic_" + s, VanillaOption(payoff, am),
                  ext::make_shared<JuQuadraticApproximationEngine>(p1));
            price("qd_plus_" + s, VanillaOption(payoff, am), ext::make_shared<QdPlusAmericanEngine>(p1));
            price("qd_fp_" + s, VanillaOption(payoff, am), ext::make_shared<QdFpAmericanEngine>(p1));
            price("fft_" + s, VanillaOption(payoff, eu), ext::make_shared<FFTVanillaEngine>(p1));
        }
        price("digital_american_at_hit", VanillaOption(cash, am), ext::make_shared<AnalyticDigitalAmericanEngine>(p1));
        price("digital_american_at_expiry", VanillaOption(cash, amAtExpiry),
              ext::make_shared<AnalyticDigitalAmericanEngine>(p1));
        price("digital_american_ko", VanillaOption(cash, amAtExpiry),
              ext::make_shared<AnalyticDigitalAmericanKOEngine>(p1));

        // barrier
        const auto barrier = [&](Barrier::Type t, const ext::shared_ptr<StrikedTypePayoff>& payoff) {
            return BarrierOption(t, t == Barrier::DownIn || t == Barrier::DownOut ? 80.0 : 125.0, 3.0, payoff, eu);
        };
        const std::vector<std::pair<std::string, Barrier::Type>> types = {{"down_in", Barrier::DownIn},
                                                                         {"up_in", Barrier::UpIn},
                                                                         {"down_out", Barrier::DownOut},
                                                                         {"up_out", Barrier::UpOut}};
        for (const auto& [n, t] : types) {
            price("barrier_" + n + "_call", barrier(t, call), ext::make_shared<AnalyticBarrierEngine>(p1));
            price("barrier_" + n + "_put", barrier(t, put), ext::make_shared<AnalyticBarrierEngine>(p1));
            price("fd_barrier_" + n, barrier(t, put), ext::make_shared<FdBlackScholesBarrierEngine>(p1, 50, 100));
            price("binomial_barrier_" + n, barrier(t, put),
                  ext::make_shared<BinomialBarrierEngine<CoxRossRubinstein, DiscretizedBarrierOption>>(p1, 100));
            price("binary_barrier_" + n,
                  BarrierOption(t, t == Barrier::DownIn || t == Barrier::DownOut ? 80.0 : 125.0, 0.0, cash,
                                amAtExpiry),
                  ext::make_shared<AnalyticBinaryBarrierEngine>(p1));
        }
        price("fd_rebate", barrier(Barrier::DownOut, put), ext::make_shared<FdBlackScholesRebateEngine>(p1, 50, 100));
        price("soft_barrier_out", SoftBarrierOption(Barrier::DownOut, 75.0, 85.0, call, eu),
              ext::make_shared<AnalyticSoftBarrierEngine>(p1));
        price("soft_barrier_in", SoftBarrierOption(Barrier::DownIn, 75.0, 85.0, call, eu),
              ext::make_shared<AnalyticSoftBarrierEngine>(p1));
        for (const auto& [n, range] : {std::pair{"start", PartialBarrier::Start}, std::pair{"end_b1", PartialBarrier::EndB1},
                                       std::pair{"end_b2", PartialBarrier::EndB2}})
            price(std::string("partial_time_barrier_") + n,
                  PartialTimeBarrierOption(Barrier::DownOut, range, 85.0, 0.0, reset, call, eu),
                  ext::make_shared<AnalyticPartialTimeBarrierOptionEngine>(p1));
        price("two_asset_barrier", TwoAssetBarrierOption(Barrier::DownOut, 80.0, call, eu),
              ext::make_shared<AnalyticTwoAssetBarrierEngine>(p1, p2, rhoQ));
        price("double_barrier", DoubleBarrierOption(DoubleBarrier::KnockOut, 75.0, 140.0, 0.0, call, eu),
              ext::make_shared<AnalyticDoubleBarrierEngine>(p1));
        price("suo_wang_double_barrier", DoubleBarrierOption(DoubleBarrier::KnockOut, 75.0, 140.0, 0.0, call, eu),
              ext::make_shared<SuoWangDoubleBarrierEngine>(p1));
        price("binomial_double_barrier", DoubleBarrierOption(DoubleBarrier::KnockOut, 75.0, 140.0, 0.0, call, eu),
              ext::make_shared<BinomialDoubleBarrierEngine<CoxRossRubinstein>>(p1, 100));
        price("double_barrier_binary_out",
              DoubleBarrierOption(DoubleBarrier::KnockOut, 75.0, 140.0, 0.0,
                                  ext::make_shared<CashOrNothingPayoff>(Option::Call, 0.0, 10.0), eu),
              ext::make_shared<AnalyticDoubleBarrierBinaryEngine>(p1));
        price("double_barrier_binary_kiko",
              DoubleBarrierOption(DoubleBarrier::KIKO, 75.0, 140.0, 0.0,
                                  ext::make_shared<CashOrNothingPayoff>(Option::Call, 0.0, 10.0), am),
              ext::make_shared<AnalyticDoubleBarrierBinaryEngine>(p1));
        price("perturbative_barrier",
              BarrierOption(Barrier::UpOut, 125.0, 0.0, put, eu),
              ext::make_shared<PerturbativeBarrierOptionEngine>(p1, 1, false));

        // asian
        std::vector<Date> fixings;
        for (Integer i = 1; i <= 10; ++i)
            fixings.push_back(today + i * Months);
        const auto discrete = [&](Average::Type t) { return DiscreteAveragingAsianOption(t, t == Average::Geometric ? 1.0 : 0.0, 0, fixings, call, eu); };
        price("continuous_geometric_asian", ContinuousAveragingAsianOption(Average::Geometric, call, eu),
              ext::make_shared<AnalyticContinuousGeometricAveragePriceAsianEngine>(p1));
        price("discrete_geometric_asian", discrete(Average::Geometric),
              ext::make_shared<AnalyticDiscreteGeometricAveragePriceAsianEngine>(p1));
        price("discrete_geometric_strike_asian", discrete(Average::Geometric),
              ext::make_shared<AnalyticDiscreteGeometricAverageStrikeAsianEngine>(p1));
        price("choi_asian",
              DiscreteAveragingAsianOption(Average::Arithmetic, 0.0, 0, {today + 3 * Months, today + 6 * Months, T},
                                           call, eu),
              ext::make_shared<ChoiAsianEngine>(p1));
        price("turnbull_wakeman_asian", discrete(Average::Arithmetic),
              ext::make_shared<TurnbullWakemanAsianEngine>(p1));
        price("fd_asian", discrete(Average::Arithmetic), ext::make_shared<FdBlackScholesAsianEngine>(p1, 40, 50, 20));
        const Handle<Quote> average(ext::make_shared<SimpleQuote>(101.0));
        price("levy_asian", ContinuousAveragingAsianOption(Average::Arithmetic, today - 30, call, eu),
              ext::make_shared<ContinuousArithmeticAsianLevyEngine>(p1, average));
        price("vecer_asian", ContinuousAveragingAsianOption(Average::Arithmetic, call, eu),
              ext::make_shared<ContinuousArithmeticAsianVecerEngine>(p1, average, today, 50, 50));

        // cliquet, forward, quanto
        const auto percent = ext::make_shared<PercentageStrikePayoff>(Option::Call, 1.02);
        const std::vector<Date> resets = {today + 3 * Months, today + 6 * Months};
        price("cliquet", CliquetOption(percent, eu, resets), ext::make_shared<AnalyticCliquetEngine>(p1));
        price("performance", CliquetOption(percent, eu, resets), ext::make_shared<AnalyticPerformanceEngine>(p1));
        price("forward", ForwardVanillaOption(1.05, reset, call, eu),
              ext::make_shared<ForwardVanillaEngine<AnalyticEuropeanEngine>>(p1));
        price("forward_performance", ForwardVanillaOption(1.05, reset, call, eu),
              ext::make_shared<ForwardPerformanceVanillaEngine<AnalyticEuropeanEngine>>(p1));
        price("quanto", QuantoVanillaOption(call, eu),
              ext::make_shared<QuantoEngine<VanillaOption, AnalyticEuropeanEngine>>(p1, m.q2, m.vol2, rhoQ));

        // exotic
        price("margrabe_european", MargrabeOption(1, 1, eu),
              ext::make_shared<AnalyticEuropeanMargrabeEngine>(p1, p2, rho));
        price("margrabe_american", MargrabeOption(1, 1, am),
              ext::make_shared<AnalyticAmericanMargrabeEngine>(p1, p2, rho));
        price("simple_chooser", SimpleChooserOption(reset, 102.0, eu),
              ext::make_shared<AnalyticSimpleChooserEngine>(p1));
        price("complex_chooser", ComplexChooserOption(reset, 105.0, 98.0, eu, eu2),
              ext::make_shared<AnalyticComplexChooserEngine>(p1));
        price("compound", CompoundOption(ext::make_shared<PlainVanillaPayoff>(Option::Call, 5.0),
                                         ext::make_shared<EuropeanExercise>(reset), call, eu),
              ext::make_shared<AnalyticCompoundOptionEngine>(p1));
        price("holder_extensible", HolderExtensibleOption(Option::Call, 1.0, T, 105.0, call,
                                                          ext::make_shared<EuropeanExercise>(reset)),
              ext::make_shared<AnalyticHolderExtensibleOptionEngine>(p1));
        price("writer_extensible",
              WriterExtensibleOption(ext::make_shared<PlainVanillaPayoff>(Option::Call, 98.0),
                                     ext::make_shared<EuropeanExercise>(reset), call, eu),
              ext::make_shared<AnalyticWriterExtensibleOptionEngine>(p1));
        price("two_asset_correlation", TwoAssetCorrelationOption(Option::Call, 100.0, 96.0, eu),
              ext::make_shared<AnalyticTwoAssetCorrelationEngine>(p1, p2, rhoQ));

        // lookback
        price("fixed_lookback", ContinuousFixedLookbackOption(104.0, call, eu),
              ext::make_shared<AnalyticContinuousFixedLookbackEngine>(p1));
        price("floating_lookback",
              ContinuousFloatingLookbackOption(96.0, ext::make_shared<FloatingTypePayoff>(Option::Call), eu),
              ext::make_shared<AnalyticContinuousFloatingLookbackEngine>(p1));
        price("partial_fixed_lookback", ContinuousPartialFixedLookbackOption(reset, call, eu),
              ext::make_shared<AnalyticContinuousPartialFixedLookbackEngine>(p1));
        price("partial_floating_lookback",
              ContinuousPartialFloatingLookbackOption(96.0, 1.1, reset,
                                                      ext::make_shared<FloatingTypePayoff>(Option::Call), eu),
              ext::make_shared<AnalyticContinuousPartialFloatingLookbackEngine>(p1));

        // basket
        const auto spread = ext::make_shared<SpreadBasketPayoff>(ext::make_shared<PlainVanillaPayoff>(Option::Call, 4.0));
        const std::vector<ext::shared_ptr<GeneralizedBlackScholesProcess>> both = {p1, p2};
        Matrix correlation(2, 2, 1.0);
        correlation[0][1] = correlation[1][0] = rho;
        price("kirk", BasketOption(spread, eu), ext::make_shared<KirkEngine>(p1, p2, rho));
        price("bjerksund_stensland_spread", BasketOption(spread, eu),
              ext::make_shared<BjerksundStenslandSpreadEngine>(p1, p2, rho));
        price("operator_splitting_first", BasketOption(spread, eu),
              ext::make_shared<OperatorSplittingSpreadEngine>(p1, p2, rho, OperatorSplittingSpreadEngine::First));
        price("operator_splitting_second", BasketOption(spread, eu),
              ext::make_shared<OperatorSplittingSpreadEngine>(p1, p2, rho, OperatorSplittingSpreadEngine::Second));
        price("pearson", BasketOption(spread, eu), ext::make_shared<PearsonSpreadEngine>(p1, p2, rho));
        price("stulz_min", BasketOption(ext::make_shared<MinBasketPayoff>(put), eu),
              ext::make_shared<StulzEngine>(p1, p2, rho));
        price("fd_2d", BasketOption(ext::make_shared<MinBasketPayoff>(put), am),
              ext::make_shared<Fd2dBlackScholesVanillaEngine>(p1, p2, rho, 30, 30, 20));
        const auto mean = ext::make_shared<AverageBasketPayoff>(call, Array{0.6, 0.4});
        price("single_factor_basket", BasketOption(mean, eu),
              ext::make_shared<SingleFactorBsmBasketEngine>(both));
        price("choi_basket", BasketOption(mean, eu), ext::make_shared<ChoiBasketEngine>(both, correlation, 10.0));
        price("choi_zero_weight",
              BasketOption(ext::make_shared<AverageBasketPayoff>(call, Array{1.0, 0.0}), eu),
              ext::make_shared<ChoiBasketEngine>(both, correlation, 10.0));
        price("deng_li_zhou_basket",
              BasketOption(ext::make_shared<AverageBasketPayoff>(
                               ext::make_shared<PlainVanillaPayoff>(Option::Call, 4.0), Array{1.0, -1.0}), eu),
              ext::make_shared<DengLiZhouBasketEngine>(both, correlation));

        // finite differences with other processes, a quanto adjustment and local volatilities
        const auto cir = ext::make_shared<CoxIngersollRossProcess>(1.2188, 0.02438, 0.0183, 0.0183);
        const auto quanto = ext::make_shared<FdmQuantoHelper>(*m.r, *m.q2, *m.vol2, 0.3, 95.0);
        const FdmSchemeDesc douglas = FdmSchemeDesc::Douglas();
        price("fd_cir", VanillaOption(call, eu),
              ext::make_shared<FdCIRVanillaEngine>(cir, p1, 20, 40, 20, 0, 0.00789, FdmSchemeDesc::ModifiedHundsdorfer()));
        price("fd_cev", VanillaOption(call, eu), ext::make_shared<FdCEVVanillaEngine>(100.0, 0.3, 0.9, m.r, 20, 60));
        price("fd_sabr", VanillaOption(call, eu),
              ext::make_shared<FdSabrVanillaEngine>(100.0, 0.3, 0.9, 0.4, -0.3, m.r, 20, 60, 20));
        price("fd_quanto", VanillaOption(call, eu),
              ext::make_shared<FdBlackScholesVanillaEngine>(p1, quanto, 50, 100, 0, douglas));
        // with a smile this price moves by 3e-7 when the inputs change in their last bit
        if (!m.smile)
            price("fd_local_vol", VanillaOption(call, eu),
                  ext::make_shared<FdBlackScholesVanillaEngine>(p1, 50, 100, 0, douglas, true, 0.25));
        const auto value = [&](const std::string& name, const std::function<Real()>& f) {
            json j;
            try {
                j["npv"] = f();
            } catch (const std::exception& e) {
                j = json{{"refused", e.what()}};
            }
            emit(name, j);
        };
        value("multi_strike_mesher", [&] {
            return FdmBlackScholesMultiStrikeMesher(21, p1, p1->time(T), {90.0, 110.0}).locations().front();
        });

        // equity cash flows in another currency
        const auto index = ext::make_shared<EquityIndex>("eq", TARGET(), EURCurrency(), m.r, m.q1, m.spot1);
        for (const bool growthOnly : {true, false})
            value(growthOnly ? "equity_quanto_growth" : "equity_quanto_total", [&] {
                EquityCashFlow c(1000.0, index, today + 2 * Months, today + 9 * Months, T, growthOnly);
                c.setPricer(ext::make_shared<EquityQuantoCashFlowPricer>(m.q2, m.vol1, m.vol2, rhoQ));
                return c.amount();
            });

        // variance swap
        std::vector<Real> calls, puts;
        for (Integer i = 0; i <= 8; ++i) {
            calls.push_back(100.0 + 5.0 * i);
            puts.push_back(100.0 - 5.0 * i);
        }
        price("variance_swap", VarianceSwap(Position::Long, 0.04, 50000.0, today, T),
              ext::make_shared<ReplicatingVarianceSwapEngine>(p1, 5.0, calls, puts));
    }

}

int main() {
    ReferenceWriter out("pricingengines/v143_mixed_daycounters", QL_VERSION, "v143_mixed_daycounters_probe");
    // in most markets only the price matters, or the refusal; a price that is not a number is null in the file
    for (const std::string market :
         {"", "smile", "narrow_smile", "short_rates", "short_vols", "tiny_vols", "zero_vols"}) {
        const bool priceOnly = !market.empty() && market != "smile";
        run(Market(market), [&](const std::string& name, const json& values) {
            out.addCase(market.empty() ? name : market + "/" + name, json::object(),
                        priceOnly && values.contains("npv") ? json{{"npv", values["npv"]}} : values);
        });
    }
    out.write();
    return 0;
}
