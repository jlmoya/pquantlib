// What each option engine says to payoffs, exercises and other terms that it does not price.
// A case has the message for every option, or "priced"; the cases "prices/..." have the prices of those. A price below
// the smallest normal number is one that C++ reads without having set it, and is left out.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/asian/analytic_cont_geom_av_price_heston.hpp>
#include <ql/experimental/asian/analytic_discr_geom_av_price_heston.hpp>
#include <ql/experimental/barrieroption/binomialdoublebarrierengine.hpp>
#include <ql/experimental/barrieroption/discretizeddoublebarrieroption.hpp>
#include <ql/experimental/barrieroption/mcdoublebarrierengine.hpp>
#include <ql/experimental/barrieroption/perturbativebarrieroptionengine.hpp>
#include <ql/experimental/barrieroption/suowangdoublebarrierengine.hpp>
#include <ql/experimental/barrieroption/vannavolgabarrierengine.hpp>
#include <ql/experimental/barrieroption/vannavolgadoublebarrierengine.hpp>
#include <ql/experimental/exoticoptions/continuousarithmeticasianvecerengine.hpp>
#include <ql/experimental/forward/analytichestonforwardeuropeanengine.hpp>
#include <ql/experimental/variancegamma/analyticvariancegammaengine.hpp>
#include <ql/experimental/variancegamma/fftvanillaengine.hpp>
#include <ql/experimental/variancegamma/fftvariancegammaengine.hpp>
#include <ql/instruments/asianoption.hpp>
#include <ql/instruments/barrieroption.hpp>
#include <ql/instruments/basketoption.hpp>
#include <ql/instruments/cliquetoption.hpp>
#include <ql/instruments/compoundoption.hpp>
#include <ql/instruments/doublebarrieroption.hpp>
#include <ql/instruments/forwardvanillaoption.hpp>
#include <ql/instruments/holderextensibleoption.hpp>
#include <ql/instruments/lookbackoption.hpp>
#include <ql/instruments/margrabeoption.hpp>
#include <ql/instruments/partialtimebarrieroption.hpp>
#include <ql/instruments/quantovanillaoption.hpp>
#include <ql/instruments/softbarrieroption.hpp>
#include <ql/instruments/twoassetbarrieroption.hpp>
#include <ql/instruments/twoassetcorrelationoption.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/instruments/vanillaswingoption.hpp>
#include <ql/instruments/writerextensibleoption.hpp>
#include <ql/math/randomnumbers/rngtraits.hpp>
#include <ql/methods/lattices/binomialtree.hpp>
#include <ql/models/equity/batesmodel.hpp>
#include <ql/models/equity/gjrgarchmodel.hpp>
#include <ql/models/equity/piecewisetimedependenthestonmodel.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/models/shortrate/onefactormodels/vasicek.hpp>
#include <ql/pricingengines/asian/all.hpp>
#include <ql/pricingengines/barrier/all.hpp>
#include <ql/pricingengines/basket/all.hpp>
#include <ql/pricingengines/cliquet/all.hpp>
#include <ql/pricingengines/exotic/all.hpp>
#include <ql/pricingengines/forward/all.hpp>
#include <ql/pricingengines/lookback/all.hpp>
#include <ql/pricingengines/quanto/quantoengine.hpp>
#include <ql/pricingengines/vanilla/all.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/coxingersollrossprocess.hpp>
#include <ql/processes/gjrgarchprocess.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/processes/merton76process.hpp>
#include <ql/processes/stochasticprocessarray.hpp>
#include <ql/quotes/deltavolquote.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <set>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/bonds/zerocouponbond.hpp>
#include <ql/instruments/makecapfloor.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/varianceswap.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/pricingengines/capfloor/blackcapfloorengine.hpp>
#include <ql/pricingengines/forward/replicatingvarianceswapengine.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/pricingengines/swaption/blackswaptionengine.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015);
    const Date expiry = today + 365;
    using Engine = ext::shared_ptr<PricingEngine>;
    using Options = std::vector<std::pair<std::string, std::function<ext::shared_ptr<Instrument>()>>>;

    std::string said(const std::function<ext::shared_ptr<Instrument>()>& option, const std::function<Engine()>& engine,
                     Real* price = nullptr) {
        try {
            const auto instrument = option();
            instrument->setPricingEngine(engine());
            const Real npv = instrument->NPV();
            if (price != nullptr)
                *price = npv;
            return "priced";
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    class Family {
      public:
        Family(ReferenceWriter& out, std::string name, Options options) : out_(out), name_(std::move(name)), options_(std::move(options)) {}
        void add(const std::string& engine, const std::function<Engine()>& make) const {
            json r = json::object(), priced = json::object();
            for (const auto& [name, option] : options_) {
                Real price;
                r[name] = said(option, make, &price);
                if (r[name] == "priced" && (price == 0.0 || !(std::fabs(price) < QL_MIN_POSITIVE_REAL)))
                    priced[name] = price;
            }
            out_.addCase(name_ + "/" + engine, json::object(), r);
            if (!priced.empty())
                prices().emplace_back(name_ + "/" + engine, priced);
            if (pairs().empty() || pairs().back().family != name_)
                pairs().push_back({name_, engine, options_.front().first, options_.front().second, make});
        }

        // for each family its first engine and its first option
        struct Pair {
            std::string family, engine, option;
            std::function<ext::shared_ptr<Instrument>()> instrument;
            std::function<Engine()> make;
        };
        static std::vector<Pair>& pairs() {
            static std::vector<Pair> all;
            return all;
        }

        // of the options that an engine does not refuse
        static std::vector<std::pair<std::string, json>>& prices() {
            static std::vector<std::pair<std::string, json>> all;
            return all;
        }

      private:
        ReferenceWriter& out_;
        std::string name_;
        Options options_;
    };

    template <class T, class... Args>
    std::function<ext::shared_ptr<Instrument>()> option(Args... args) {
        return [=]() -> ext::shared_ptr<Instrument> { return ext::make_shared<T>(args...); };
    }

    template <class T, class... Args>
    std::function<Engine()> engine(Args... args) {
        return [=]() -> Engine { return ext::make_shared<T>(args...); };
    }

}

int main() {
    ReferenceWriter out("java/pricingengines/refused/options", QL_VERSION, "refused_options_probe");
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Handle<Quote> spot(ext::make_shared<SimpleQuote>(100.0)), half(ext::make_shared<SimpleQuote>(0.5));
    const Handle<YieldTermStructure> rate(ext::make_shared<FlatForward>(today, 0.03, dc));
    const Handle<YieldTermStructure> dividend(ext::make_shared<FlatForward>(today, 0.01, dc));
    const Handle<BlackVolTermStructure> vol(ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.2, dc));
    const ext::shared_ptr<GeneralizedBlackScholesProcess> process =
        ext::make_shared<BlackScholesMertonProcess>(spot, dividend, rate, vol);
    const auto hestonProcess = ext::make_shared<HestonProcess>(rate, dividend, spot, 0.04, 1.0, 0.04, 0.3, -0.5);
    const auto heston = ext::make_shared<HestonModel>(hestonProcess);

    typedef ext::shared_ptr<StrikedTypePayoff> Striked;
    const Striked plain = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
    const Striked cash = ext::make_shared<CashOrNothingPayoff>(Option::Call, 100.0, 10.0);
    const Striked asset = ext::make_shared<AssetOrNothingPayoff>(Option::Call, 100.0);
    const Striked percentage = ext::make_shared<PercentageStrikePayoff>(Option::Call, 1.1);
    const Striked noType = ext::make_shared<PlainVanillaPayoff>(Option::Type(0), 100.0);
    const Striked cashOfNoType = ext::make_shared<CashOrNothingPayoff>(Option::Type(0), 100.0, 10.0);
    const ext::shared_ptr<Exercise> european = ext::make_shared<EuropeanExercise>(expiry);
    const ext::shared_ptr<Exercise> american = ext::make_shared<AmericanExercise>(today, expiry);
    const ext::shared_ptr<Exercise> atExpiry = ext::make_shared<AmericanExercise>(today, expiry, true);
    const ext::shared_ptr<Exercise> bermudan =
        ext::make_shared<BermudanExercise>(std::vector<Date>{today + 180, expiry});
    const auto swing = ext::make_shared<SwingExercise>(std::vector<Date>{today + 180, expiry});

    // options on one asset
    const auto terms = [&](const auto& make) -> Options {
        return {{"plain, european", make(plain, european)}, {"plain, american", make(plain, american)},
                {"plain, bermudan", make(plain, bermudan)}, {"cash, european", make(cash, european)},
                {"cash, american", make(cash, american)},   {"cash, at expiry", make(cash, atExpiry)},
                {"asset, european", make(asset, european)}, {"asset, american", make(asset, american)},
                {"percentage, european", make(percentage, european)}, {"percentage, american", make(percentage, american)},
                {"no type, european", make(noType, european)}, {"no type, american", make(noType, american)},
                {"cash of no type, european", make(cashOfNoType, european)}, {"cash of no type, american", make(cashOfNoType, american)}};
    };
    const Family vanilla(out, "vanilla", terms([](const Striked& p, const ext::shared_ptr<Exercise>& e) {
                             return option<VanillaOption>(p, e);
                         }));
    vanilla.add("analytic european", engine<AnalyticEuropeanEngine>(process));
    vanilla.add("integral", engine<IntegralEngine>(process));
    vanilla.add("barone-adesi whaley", engine<BaroneAdesiWhaleyApproximationEngine>(process));
    vanilla.add("bjerksund stensland", engine<BjerksundStenslandApproximationEngine>(process));
    vanilla.add("ju", engine<JuQuadraticApproximationEngine>(process));
    vanilla.add("digital american", engine<AnalyticDigitalAmericanEngine>(process));
    vanilla.add("digital american ko", engine<AnalyticDigitalAmericanKOEngine>(process));
    vanilla.add("qd plus", engine<QdPlusAmericanEngine>(process));
    vanilla.add("qd fp", engine<QdFpAmericanEngine>(process));
    vanilla.add("finite differences", engine<FdBlackScholesVanillaEngine>(process, 5, 10));
    vanilla.add("shout", engine<FdBlackScholesShoutEngine>(process, 5, 10));
    vanilla.add("binomial", engine<BinomialVanillaEngine<CoxRossRubinstein>>(process, 5));
    vanilla.add("cash dividend", engine<CashDividendEuropeanEngine>(process, DividendSchedule()));
    vanilla.add("analytic dividend", engine<AnalyticDividendEuropeanEngine>(process, DividendSchedule()));
    vanilla.add("fft", engine<FFTVanillaEngine>(process));
    vanilla.add("jump diffusion", [&]() -> Engine {
        return ext::make_shared<JumpDiffusionEngine>(ext::make_shared<Merton76Process>(
            spot, dividend, rate, vol, half, Handle<Quote>(ext::make_shared<SimpleQuote>(-0.05)),
            Handle<Quote>(ext::make_shared<SimpleQuote>(0.1))));
    });
    vanilla.add("mc european", [&]() -> Engine {
        return MakeMCEuropeanEngine<PseudoRandom>(process).withSteps(2).withSamples(10).withSeed(42);
    });
    vanilla.add("mc american", [&]() -> Engine {
        return MakeMCAmericanEngine<PseudoRandom>(process).withSteps(4).withSamples(50).withCalibrationSamples(64).withSeed(42);
    });
    vanilla.add("mc american, control variate", [&]() -> Engine {
        return MakeMCAmericanEngine<PseudoRandom>(process).withSteps(4).withSamples(50).withCalibrationSamples(64).withControlVariate().withSeed(42);
    });
    vanilla.add("mc digital", [&]() -> Engine {
        return MakeMCDigitalEngine<PseudoRandom>(process).withSteps(2).withSamples(10).withSeed(42);
    });
    vanilla.add("heston", engine<AnalyticHestonEngine>(heston));
    vanilla.add("heston without a formula",
                engine<AnalyticHestonEngine>(heston, AnalyticHestonEngine::ComplexLogFormula(-1),
                                             AnalyticHestonEngine::Integration::gaussLaguerre(), 1e-25, -0.5));
    vanilla.add("cos heston", engine<COSHestonEngine>(heston));
    vanilla.add("exponential fitting heston", engine<ExponentialFittingHestonEngine>(heston));
    vanilla.add("heston expansion", engine<HestonExpansionEngine>(heston, HestonExpansionEngine::LPP2));
    vanilla.add("heston density", engine<AnalyticPDFHestonEngine>(heston, 1e-2, 1000));
    vanilla.add("fd heston", engine<FdHestonVanillaEngine>(heston, 3, 10, 5));
    vanilla.add("mc heston", [&]() -> Engine {
        return MakeMCEuropeanHestonEngine<PseudoRandom>(hestonProcess).withSteps(2).withSamples(10).withSeed(42);
    });
    vanilla.add("bates", engine<BatesEngine>(ext::make_shared<BatesModel>(ext::make_shared<BatesProcess>(
                             rate, dividend, spot, 0.04, 1.0, 0.04, 0.3, -0.5, 0.1, 0.0, 0.1))));
    vanilla.add("time-dependent heston",
                engine<AnalyticPTDHestonEngine>(ext::make_shared<PiecewiseTimeDependentHestonModel>(
                    rate, dividend, spot, 0.04, ConstantParameter(0.04, PositiveConstraint()),
                    ConstantParameter(1.0, PositiveConstraint()), ConstantParameter(0.3, PositiveConstraint()),
                    ConstantParameter(-0.5, BoundaryConstraint(-1.0, 1.0)), TimeGrid(1.0, 2))));
    const auto hullWhite = ext::make_shared<HullWhite>(rate, 0.1, 0.01);
    vanilla.add("heston hull-white", engine<AnalyticHestonHullWhiteEngine>(heston, hullWhite));
    vanilla.add("black-scholes hull-white", engine<AnalyticBSMHullWhiteEngine>(0.2, process, hullWhite));
    vanilla.add("fd heston hull-white",
                engine<FdHestonHullWhiteVanillaEngine>(heston, ext::make_shared<HullWhiteProcess>(rate, 0.1, 0.01), 0.2, 3, 10, 5, 5));
    vanilla.add("black vasicek", engine<AnalyticBlackVasicekEngine>(process, ext::make_shared<Vasicek>(0.03, 0.1, 0.05, 0.01), 0.2));
    vanilla.add("cev", engine<AnalyticCEVEngine>(100.0, 0.2, 0.9, rate));
    vanilla.add("fd cev", engine<FdCEVVanillaEngine>(100.0, 0.2, 0.9, rate, 3, 20));
    vanilla.add("fd sabr", engine<FdSabrVanillaEngine>(100.0, 0.2, 0.9, 0.3, -0.4, rate, 3, 20, 5));
    vanilla.add("fd cir", engine<FdCIRVanillaEngine>(ext::make_shared<CoxIngersollRossProcess>(0.2, 0.05, 0.03, 0.03), process, 3, 10, 5, 0, 0.1));
    const auto gammaProcess = ext::make_shared<VarianceGammaProcess>(spot, dividend, rate, 0.2, 0.05, -0.5);
    vanilla.add("variance gamma", engine<VarianceGammaEngine>(gammaProcess));
    vanilla.add("fft variance gamma", engine<FFTVarianceGammaEngine>(gammaProcess));
    const auto garch = ext::make_shared<GJRGARCHProcess>(rate, dividend, spot, 0.0001, 1e-6, 0.9, 0.05, 0.05, 0.0, 252.0);
    vanilla.add("garch", engine<AnalyticGJRGARCHEngine>(ext::make_shared<GJRGARCHModel>(garch)));
    vanilla.add("mc garch", [&]() -> Engine {
        return MakeMCEuropeanGJRGARCHEngine<PseudoRandom>(garch).withSteps(2).withSamples(10).withSeed(42);
    });

    // quanto and forward options
    const Handle<YieldTermStructure> foreign(ext::make_shared<FlatForward>(today, 0.02, dc));
    const Family quanto(out, "quanto", terms([](const Striked& p, const ext::shared_ptr<Exercise>& e) {
                            return option<QuantoVanillaOption>(p, e);
                        }));
    quanto.add("analytic european", engine<QuantoEngine<VanillaOption, AnalyticEuropeanEngine>>(process, foreign, vol, half));
    const Family forward(out, "forward", terms([](const Striked& p, const ext::shared_ptr<Exercise>& e) {
                             return option<ForwardVanillaOption>(1.1, today + 90, p, e);
                         }));
    forward.add("analytic european", engine<ForwardVanillaEngine<AnalyticEuropeanEngine>>(process));
    forward.add("performance", engine<ForwardPerformanceVanillaEngine<AnalyticEuropeanEngine>>(process));
    forward.add("heston", engine<AnalyticHestonForwardEuropeanEngine>(hestonProcess));
    forward.add("mc", [&]() -> Engine {
        return MakeMCForwardEuropeanBSEngine<PseudoRandom>(process).withSteps(4).withSamples(10).withSeed(42);
    });
    forward.add("mc heston", [&]() -> Engine {
        return MakeMCForwardEuropeanHestonEngine<PseudoRandom>(hestonProcess).withSteps(4).withSamples(10).withSeed(42);
    });

    // barriers
    const auto barrierOption = [](Real level) {
        return [level](const Striked& p, const ext::shared_ptr<Exercise>& e) {
            return option<BarrierOption>(level < 100.0 ? Barrier::DownOut : Barrier::UpIn, level, 0.0, p, e);
        };
    };
    Options barriers = terms(barrierOption(80.0));
    barriers.emplace_back("knocked in", barrierOption(120.0)(plain, european));
    barriers.emplace_back("knocked in, cash", barrierOption(120.0)(cash, american));
    barriers.emplace_back("no barrier type", option<BarrierOption>(Barrier::Type(-1), 80.0, 0.0, plain, european));
    barriers.emplace_back("touched", option<BarrierOption>(Barrier::DownOut, 105.0, 0.0, plain, european));
    const Family barrier(out, "barrier", barriers);
    barrier.add("analytic", engine<AnalyticBarrierEngine>(process));
    barrier.add("binary", engine<AnalyticBinaryBarrierEngine>(process));
    barrier.add("binomial", engine<BinomialBarrierEngine<CoxRossRubinstein, DiscretizedBarrierOption>>(process, 5));
    barrier.add("finite differences", engine<FdBlackScholesBarrierEngine>(process, 5, 10));
    barrier.add("rebate", engine<FdBlackScholesRebateEngine>(process, 5, 10));
    barrier.add("fd heston", engine<FdHestonBarrierEngine>(heston, 3, 10, 5));
    barrier.add("fd heston rebate", engine<FdHestonRebateEngine>(heston, 3, 10, 5));
    barrier.add("perturbative", engine<PerturbativeBarrierOptionEngine>(process, 0, false, 10, 10));
    barrier.add("mc", [&]() -> Engine {
        return MakeMCBarrierEngine<PseudoRandom>(process).withSteps(4).withSamples(10).withSeed(42);
    });
    const auto deltaVol = [&](Real delta, Real v, DeltaVolQuote::DeltaType type) {
        return Handle<DeltaVolQuote>(ext::make_shared<DeltaVolQuote>(delta, Handle<Quote>(ext::make_shared<SimpleQuote>(v)), 1.0, type));
    };
    const auto atm = Handle<DeltaVolQuote>(ext::make_shared<DeltaVolQuote>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(0.2)), DeltaVolQuote::Fwd, 1.0, DeltaVolQuote::AtmDeltaNeutral));
    const auto put25 = deltaVol(-0.25, 0.22, DeltaVolQuote::Fwd), call25 = deltaVol(0.25, 0.21, DeltaVolQuote::Fwd);
    barrier.add("vanna volga", engine<VannaVolgaBarrierEngine>(atm, put25, call25, spot, rate, dividend));

    const auto doubleBarrier = [](DoubleBarrier::Type type, Real low, Real high) {
        return [=](const Striked& p, const ext::shared_ptr<Exercise>& e) {
            return option<DoubleBarrierOption>(type, low, high, 0.0, p, e);
        };
    };
    Options doubles = terms(doubleBarrier(DoubleBarrier::KnockOut, 80.0, 120.0));
    doubles.emplace_back("KIKO", doubleBarrier(DoubleBarrier::KIKO, 80.0, 120.0)(plain, european));
    doubles.emplace_back("KIKO, cash", doubleBarrier(DoubleBarrier::KIKO, 80.0, 120.0)(cash, american));
    doubles.emplace_back("KIKO, cash at expiry", doubleBarrier(DoubleBarrier::KIKO, 80.0, 120.0)(cash, european));
    doubles.emplace_back("KOKI", doubleBarrier(DoubleBarrier::KOKI, 80.0, 120.0)(plain, european));
    doubles.emplace_back("touched", doubleBarrier(DoubleBarrier::KnockOut, 101.0, 120.0)(plain, european));
    doubles.emplace_back("touched, cash", doubleBarrier(DoubleBarrier::KnockOut, 101.0, 120.0)(cash, european));
    doubles.emplace_back("crossed", doubleBarrier(DoubleBarrier::KnockOut, 120.0, 80.0)(plain, european));
    doubles.emplace_back("crossed, cash", doubleBarrier(DoubleBarrier::KnockOut, 120.0, 80.0)(cash, european));
    doubles.emplace_back("no barrier type", doubleBarrier(DoubleBarrier::Type(-1), 80.0, 120.0)(plain, european));
    const Family twoBarriers(out, "double barrier", doubles);
    twoBarriers.add("analytic", engine<AnalyticDoubleBarrierEngine>(process));
    twoBarriers.add("binary", engine<AnalyticDoubleBarrierBinaryEngine>(process));
    twoBarriers.add("suo wang", engine<SuoWangDoubleBarrierEngine>(process));
    twoBarriers.add("binomial", engine<BinomialDoubleBarrierEngine<CoxRossRubinstein, DiscretizedDoubleBarrierOption>>(process, 5));
    twoBarriers.add("fd heston", engine<FdHestonDoubleBarrierEngine>(heston, 3, 10, 5));
    twoBarriers.add("mc", [&]() -> Engine {
        return MakeMCDoubleBarrierEngine<PseudoRandom>(process).withSteps(4).withSamples(10).withSeed(42);
    });
    twoBarriers.add("vanna volga", engine<VannaVolgaDoubleBarrierEngine<AnalyticDoubleBarrierEngine>>(atm, put25, call25, spot, rate, dividend));

    const Family soft(out, "soft barrier", terms([](const Striked& p, const ext::shared_ptr<Exercise>& e) {
                          return option<SoftBarrierOption>(Barrier::DownOut, 70.0, 80.0, p, e);
                      }));
    soft.add("analytic", engine<AnalyticSoftBarrierEngine>(process));
    Options partials = terms([](const Striked& p, const ext::shared_ptr<Exercise>& e) {
        return option<PartialTimeBarrierOption>(Barrier::DownOut, PartialBarrier::Start, 80.0, 0.0, today + 90, p, e);
    });
    const std::pair<std::string, Barrier::Type> barrierTypes[] = {
        {"down-in", Barrier::DownIn}, {"up-in", Barrier::UpIn}, {"down-out", Barrier::DownOut}, {"up-out", Barrier::UpOut}};
    for (const auto& [name, type] : barrierTypes)
        partials.emplace_back(name + ", no range",
                              option<PartialTimeBarrierOption>(type, PartialBarrier::Range(-1), 80.0, 0.0, today + 90, plain, european));
    partials.emplace_back("no barrier type",
                          option<PartialTimeBarrierOption>(Barrier::Type(-1), PartialBarrier::Start, 80.0, 0.0, today + 90, plain, european));
    const Family partial(out, "partial-time barrier", partials);
    partial.add("analytic", engine<AnalyticPartialTimeBarrierOptionEngine>(process));
    const Family twoAssetBarrier(out, "two-asset barrier", terms([](const Striked& p, const ext::shared_ptr<Exercise>& e) {
                                     return option<TwoAssetBarrierOption>(Barrier::DownOut, 80.0, p, e);
                                 }));
    twoAssetBarrier.add("analytic", engine<AnalyticTwoAssetBarrierEngine>(process, process, half));

    // Asian options
    const auto discrete = [](Average::Type type) {
        return [type](const Striked& p, const ext::shared_ptr<Exercise>& e) {
            return option<DiscreteAveragingAsianOption>(type, type == Average::Geometric ? 1.0 : 0.0, Size(0), std::vector<Date>{today + 180, expiry}, p, e);
        };
    };
    for (const auto& [name, type] : {std::pair<std::string, Average::Type>("geometric", Average::Geometric), {"arithmetic", Average::Arithmetic}}) {
        const Family asian(out, name + " asian", terms(discrete(type)));
        asian.add("geometric price", engine<AnalyticDiscreteGeometricAveragePriceAsianEngine>(process));
        asian.add("geometric strike", engine<AnalyticDiscreteGeometricAverageStrikeAsianEngine>(process));
        asian.add("geometric price, heston", engine<AnalyticDiscreteGeometricAveragePriceAsianHestonEngine>(hestonProcess));
        asian.add("turnbull wakeman", engine<TurnbullWakemanAsianEngine>(process));
        asian.add("choi", engine<ChoiAsianEngine>(process));
        asian.add("finite differences", engine<FdBlackScholesAsianEngine>(process, 5, 10, 5));
        asian.add("mc arithmetic price", [&]() -> Engine {
            return MakeMCDiscreteArithmeticAPEngine<PseudoRandom>(process).withSamples(10).withSeed(42);
        });
        asian.add("mc arithmetic price, control variate", [&]() -> Engine {
            return MakeMCDiscreteArithmeticAPEngine<PseudoRandom>(process).withSamples(10).withControlVariate().withSeed(42);
        });
        asian.add("mc arithmetic strike", [&]() -> Engine {
            return MakeMCDiscreteArithmeticASEngine<PseudoRandom>(process).withSamples(10).withSeed(42);
        });
        asian.add("mc geometric price", [&]() -> Engine {
            return MakeMCDiscreteGeometricAPEngine<PseudoRandom>(process).withSamples(10).withSeed(42);
        });
        asian.add("mc arithmetic price, heston", [&]() -> Engine {
            return MakeMCDiscreteArithmeticAPHestonEngine<PseudoRandom>(hestonProcess).withSamples(10).withSeed(42);
        });
        asian.add("mc geometric price, heston", [&]() -> Engine {
            return MakeMCDiscreteGeometricAPHestonEngine<PseudoRandom>(hestonProcess).withSamples(10).withSeed(42);
        });
        const Family continuous(out, name + " continuous asian", terms([type = type](const Striked& p, const ext::shared_ptr<Exercise>& e) {
                                    return option<ContinuousAveragingAsianOption>(type, p, e);
                                }));
        continuous.add("geometric price", engine<AnalyticContinuousGeometricAveragePriceAsianEngine>(process));
        continuous.add("geometric price, heston", engine<AnalyticContinuousGeometricAveragePriceAsianHestonEngine>(hestonProcess));
        continuous.add("levy", engine<ContinuousArithmeticAsianLevyEngine>(process, spot, today));
        continuous.add("vecer", engine<ContinuousArithmeticAsianVecerEngine>(process, spot, today, 5, 10));
    }

    // lookback options
    const ext::shared_ptr<TypePayoff> floatingPayoff = ext::make_shared<FloatingTypePayoff>(Option::Call);
    const auto lookbackMc = [&](auto* tag) {
        typedef std::remove_pointer_t<decltype(tag)> I;
        return [&]() -> Engine {
            return MakeMCLookbackEngine<I, PseudoRandom>(process).withSteps(4).withSamples(10).withSeed(42);
        };
    };
    const ext::shared_ptr<TypePayoff> floatingOfNoType = ext::make_shared<FloatingTypePayoff>(Option::Type(0));
    const auto floatingTerms = [&](const auto& make) -> Options {
        return {{"floating, european", make(floatingPayoff, european)}, {"floating, american", make(floatingPayoff, american)},
                {"plain, european", make(plain, european)}, {"cash, european", make(cash, european)},
                {"no type, european", make(floatingOfNoType, european)}};
    };
    const Family floating(out, "floating lookback", floatingTerms([](const ext::shared_ptr<TypePayoff>& p, const ext::shared_ptr<Exercise>& e) {
                              return option<ContinuousFloatingLookbackOption>(95.0, p, e);
                          }));
    floating.add("analytic", engine<AnalyticContinuousFloatingLookbackEngine>(process));
    floating.add("mc", lookbackMc(static_cast<ContinuousFloatingLookbackOption*>(nullptr)));
    const Family fixed(out, "fixed lookback", terms([](const Striked& p, const ext::shared_ptr<Exercise>& e) {
                           return option<ContinuousFixedLookbackOption>(105.0, p, e);
                       }));
    fixed.add("analytic", engine<AnalyticContinuousFixedLookbackEngine>(process));
    fixed.add("mc", lookbackMc(static_cast<ContinuousFixedLookbackOption*>(nullptr)));
    const Family partialFloating(out, "partial floating lookback", floatingTerms([](const ext::shared_ptr<TypePayoff>& p, const ext::shared_ptr<Exercise>& e) {
                                     return option<ContinuousPartialFloatingLookbackOption>(95.0, 1.0, today + 90, p, e);
                                 }));
    partialFloating.add("analytic", engine<AnalyticContinuousPartialFloatingLookbackEngine>(process));
    partialFloating.add("mc", lookbackMc(static_cast<ContinuousPartialFloatingLookbackOption*>(nullptr)));
    const Family partialFixed(out, "partial fixed lookback", terms([](const Striked& p, const ext::shared_ptr<Exercise>& e) {
                                  return option<ContinuousPartialFixedLookbackOption>(today + 90, p, e);
                              }));
    partialFixed.add("analytic", engine<AnalyticContinuousPartialFixedLookbackEngine>(process));
    partialFixed.add("mc", lookbackMc(static_cast<ContinuousPartialFixedLookbackOption*>(nullptr)));

    // baskets
    const auto basket = [](const ext::shared_ptr<BasketPayoff>& p, const ext::shared_ptr<Exercise>& e) {
        return option<BasketOption>(p, e);
    };
    Options basketOptions;
    const std::pair<std::string, Striked> basePayoffs[] = {{"plain", plain}, {"cash", cash}};
    for (const auto& [name, p] : basePayoffs) {
        basketOptions.emplace_back("spread of " + name, basket(ext::make_shared<SpreadBasketPayoff>(p), european));
        basketOptions.emplace_back("minimum of " + name, basket(ext::make_shared<MinBasketPayoff>(p), european));
        basketOptions.emplace_back("average of " + name, basket(ext::make_shared<AverageBasketPayoff>(p, 2), european));
    }
    basketOptions.emplace_back("spread of no type", basket(ext::make_shared<SpreadBasketPayoff>(noType), european));
    basketOptions.emplace_back("minimum of no type", basket(ext::make_shared<MinBasketPayoff>(noType), european));
    basketOptions.emplace_back("maximum of no type", basket(ext::make_shared<MaxBasketPayoff>(noType), european));
    basketOptions.emplace_back("average of no type", basket(ext::make_shared<AverageBasketPayoff>(noType, 2), european));
    basketOptions.emplace_back("spread, american", basket(ext::make_shared<SpreadBasketPayoff>(plain), american));
    basketOptions.emplace_back("minimum, american", basket(ext::make_shared<MinBasketPayoff>(plain), american));
    basketOptions.emplace_back("average, american", basket(ext::make_shared<AverageBasketPayoff>(plain, 2), american));
    basketOptions.emplace_back("average, bermudan", basket(ext::make_shared<AverageBasketPayoff>(plain, 2), bermudan));
    const Family baskets(out, "basket", basketOptions);
    const std::vector<ext::shared_ptr<GeneralizedBlackScholesProcess>> two(2, process);
    const Matrix rho{{1.0, 0.5}, {0.5, 1.0}};
    const auto processes = ext::make_shared<StochasticProcessArray>(std::vector<ext::shared_ptr<StochasticProcess1D>>(2, process), rho);
    baskets.add("stulz", engine<StulzEngine>(process, process, 0.5));
    baskets.add("kirk", engine<KirkEngine>(process, process, 0.5));
    baskets.add("bjerksund stensland", engine<BjerksundStenslandSpreadEngine>(process, process, 0.5));
    baskets.add("operator splitting", engine<OperatorSplittingSpreadEngine>(process, process, 0.5));
    baskets.add("gaussian copula", engine<GaussianCopulaSpreadEngine>(process, process, 0.5));
    baskets.add("pearson", engine<PearsonSpreadEngine>(process, process, 0.5));
    baskets.add("deng li zhou", engine<DengLiZhouBasketEngine>(two, rho));
    baskets.add("choi", engine<ChoiBasketEngine>(two, rho));
    baskets.add("single factor", engine<SingleFactorBsmBasketEngine>(two));
    baskets.add("fd 2d", engine<Fd2dBlackScholesVanillaEngine>(process, process, 0.5, 5, 5, 3));
    baskets.add("fd n-dim", engine<FdndimBlackScholesVanillaEngine>(two, rho, 5, 3));
    baskets.add("mc european", [&]() -> Engine {
        return MakeMCEuropeanBasketEngine<PseudoRandom>(processes).withSteps(2).withSamples(10).withSeed(42);
    });
    baskets.add("mc american", [&]() -> Engine {
        return MakeMCAmericanBasketEngine<PseudoRandom>(processes).withSteps(4).withSamples(50).withCalibrationSamples(64).withSeed(42);
    });

    // cliquets
    const auto cliquet = [&](const ext::shared_ptr<EuropeanExercise>& e, Real localCap, Real accrued) {
        return [=]() -> ext::shared_ptr<Instrument> {
            struct Capped : CliquetOption {
                Capped(const ext::shared_ptr<PercentageStrikePayoff>& p, const ext::shared_ptr<EuropeanExercise>& e, Real cap, Real accrued)
                : CliquetOption(p, e, {today + 180}), cap(cap), accrued(accrued) {}
                void setupArguments(PricingEngine::arguments* args) const override {
                    CliquetOption::setupArguments(args);
                    auto* a = dynamic_cast<CliquetOption::arguments*>(args);
                    a->localCap = cap;
                    a->accruedCoupon = accrued;
                }
                Real cap, accrued;
            };
            return ext::make_shared<Capped>(ext::make_shared<PercentageStrikePayoff>(Option::Call, 1.1), e, localCap, accrued);
        };
    };
    const auto europeanOnly = ext::make_shared<EuropeanExercise>(expiry);
    const Family cliquets(out, "cliquet", {{"plain", cliquet(europeanOnly, Null<Real>(), Null<Real>())},
                                          {"capped", cliquet(europeanOnly, 0.1, Null<Real>())},
                                          {"started", cliquet(europeanOnly, Null<Real>(), 0.1)}});
    cliquets.add("analytic", engine<AnalyticCliquetEngine>(process));
    cliquets.add("performance", engine<AnalyticPerformanceEngine>(process));
    cliquets.add("mc performance", [&]() -> Engine {
        return MakeMCPerformanceEngine<PseudoRandom>(process).withSamples(10).withSeed(42);
    });

    // options on two assets, and on options
    const Family correlation(out, "two-asset correlation", {{"european", option<TwoAssetCorrelationOption>(Option::Call, 100.0, 90.0, european)},
                                                            {"american", option<TwoAssetCorrelationOption>(Option::Call, 100.0, 90.0, american)},
                                                            {"no type", option<TwoAssetCorrelationOption>(Option::Type(0), 100.0, 90.0, european)}});
    correlation.add("analytic", engine<AnalyticTwoAssetCorrelationEngine>(process, process, half));
    const Family margrabe(out, "margrabe", {{"european", option<MargrabeOption>(1, 1, european)}, {"american", option<MargrabeOption>(1, 1, american)}});
    margrabe.add("european", engine<AnalyticEuropeanMargrabeEngine>(process, process, 0.5));
    margrabe.add("american", engine<AnalyticAmericanMargrabeEngine>(process, process, 0.5));
    const ext::shared_ptr<Exercise> soon = ext::make_shared<EuropeanExercise>(today + 90);
    const auto small = ext::make_shared<PlainVanillaPayoff>(Option::Call, 5.0);
    const ext::shared_ptr<Exercise> soonAmerican = ext::make_shared<AmericanExercise>(today, today + 90);
    const Family compound(out, "compound", {{"plain", option<CompoundOption>(small, soon, plain, european)},
                                            {"american", option<CompoundOption>(small, soonAmerican, plain, european)},
                                            {"on american", option<CompoundOption>(small, soon, plain, american)},
                                            {"cash", option<CompoundOption>(cash, soon, plain, european)},
                                            {"on cash", option<CompoundOption>(small, soon, cash, european)},
                                            {"no type", option<CompoundOption>(noType, soon, plain, european)},
                                            {"on no type", option<CompoundOption>(small, soon, noType, european)}});
    compound.add("analytic", engine<AnalyticCompoundOptionEngine>(process));
    const Family holder(out, "holder extensible", {{"plain", option<HolderExtensibleOption>(Option::Call, 1.0, expiry, 105.0, plain, soon)},
                                                   {"cash", option<HolderExtensibleOption>(Option::Call, 1.0, expiry, 105.0, cash, soon)},
                                                   {"american", option<HolderExtensibleOption>(Option::Call, 1.0, expiry, 105.0, plain, soonAmerican)},
                                                   {"no type", option<HolderExtensibleOption>(Option::Type(0), 1.0, expiry, 105.0, noType, soon)}});
    holder.add("analytic", engine<AnalyticHolderExtensibleOptionEngine>(process));
    const auto plainOnly = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
    const Family writer(out, "writer extensible", {{"plain", option<WriterExtensibleOption>(plainOnly, soon, plainOnly, european)},
                                                   {"american", option<WriterExtensibleOption>(plainOnly, soonAmerican, plainOnly, european)},
                                                   {"american later", option<WriterExtensibleOption>(plainOnly, soon, plainOnly, american)}});
    writer.add("analytic", engine<AnalyticWriterExtensibleOptionEngine>(process));

    // swing options
    const auto swings = [&](const Striked& p, Size minimum, Size maximum) {
        return option<VanillaSwingOption>(p, swing, minimum, maximum);
    };
    const Family swingOptions(out, "swing", {{"plain", swings(plain, 0, 1)}, {"cash", swings(cash, 0, 1)}, {"at least one", swings(plain, 1, 2)}});
    swingOptions.add("finite differences", engine<FdSimpleBSSwingEngine>(process, 5, 10));

    // other instruments
    const auto euribor = ext::make_shared<Euribor6M>(rate);
    const auto swap = ext::shared_ptr<VanillaSwap>(MakeVanillaSwap(5 * Years, euribor, 0.03).withEffectiveDate(expiry + 2));
    const Family swaps(out, "swap", {{"plain", [&] { return swap; }}});
    swaps.add("discounting", engine<DiscountingSwapEngine>(rate));
    const Family swaptions(out, "swaption", {{"plain", option<Swaption>(swap, european)}, {"bermudan", option<Swaption>(swap, bermudan)}});
    swaptions.add("black", engine<BlackSwaptionEngine>(rate, 0.2));
    swaptions.add("bachelier", engine<BachelierSwaptionEngine>(rate, 0.01));
    const ext::shared_ptr<CapFloor> cap = MakeCapFloor(CapFloor::Cap, 3 * Years, euribor, 0.03);
    const Family caps(out, "cap", {{"plain", [&] { return cap; }}});
    caps.add("black", engine<BlackCapFloorEngine>(rate, 0.2));
    const Family bonds(out, "bond", {{"plain", option<ZeroCouponBond>(0, NullCalendar(), 100.0, expiry)}});
    bonds.add("discounting", engine<DiscountingBondEngine>(rate));
    const Family swapsOfVariance(out, "variance swap", {{"plain", option<VarianceSwap>(Position::Long, 0.04, 50000.0, today, expiry)}});
    swapsOfVariance.add("replicating", engine<ReplicatingVarianceSwapEngine>(process, 5.0, std::vector<Real>{100.0, 105.0, 110.0},
                                                                             std::vector<Real>{90.0, 95.0, 100.0}));

    // each engine with the instruments of the other families; what a lookback engine does without an extremum or a
    // factor is not defined, because its arguments do not initialize them (lookbackoption.hpp:141, 149 and 157)
    const std::set<std::string> withoutExtremum = {"vanilla", "quanto", "basket"};
    for (const auto& e : Family::pairs()) {
        json r = json::object(), options = json::object();
        for (const auto& i : Family::pairs()) {
            const bool undefined = e.family.find("lookback") != std::string::npos &&
                                   (withoutExtremum.count(i.family) > 0 ||
                                    (e.family == "partial floating lookback" && i.family == "floating lookback"));
            r[i.family] = undefined ? "undefined" : said(i.instrument, e.make);
            options[i.family] = i.option;
        }
        out.addCase("others/" + e.family, {{"engine", e.engine}, {"options", options}}, r);
    }

    for (const auto& [name, prices] : Family::prices())
        out.addCase("prices/" + name, json::object(), prices);
    out.write();
    return 0;
}
