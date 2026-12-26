// migration-harness/cpp/probes/java/errors/unknown_choices_probe.cpp
// What the library says when an enumeration has a value without a name, which is null in the port, and when a process is
// of the wrong class.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/asian/analytic_cont_geom_av_price_heston.hpp>
#include <ql/experimental/asian/analytic_discr_geom_av_price_heston.hpp>
#include <ql/experimental/credit/blackcdsoptionengine.hpp>
#include <ql/experimental/credit/cdsoption.hpp>
#include <ql/experimental/exoticoptions/everestoption.hpp>
#include <ql/experimental/exoticoptions/himalayaoption.hpp>
#include <ql/experimental/exoticoptions/mceverestengine.hpp>
#include <ql/experimental/exoticoptions/mchimalayaengine.hpp>
#include <ql/experimental/exoticoptions/mcpagodaengine.hpp>
#include <ql/experimental/exoticoptions/pagodaoption.hpp>
#include <ql/experimental/forward/analytichestonforwardeuropeanengine.hpp>
#include <ql/experimental/math/latentmodel.hpp>
#include <ql/experimental/math/gaussiancopulapolicy.hpp>
#include <ql/experimental/mcbasket/mcamericanpathengine.hpp>
#include <ql/experimental/mcbasket/mcpathbasketengine.hpp>
#include <ql/experimental/processes/extendedblackscholesprocess.hpp>
#include <ql/experimental/processes/extendedornsteinuhlenbeckprocess.hpp>
#include <ql/experimental/variancegamma/fftvariancegammaengine.hpp>
#include <ql/instruments/asianoption.hpp>
#include <ql/instruments/bonds/zerocouponbond.hpp>
#include <ql/instruments/forwardvanillaoption.hpp>
#include <ql/instruments/europeanoption.hpp>
#include <ql/math/matrix.hpp>
#include <ql/methods/montecarlo/lsmbasissystem.hpp>
#include <ql/pricingengines/forward/replicatingvarianceswapengine.hpp>
#include <ql/processes/merton76process.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/volatility/equityfx/andreasenhugevolatilityinterpl.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/bondhelpers.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    //! The integrations are protected.
    struct Integrations : public LatentModel<GaussianCopulaPolicy> {
        static void create(LatentModelIntegrationType::LatentModelIntegrationType type) {
            IntegrationFactory::createLMIntegration(1, type);
        }
    };

    class NoPayoff : public PathPayoff {
      public:
        std::string name() const override { return "none"; }
        std::string description() const override { return "none"; }
        void value(const Matrix&,
                   const std::vector<Handle<YieldTermStructure> >&,
                   Array&,
                   Array&,
                   std::vector<Array>&) const override {}
        Size basisSystemDimension() const override { return 1; }
    };

    class PathOption : public PathMultiAssetOption {
      public:
        explicit PathOption(const Date& d) : date_(d) {}
        ext::shared_ptr<PathPayoff> pathPayoff() const override { return ext::make_shared<NoPayoff>(); }
        std::vector<Date> fixingDates() const override { return {date_}; }

      private:
        Date date_;
    };
}

int main() {
    ReferenceWriter out("java/errors/unknown/choices", QL_VERSION, "unknown_choices_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Date nextYear = today + 365;
    const auto add = [&](const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase(name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    const auto quote = [](Real x) { return Handle<Quote>(ext::make_shared<SimpleQuote>(x)); };
    const Handle<Quote> spot = quote(100.0);
    const Handle<YieldTermStructure> rate(ext::make_shared<FlatForward>(today, 0.03, dc));
    const Handle<YieldTermStructure> dividend(ext::make_shared<FlatForward>(today, 0.01, dc));
    const Handle<BlackVolTermStructure> vol(ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.2, dc));
    const auto exercise = ext::make_shared<EuropeanExercise>(nextYear);

    add("process/extended Black-Scholes", [&] {
        ExtendedBlackScholesMertonProcess(spot, dividend, rate, vol, ext::make_shared<EulerDiscretization>(),
                                          ExtendedBlackScholesMertonProcess::Discretization(-1))
            .evolve(0.0, 100.0, 0.1, 0.5);
    });
    add("process/extended Ornstein-Uhlenbeck", [&] {
        ExtendedOrnsteinUhlenbeckProcess(1.0, 0.2, 3.0, [](Real) { return 3.0; },
                                         ExtendedOrnsteinUhlenbeckProcess::Discretization(-1))
            .expectation(0.0, 3.0, 0.1);
    });

    const auto replicating = [&](const ext::shared_ptr<GeneralizedBlackScholesProcess>& process,
                                 const std::vector<Real>& calls, const std::vector<Real>& puts) {
        ReplicatingVarianceSwapEngine(process, 5.0, calls, puts);
    };
    const auto blackScholes = ext::make_shared<GeneralizedBlackScholesProcess>(spot, dividend, rate, vol);
    add("variance swap/no process", [&] { replicating(nullptr, {}, {}); });
    add("variance swap/no strikes", [&] { replicating(blackScholes, {100.0}, {}); });
    add("variance swap/put strike of zero", [&] { replicating(blackScholes, {100.0}, {100.0, 0.0}); });
    add("variance swap/a gap between the strikes", [&] { replicating(blackScholes, {105.0, 110.0}, {95.0, 100.0}); });

    const auto heston = ext::make_shared<HestonProcess>(rate, dividend, spot, 0.04, 1.0, 0.04, 0.3, -0.5);
    const auto noType = ext::make_shared<PlainVanillaPayoff>(Option::Type(0), 100.0);
    add("option type/continuous asian option", [&] {
        ContinuousAveragingAsianOption option(Average::Geometric, today, noType, exercise);
        option.setPricingEngine(ext::make_shared<AnalyticContinuousGeometricAveragePriceAsianHestonEngine>(heston));
        option.NPV();
    });
    add("option type/discrete asian option", [&] {
        DiscreteAveragingAsianOption option(Average::Geometric, 1.0, 0, {today + 180, nextYear}, noType, exercise);
        option.setPricingEngine(ext::make_shared<AnalyticDiscreteGeometricAveragePriceAsianHestonEngine>(heston));
        option.NPV();
    });
    add("option type/forward option", [&] {
        ForwardVanillaOption option(1.0, today + 180, noType, exercise);
        option.setPricingEngine(ext::make_shared<AnalyticHestonForwardEuropeanEngine>(heston));
        option.NPV();
    });
    add("option type/variance gamma", [&] {
        EuropeanOption option(noType, exercise);
        option.setPricingEngine(ext::make_shared<FFTVarianceGammaEngine>(
            ext::make_shared<VarianceGammaProcess>(spot, dividend, rate, 0.2, 0.05, -0.1)));
        option.NPV();
    });

    const Option::Type unknown = Option::Type(0);
    add("payoff/plain vanilla", [&] { (*noType)(90.0); });
    add("payoff/floating", [&] { FloatingTypePayoff{unknown}(90.0, 100.0); });
    add("payoff/percentage strike", [&] { PercentageStrikePayoff(unknown, 1.1)(90.0); });
    add("payoff/cash or nothing", [&] { CashOrNothingPayoff(unknown, 100.0, 5.0)(90.0); });
    add("payoff/asset or nothing", [&] { AssetOrNothingPayoff(unknown, 100.0)(90.0); });
    add("payoff/gap", [&] { GapPayoff(unknown, 100.0, 95.0)(90.0); });
    add("payoff/description", [&] { noType->description(); });

    // a one-dimensional process with dates that is no Black-Scholes process
    const auto merton =
        ext::make_shared<Merton76Process>(spot, dividend, rate, vol, quote(1.0), quote(-0.05), quote(0.1));
    const auto processes = ext::make_shared<StochasticProcessArray>(
        std::vector<ext::shared_ptr<StochasticProcess1D> >(2, merton), Matrix{{1.0, 0.5}, {0.5, 1.0}});
    const Size none = Null<Size>();
    const Real noTolerance = Null<Real>();
    add("Black-Scholes process/everest", [&] {
        EverestOption option(100.0, 0.1, exercise);
        option.setPricingEngine(ext::make_shared<MCEverestEngine<PseudoRandom> >(processes, 2, none, false, false, 10,
                                                                                noTolerance, none, 42));
        option.NPV();
    });
    add("Black-Scholes process/himalaya", [&] {
        HimalayaOption option({today + 180, nextYear}, 100.0);
        option.setPricingEngine(ext::make_shared<MCHimalayaEngine<PseudoRandom> >(processes, false, false, 10,
                                                                                 noTolerance, none, 42));
        option.NPV();
    });
    add("Black-Scholes process/pagoda", [&] {
        PagodaOption option({today + 180, nextYear}, 0.2, 0.6);
        option.setPricingEngine(ext::make_shared<MCPagodaEngine<PseudoRandom> >(processes, false, false, 10,
                                                                               noTolerance, none, 42));
        option.NPV();
    });
    add("Black-Scholes process/path basket", [&] {
        PathOption option(nextYear);
        option.setPricingEngine(ext::make_shared<MCPathBasketEngine<PseudoRandom> >(
            processes, 2, none, false, false, false, 10, noTolerance, none, 42));
        option.NPV();
    });
    add("Black-Scholes process/american path", [&] {
        PathOption option(nextYear);
        option.setPricingEngine(ext::make_shared<MCAmericanPathEngine<PseudoRandom> >(
            processes, 2, none, false, false, false, 10, noTolerance, none, 42, 10));
        option.NPV();
    });

    add("credit/option after the first coupon", [&] {
        const auto swap = ext::make_shared<CreditDefaultSwap>(
            Protection::Buyer, 100.0, 0.01,
            Schedule(today, today + 5 * Years, 3 * Months, NullCalendar(), Unadjusted, Unadjusted,
                     DateGeneration::Forward, false),
            Unadjusted, dc);
        CdsOption option(swap, exercise);
        const Handle<DefaultProbabilityTermStructure> hazard(ext::make_shared<FlatHazardRate>(today, 0.02, dc));
        option.setPricingEngine(ext::make_shared<BlackCdsOptionEngine>(hazard, 0.4, rate, quote(0.3)));
        option.NPV();
    });
    add("credit/integration of a latent model",
        [&] { Integrations::create(LatentModelIntegrationType::LatentModelIntegrationType(-1)); });

    const auto huge = [&](AndreasenHugeVolatilityInterpl::InterpolationType interpolation,
                          AndreasenHugeVolatilityInterpl::CalibrationType calibration) {
        AndreasenHugeVolatilityInterpl::CalibrationSet set;
        for (Real k : {90.0, 100.0, 110.0})
            set.emplace_back(ext::make_shared<VanillaOption>(ext::make_shared<PlainVanillaPayoff>(Option::Call, k),
                                                             exercise),
                             ext::make_shared<SimpleQuote>(0.2));
        AndreasenHugeVolatilityInterpl(set, spot, rate, dividend, interpolation, calibration, 50)
            .optionPrice(0.5, 100.0, Option::Call);
    };
    add("local volatility/interpolation", [&] {
        huge(AndreasenHugeVolatilityInterpl::InterpolationType(-1), AndreasenHugeVolatilityInterpl::Call);
    });
    add("local volatility/calibration", [&] {
        huge(AndreasenHugeVolatilityInterpl::CubicSpline, AndreasenHugeVolatilityInterpl::CalibrationType(-3));
    });
    add("yield/price of a bond helper", [&] {
        const auto bond = ext::make_shared<ZeroCouponBond>(0, NullCalendar(), 100.0, nextYear);
        BondHelper helper(quote(98.0), bond, Bond::Price::Type(-1));
        helper.setTermStructure(const_cast<YieldTermStructure*>(rate.currentLink().get()));
        helper.impliedQuote();
    });
    add("regression/polynomials", [&] { LsmBasisSystem::pathBasisSystem(2, LsmBasisSystem::PolynomialType(-1)); });
    out.write();
    return 0;
}
