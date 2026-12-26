// Which visitors a payoff, an event, a cash flow, a bootstrap helper or a volatility surface accepts. For every object: the classes whose visitor it accepts
// when the visitor knows that class only, the one it chooses when the visitor knows them all, and the error for a
// visitor that knows none.

#include <ql/version.hpp>
#include <ql/cashflows/averagebmacoupon.hpp>
#include <ql/cashflows/capflooredcoupon.hpp>
#include <ql/cashflows/capflooredinflationcoupon.hpp>
#include <ql/cashflows/cpicoupon.hpp>
#include <ql/cashflows/digitalcmscoupon.hpp>
#include <ql/cashflows/digitaliborcoupon.hpp>
#include <ql/cashflows/dividend.hpp>
#include <ql/cashflows/equitycashflow.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/multipleresetscoupon.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/cashflows/rangeaccrual.hpp>
#include <ql/cashflows/simplecashflow.hpp>
#include <ql/cashflows/stubiborcoupon.hpp>
#include <ql/cashflows/zeroinflationcashflow.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/event.hpp>
#include <ql/experimental/commodities/commoditycashflow.hpp>
#include <ql/experimental/coupons/digitalcmsspreadcoupon.hpp>
#include <ql/experimental/coupons/strippedcapflooredcoupon.hpp>
#include <ql/experimental/credit/defaultevent.hpp>
#include <ql/experimental/fx/fxresetcashflows.hpp>
#include <ql/experimental/mcbasket/pathpayoff.hpp>
#include <ql/experimental/termstructures/basisswapratehelpers.hpp>
#include <ql/experimental/termstructures/crosscurrencyratehelpers.hpp>
#include <ql/experimental/termstructures/overnightindexedfundingratehelper.hpp>
#include <ql/experimental/volatility/abcdatmvolcurve.hpp>
#include <ql/experimental/volatility/equityfxvolsurface.hpp>
#include <ql/experimental/volatility/extendedblackvariancecurve.hpp>
#include <ql/experimental/volatility/extendedblackvariancesurface.hpp>
#include <ql/experimental/volatility/sabrvolsurface.hpp>
#include <ql/experimental/volatility/sabrvoltermstructure.hpp>
#include <ql/indexes/bmaindex.hpp>
#include <ql/indexes/equityindex.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/instruments/basketoption.hpp>
#include <ql/instruments/bonds/convertiblebonds.hpp>
#include <ql/instruments/bonds/zerocouponbond.hpp>
#include <ql/instruments/forward.hpp>
#include <ql/instruments/stickyratchet.hpp>
#include <ql/instruments/vanillaswingoption.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/settings.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/credit/defaultprobabilityhelpers.hpp>
#include <ql/termstructures/inflation/inflationhelpers.hpp>
#include <ql/termstructures/volatility/equityfx/andreasenhugelocalvoladapter.hpp>
#include <ql/termstructures/volatility/equityfx/andreasenhugevolatilityadapter.hpp>
#include <ql/termstructures/volatility/equityfx/andreasenhugevolatilityinterpl.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancecurve.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancesurface.hpp>
#include <ql/termstructures/volatility/equityfx/blackvolsurfacedelta.hpp>
#include <ql/termstructures/volatility/equityfx/fixedlocalvolsurface.hpp>
#include <ql/termstructures/volatility/equityfx/gridmodellocalvolsurface.hpp>
#include <ql/termstructures/volatility/equityfx/hestonblackvolsurface.hpp>
#include <ql/termstructures/volatility/equityfx/impliedvoltermstructure.hpp>
#include <ql/termstructures/volatility/equityfx/localconstantvol.hpp>
#include <ql/termstructures/volatility/equityfx/localvolcurve.hpp>
#include <ql/termstructures/volatility/equityfx/localvolsurface.hpp>
#include <ql/termstructures/volatility/equityfx/noexceptlocalvolsurface.hpp>
#include <ql/termstructures/volatility/equityfx/piecewiseblackvariancesurface.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/termstructures/yield/bondhelpers.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/multipleresetsswaphelper.hpp>
#include <ql/termstructures/yield/oisratehelper.hpp>
#include <ql/termstructures/yield/overnightindexfutureratehelper.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct NoVisitor : public AcyclicVisitor {};

    template <class T>
    struct OnlyVisitor : public AcyclicVisitor, public Visitor<T> {
        int visits = 0;
        void visit(T&) override { ++visits; }
    };

    template <class... T>
    struct AnyVisitor;
    template <class T>
    struct AnyVisitor<T> : public virtual AcyclicVisitor, public Visitor<T> {
        const std::vector<std::string>* names = nullptr;
        json visited = json::array();
        void visit(T&) override { visited.push_back(names->back()); }
    };
    template <class T, class... Others>
    struct AnyVisitor<T, Others...> : public AnyVisitor<Others...>, public Visitor<T> {
        using AnyVisitor<Others...>::visit;
        void visit(T&) override { this->visited.push_back((*this->names)[this->names->size() - sizeof...(Others) - 1]); }
    };

    template <class... T>
    class Visits {
      public:
        Visits(ReferenceWriter& out, std::vector<std::string> names) : out_(out), names_(std::move(names)) {}

        template <class Visited>
        void add(const std::string& name, Visited& visited) {
            json accepted = json::array();
            std::size_t i = 0;
            (only<T>(visited, names_[i++], accepted), ...);
            AnyVisitor<T...> any;
            any.names = &names_;
            visited.accept(any);
            std::string error = "no error";
            try {
                NoVisitor none;
                visited.accept(none);
            } catch (const std::exception& e) {
                error = e.what();
            }
            out_.addCase(name, json::object(), {{"accepted", accepted}, {"chosen", any.visited}, {"none", error}});
        }

      private:
        template <class V, class Visited>
        static void only(Visited& visited, const std::string& name, json& accepted) {
            OnlyVisitor<V> visitor;
            try {
                visited.accept(visitor);
            } catch (const std::exception&) {
            }
            for (int i = 0; i < visitor.visits; ++i)
                accepted.push_back(name);
        }

        ReferenceWriter& out_;
        std::vector<std::string> names_;
    };

    template <class Base>
    class Surface : public Base {
      public:
        Surface() : Base(Date(16, September, 2015), TARGET(), Following, Actual365Fixed()) {}
        Date maxDate() const override { return Date::maxDate(); }
        Real minStrike() const override { return 0.0; }
        Real maxStrike() const override { return 1.0; }

      protected:
        ext::shared_ptr<SmileSection> smileSectionImpl(Time t) const override {
            return ext::make_shared<FlatSmileSection>(t, 0.2, Actual365Fixed(), 0.03);
        }
    };

    class AtmCurve : public BlackAtmVolCurve {
      public:
        AtmCurve() : BlackAtmVolCurve(Date(16, September, 2015), TARGET(), Following, Actual365Fixed()) {}
        Date maxDate() const override { return Date::maxDate(); }
        Real minStrike() const override { return 0.0; }
        Real maxStrike() const override { return 1.0; }

      protected:
        Real atmVarianceImpl(Time t) const override { return 0.04 * t; }
        Volatility atmVolImpl(Time) const override { return 0.2; }
    };

    class NoPathPayoff : public PathPayoff {
      public:
        std::string name() const override { return "none"; }
        std::string description() const override { return "none"; }
        void value(const Matrix&, const std::vector<Handle<YieldTermStructure>>&, Array&, Array&, std::vector<Array>&) const override {}
        Size basisSystemDimension() const override { return 0; }
    };

}

int main() {
    ReferenceWriter out("java/patterns/visitors", QL_VERSION, "visitors_probe");

    Visits<Payoff, TypePayoff, StrikedTypePayoff, FloatingTypePayoff, NullPayoff, PlainVanillaPayoff,
           PercentageStrikePayoff, AssetOrNothingPayoff, CashOrNothingPayoff, GapPayoff, SuperFundPayoff,
           SuperSharePayoff, VanillaForwardPayoff, ForwardTypePayoff, DoubleStickyRatchetPayoff, RatchetPayoff,
           StickyPayoff, RatchetMaxPayoff, RatchetMinPayoff, StickyMaxPayoff, StickyMinPayoff, BasketPayoff,
           MinBasketPayoff, MaxBasketPayoff, AverageBasketPayoff, SpreadBasketPayoff>
        payoffs(out, {"Payoff", "TypePayoff", "StrikedTypePayoff", "FloatingTypePayoff", "NullPayoff",
                      "PlainVanillaPayoff", "PercentageStrikePayoff", "AssetOrNothingPayoff", "CashOrNothingPayoff",
                      "GapPayoff", "SuperFundPayoff", "SuperSharePayoff", "VanillaForwardPayoff", "ForwardTypePayoff",
                      "DoubleStickyRatchetPayoff", "RatchetPayoff", "StickyPayoff", "RatchetMaxPayoff",
                      "RatchetMinPayoff", "StickyMaxPayoff", "StickyMinPayoff", "BasketPayoff", "MinBasketPayoff",
                      "MaxBasketPayoff", "AverageBasketPayoff", "SpreadBasketPayoff"});
    const auto payoff = [&](const std::string& name, Payoff&& p) { payoffs.add(name, p); };
    const auto call = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);
    payoff("NullPayoff", NullPayoff());
    payoff("FloatingTypePayoff", FloatingTypePayoff(Option::Call));
    payoff("PlainVanillaPayoff", PlainVanillaPayoff(Option::Call, 100.0));
    payoff("PercentageStrikePayoff", PercentageStrikePayoff(Option::Call, 1.1));
    payoff("AssetOrNothingPayoff", AssetOrNothingPayoff(Option::Call, 100.0));
    payoff("CashOrNothingPayoff", CashOrNothingPayoff(Option::Call, 100.0, 10.0));
    payoff("GapPayoff", GapPayoff(Option::Call, 100.0, 110.0));
    payoff("SuperFundPayoff", SuperFundPayoff(100.0, 110.0));
    payoff("SuperSharePayoff", SuperSharePayoff(100.0, 110.0, 10.0));
    payoff("VanillaForwardPayoff", VanillaForwardPayoff(Option::Call, 100.0));
    payoff("ForwardTypePayoff", ForwardTypePayoff(Position::Long, 100.0));
    payoff("DoubleStickyRatchetPayoff", DoubleStickyRatchetPayoff(1, 1, 1, 1, 1, 0, 0, 0, 0.02, 0.03, 0.5));
    payoff("RatchetPayoff", RatchetPayoff(1, 1, 0, 0, 0.02, 0.5));
    payoff("StickyPayoff", StickyPayoff(1, 1, 0, 0, 0.02, 0.5));
    payoff("RatchetMaxPayoff", RatchetMaxPayoff(1, 1, 1, 0, 0, 0, 0.02, 0.03, 0.5));
    payoff("RatchetMinPayoff", RatchetMinPayoff(1, 1, 1, 0, 0, 0, 0.02, 0.03, 0.5));
    payoff("StickyMaxPayoff", StickyMaxPayoff(1, 1, 1, 0, 0, 0, 0.02, 0.03, 0.5));
    payoff("StickyMinPayoff", StickyMinPayoff(1, 1, 1, 0, 0, 0, 0.02, 0.03, 0.5));
    payoff("MinBasketPayoff", MinBasketPayoff(call));
    payoff("MaxBasketPayoff", MaxBasketPayoff(call));
    payoff("AverageBasketPayoff", AverageBasketPayoff(call, 2));
    payoff("SpreadBasketPayoff", SpreadBasketPayoff(call));

    const Date today(16, September, 2015), start(16, November, 2015), end(16, May, 2016);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual360();
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, dc));
    const auto ibor = ext::make_shared<Euribor6M>(curve);
    const auto cms = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve);
    const auto spread =
        ext::make_shared<SwapSpreadIndex>("spread", cms, ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, curve));
    const auto rpi = ext::make_shared<UKRPI>();
    const auto yoy = ext::make_shared<YoYInflationIndex>(rpi);
    const auto equity = ext::make_shared<EquityIndex>("equity", TARGET(), EURCurrency());
    const Schedule resets(start, end, 3 * Months, TARGET(), Following, Following, DateGeneration::Forward, false);

    Visits<Event, Callability, SoftCallability, CashFlow, SimpleCashFlow, Redemption, AmortizingPayment, Dividend,
           FixedDividend, FractionalDividend, IndexedCashFlow, EquityCashFlow, ZeroInflationCashFlow, CPICashFlow,
           Coupon, FixedRateCoupon, FloatingRateCoupon, IborCoupon, CmsCoupon, CmsSpreadCoupon, OvernightIndexedCoupon,
           AverageBMACoupon, MultipleResetsCoupon, RangeAccrualFloatersCoupon, CappedFlooredCoupon,
           CappedFlooredIborCoupon, CappedFlooredCmsCoupon, CappedFlooredCmsSpreadCoupon,
           CappedFlooredOvernightIndexedCoupon, StrippedCappedFlooredCoupon, DigitalCoupon, DigitalIborCoupon,
           DigitalCmsCoupon, DigitalCmsSpreadCoupon, InflationCoupon, CPICoupon, YoYInflationCoupon,
           CappedFlooredYoYInflationCoupon, StubIborCoupon,
           DefaultEvent, FailureToPayEvent, BankruptcyEvent, DefaultEvent::DefaultSettlement, CommodityCashFlow,
           FxResetCoupon, FxResetNotionalExchange>
        events(out, {"Event", "Callability", "SoftCallability", "CashFlow", "SimpleCashFlow", "Redemption",
                     "AmortizingPayment", "Dividend", "FixedDividend", "FractionalDividend", "IndexedCashFlow",
                     "EquityCashFlow", "ZeroInflationCashFlow", "CPICashFlow", "Coupon", "FixedRateCoupon",
                     "FloatingRateCoupon", "IborCoupon", "CmsCoupon", "CmsSpreadCoupon", "OvernightIndexedCoupon",
                     "AverageBMACoupon", "MultipleResetsCoupon", "RangeAccrualFloatersCoupon", "CappedFlooredCoupon",
                     "CappedFlooredIborCoupon", "CappedFlooredCmsCoupon", "CappedFlooredCmsSpreadCoupon",
                     "CappedFlooredOvernightIndexedCoupon", "StrippedCappedFlooredCoupon", "DigitalCoupon",
                     "DigitalIborCoupon", "DigitalCmsCoupon", "DigitalCmsSpreadCoupon", "InflationCoupon", "CPICoupon",
                     "YoYInflationCoupon", "CappedFlooredYoYInflationCoupon", "StubIborCoupon", "DefaultEvent",
                     "FailureToPayEvent", "BankruptcyEvent", "DefaultSettlement", "CommodityCashFlow", "FxResetCoupon",
                     "FxResetNotionalExchange"});
    const auto event = [&](const std::string& name, Event&& e) { events.add(name, e); };

    const Bond::Price price(101.0, Bond::Price::Clean);
    event("SimpleEvent", detail::simple_event(end));
    event("Callability", Callability(price, Callability::Call, end));
    event("SoftCallability", SoftCallability(price, end, 1.2));
    event("SimpleCashFlow", SimpleCashFlow(1.0, end));
    event("Redemption", Redemption(1.0, end));
    event("AmortizingPayment", AmortizingPayment(1.0, end));
    event("FixedDividend", FixedDividend(1.0, end));
    event("FractionalDividend", FractionalDividend(0.01, 100.0, end));
    event("IndexedCashFlow", IndexedCashFlow(100.0, equity, start, end, end));
    event("EquityCashFlow", EquityCashFlow(100.0, equity, start, end, end));
    event("ZeroInflationCashFlow", ZeroInflationCashFlow(100.0, rpi, CPI::Flat, start, end, 3 * Months, end));
    event("CPICashFlow", CPICashFlow(100.0, rpi, start, 250.0, end, 3 * Months, CPI::Flat, end));

    const auto iborCoupon = ext::make_shared<IborCoupon>(end, 100.0, start, end, 2, ibor);
    const auto cmsCoupon = ext::make_shared<CmsCoupon>(end, 100.0, start, end, 2, cms);
    const auto spreadCoupon = ext::make_shared<CmsSpreadCoupon>(end, 100.0, start, end, 2, spread);
    const auto overnight =
        ext::make_shared<OvernightIndexedCoupon>(end, 100.0, start, end, ext::make_shared<Estr>(curve));
    const auto yoyCoupon = ext::make_shared<YoYInflationCoupon>(end, 100.0, start, end, 0, yoy, 3 * Months, CPI::Flat, dc);
    event("FixedRateCoupon", FixedRateCoupon(end, 100.0, 0.02, dc, start, end));
    event("FloatingRateCoupon", FloatingRateCoupon(end, 100.0, start, end, 2, ibor));
    event("IborCoupon", IborCoupon(*iborCoupon));
    event("CmsCoupon", CmsCoupon(*cmsCoupon));
    event("CmsSpreadCoupon", CmsSpreadCoupon(*spreadCoupon));
    event("OvernightIndexedCoupon", OvernightIndexedCoupon(*overnight));
    event("AverageBMACoupon", AverageBMACoupon(end, 100.0, start, end, ext::make_shared<BMAIndex>(curve)));
    event("MultipleResetsCoupon", MultipleResetsCoupon(end, 100.0, resets, 2, ext::make_shared<Euribor3M>(curve)));
    event("RangeAccrualFloatersCoupon",
          RangeAccrualFloatersCoupon(end, 100.0, ibor, start, end, 2, dc, 1.0, 0.0, start, end, resets, 0.01, 0.05));
    event("CappedFlooredCoupon", CappedFlooredCoupon(iborCoupon, 0.04, 0.01));
    event("CappedFlooredIborCoupon", CappedFlooredIborCoupon(end, 100.0, start, end, 2, ibor, 1.0, 0.0, 0.04, 0.01));
    event("CappedFlooredCmsCoupon", CappedFlooredCmsCoupon(end, 100.0, start, end, 2, cms, 1.0, 0.0, 0.04, 0.01));
    event("CappedFlooredCmsSpreadCoupon",
          CappedFlooredCmsSpreadCoupon(end, 100.0, start, end, 2, spread, 1.0, 0.0, 0.04, 0.01));
    event("CappedFlooredOvernightIndexedCoupon", CappedFlooredOvernightIndexedCoupon(overnight, 0.04, 0.01));
    event("StrippedCappedFlooredCoupon",
          StrippedCappedFlooredCoupon(ext::make_shared<CappedFlooredCoupon>(iborCoupon, 0.04, 0.01)));
    event("StrippedCappedFlooredCoupon on Ibor", StrippedCappedFlooredCoupon(ext::make_shared<CappedFlooredIborCoupon>(
                                                     end, 100.0, start, end, 2, ibor, 1.0, 0.0, 0.04, 0.01)));
    event("DigitalCoupon", DigitalCoupon(iborCoupon, 0.04));
    event("DigitalIborCoupon", DigitalIborCoupon(iborCoupon, 0.04));
    event("DigitalCmsCoupon", DigitalCmsCoupon(cmsCoupon, 0.04));
    event("DigitalCmsSpreadCoupon", DigitalCmsSpreadCoupon(spreadCoupon, 0.04));
    event("CPICoupon", CPICoupon(250.0, end, 100.0, start, end, rpi, 3 * Months, CPI::Flat, dc, 0.02));
    event("YoYInflationCoupon", YoYInflationCoupon(*yoyCoupon));
    event("CappedFlooredYoYInflationCoupon", CappedFlooredYoYInflationCoupon(yoyCoupon, 0.04, 0.01));
    event("StubIborCoupon", StubIborCoupon(end, 100.0, start, end, 2, StubIndexSelection(StubIndexSelection::ClosestIndex, {ibor})));
    event("DefaultEvent", DefaultEvent(end, DefaultType(), EURCurrency(), SeniorSec));
    event("FailureToPayEvent", FailureToPayEvent(end, EURCurrency(), SeniorSec, 1.0, Date(), 0.4));
    BankruptcyEvent bankruptcy(end, EURCurrency(), SeniorSec, Date(), 0.4);
    events.add("BankruptcyEvent", bankruptcy);
    events.add("DefaultSettlement", const_cast<DefaultEvent::DefaultSettlement&>(bankruptcy.settlement()));
    const Money euro(1.0, EURCurrency());
    event("CommodityCashFlow", CommodityCashFlow(end, euro, euro, euro, euro, 1.0, 1.0, true));
    event("FxResetCoupon", FxResetCoupon(iborCoupon, 100.0, FxReset(start, start)));
    event("FxResetNotionalExchange", FxResetNotionalExchange(end, 100.0, FxReset(start, start), std::nullopt));

    Visits<RateHelper, RelativeDateRateHelper, FuturesRateHelper, DepositRateHelper, FraRateHelper, SwapRateHelper,
           BMASwapRateHelper, FxSwapRateHelper, OISRateHelper, OvernightIndexFutureRateHelper, SofrFutureRateHelper,
           MultipleResetsSwapRateHelper, BondHelper, FixedRateBondHelper, CPIBondHelper, IborIborBasisSwapRateHelper,
           OvernightIborBasisSwapRateHelper, OvernightOvernightBasisSwapRateHelper,
           ConstNotionalCrossCurrencyBasisSwapRateHelper, MtMCrossCurrencyBasisSwapRateHelper,
           ConstNotionalCrossCurrencySwapRateHelper, OvernightIndexedFundingRateHelper>
        helpers(out, {"BootstrapHelper", "RelativeDateBootstrapHelper", "FuturesRateHelper", "DepositRateHelper",
                      "FraRateHelper", "SwapRateHelper", "BMASwapRateHelper", "FxSwapRateHelper", "OISRateHelper",
                      "OvernightIndexFutureRateHelper", "SofrFutureRateHelper", "MultipleResetsSwapRateHelper",
                      "BondHelper", "FixedRateBondHelper", "CPIBondHelper", "IborIborBasisSwapRateHelper",
                      "OvernightIborBasisSwapRateHelper", "OvernightOvernightBasisSwapRateHelper",
                      "ConstNotionalCrossCurrencyBasisSwapRateHelper", "MtMCrossCurrencyBasisSwapRateHelper",
                      "ConstNotionalCrossCurrencySwapRateHelper", "OvernightIndexedFundingRateHelper"});
    const auto helper = [&](const std::string& name, RateHelper&& h) { helpers.add(name, h); };
    const Handle<Quote> quote(ext::make_shared<SimpleQuote>(0.01)), bondPrice(ext::make_shared<SimpleQuote>(100.0));
    const auto estr = ext::make_shared<Estr>(curve);
    const auto sofr = ext::make_shared<Sofr>(curve);
    const auto libor = ext::make_shared<USDLibor>(3 * Months, curve);
    const auto euribor3M = ext::make_shared<Euribor3M>(curve);
    helper("FuturesRateHelper", FuturesRateHelper(bondPrice, Date(16, December, 2015), ibor));
    helper("DepositRateHelper", DepositRateHelper(quote, ibor));
    helper("FraRateHelper", FraRateHelper(quote, 3, ibor));
    helper("SwapRateHelper", SwapRateHelper(quote, cms));
    helper("BMASwapRateHelper", BMASwapRateHelper(quote, 5 * Years, 2, TARGET(), 3 * Months, Following, dc,
                                                  ext::make_shared<BMAIndex>(curve), libor));
    helper("FxSwapRateHelper", FxSwapRateHelper(quote, quote, 3 * Months, 2, TARGET(), Following, false, true, curve));
    helper("OISRateHelper", OISRateHelper(2, 1 * Years, quote, estr));
    helper("OvernightIndexFutureRateHelper",
           OvernightIndexFutureRateHelper(bondPrice, Date(16, December, 2015), Date(16, March, 2016), sofr));
    helper("SofrFutureRateHelper", SofrFutureRateHelper(bondPrice, December, 2015, Quarterly));
    helper("MultipleResetsSwapRateHelper", MultipleResetsSwapRateHelper(2, 2 * Years, quote, euribor3M, 2));
    helper("BondHelper", BondHelper(bondPrice, ext::make_shared<ZeroCouponBond>(2, TARGET(), 100.0, Date(16, May, 2018))));
    helper("FixedRateBondHelper", FixedRateBondHelper(bondPrice, 2, 100.0, resets, {0.02}, dc));
    helper("CPIBondHelper",
           CPIBondHelper(bondPrice, 2, 100.0, 250.0, 3 * Months, rpi, CPI::Flat, resets, {0.02}, dc));
    helper("IborIborBasisSwapRateHelper", IborIborBasisSwapRateHelper(quote, 2 * Years, 2, TARGET(), Following, false,
                                                                      euribor3M, ibor, curve, true));
    helper("OvernightIborBasisSwapRateHelper",
           OvernightIborBasisSwapRateHelper(quote, 2 * Years, 2, TARGET(), Following, false, estr, ibor));
    helper("OvernightOvernightBasisSwapRateHelper",
           OvernightOvernightBasisSwapRateHelper(quote, 2 * Years, 2, TARGET(), Following, false, estr,
                                                 ext::make_shared<Sofr>(curve)));
    helper("ConstNotionalCrossCurrencyBasisSwapRateHelper",
           ConstNotionalCrossCurrencyBasisSwapRateHelper(quote, 2 * Years, 2, TARGET(), Following, false, euribor3M,
                                                         libor, curve, true, true));
    helper("MtMCrossCurrencyBasisSwapRateHelper",
           MtMCrossCurrencyBasisSwapRateHelper(quote, 2 * Years, 2, TARGET(), Following, false, euribor3M, libor, curve,
                                               true, true, true));
    helper("ConstNotionalCrossCurrencySwapRateHelper",
           ConstNotionalCrossCurrencySwapRateHelper(quote, 2 * Years, 2, TARGET(), Following, false, Annual, dc,
                                                    euribor3M, curve, true));
    helper("OvernightIndexedFundingRateHelper",
           OvernightIndexedFundingRateHelper(quote, 1 * Years, 2, TARGET(), Following, false, estr, 1 * Years, dc));

    Visits<BlackAtmVolCurve, AbcdAtmVolCurve, BlackVolSurface, EquityFXVolSurface, InterestRateVolSurface,
           SabrVolSurface>
        surfaces(out, {"BlackAtmVolCurve", "AbcdAtmVolCurve", "BlackVolSurface", "EquityFXVolSurface",
                       "InterestRateVolSurface", "SabrVolSurface"});
    AtmCurve atm;
    surfaces.add("BlackAtmVolCurve", atm);
    std::vector<Period> tenors;
    std::vector<Handle<Quote>> vols;
    for (Integer i = 1; i <= 6; ++i) {
        tenors.push_back(i * Years);
        vols.emplace_back(ext::make_shared<SimpleQuote>(0.2));
    }
    AbcdAtmVolCurve abcd(0, TARGET(), tenors, vols, {true});
    surfaces.add("AbcdAtmVolCurve", abcd);
    Surface<BlackVolSurface> surface;
    surfaces.add("BlackVolSurface", surface);
    Surface<EquityFXVolSurface> equityFx;
    surfaces.add("EquityFXVolSurface", equityFx);
    const std::vector<std::vector<Handle<Quote>>> spreads(2, std::vector<Handle<Quote>>(3, quote));
    SabrVolSurface sabr(ibor, Handle<BlackAtmVolCurve>(ext::make_shared<AtmCurve>()),
                        std::vector<Period>{1 * Years, 2 * Years}, {-0.01, 0.0, 0.01}, spreads);
    surfaces.add("SabrVolSurface", sabr);

    Visits<BlackVolTermStructure, BlackVolatilityTermStructure, BlackVarianceTermStructure, BlackConstantVol,
           BlackVarianceCurve, BlackVarianceSurface, BlackVolatilitySurfaceDelta, ImpliedVolTermStructure,
           PiecewiseBlackVarianceSurface, ExtendedBlackVarianceCurve, ExtendedBlackVarianceSurface>
        black(out, {"BlackVolTermStructure", "BlackVolatilityTermStructure", "BlackVarianceTermStructure",
                    "BlackConstantVol", "BlackVarianceCurve", "BlackVarianceSurface", "BlackVolatilitySurfaceDelta",
                    "ImpliedVolTermStructure", "PiecewiseBlackVarianceSurface", "ExtendedBlackVarianceCurve",
                    "ExtendedBlackVarianceSurface"});
    const auto blackVol = [&](const std::string& name, BlackVolTermStructure&& v) { black.add(name, v); };
    const std::vector<Date> expiries = {end, end + 1 * Years};
    const std::vector<Real> strikes = {90.0, 110.0};
    const Matrix matrix(2, 2, 0.2);
    const Handle<Quote> spot(ext::make_shared<SimpleQuote>(100.0)), vol(ext::make_shared<SimpleQuote>(0.2));
    const Handle<BlackVolTermStructure> constant(ext::make_shared<BlackConstantVol>(today, TARGET(), 0.2, dc));
    const auto smile = ext::make_shared<FlatSmileSection>(end, 0.2, dc, today, 100.0);
    const auto andreasenHuge = ext::make_shared<AndreasenHugeVolatilityInterpl>(
        AndreasenHugeVolatilityInterpl::CalibrationSet{
            {ext::make_shared<VanillaOption>(call, ext::make_shared<EuropeanExercise>(end)), *vol}},
        spot, curve, curve);
    const Handle<HestonModel> heston(ext::make_shared<HestonModel>(
        ext::make_shared<HestonProcess>(curve, curve, spot, 0.04, 1.0, 0.04, 0.3, -0.5)));
    blackVol("BlackConstantVol", BlackConstantVol(today, TARGET(), 0.2, dc));
    blackVol("BlackVarianceCurve", BlackVarianceCurve(today, expiries, {0.2, 0.2}, dc));
    blackVol("BlackVarianceSurface", BlackVarianceSurface(today, TARGET(), expiries, strikes, matrix, dc));
    blackVol("BlackVolatilitySurfaceDelta",
             BlackVolatilitySurfaceDelta(today, expiries, {-0.25}, {0.25}, false, matrix, dc, TARGET(), spot, curve, curve));
    blackVol("ImpliedVolTermStructure", ImpliedVolTermStructure(constant, start));
    blackVol("PiecewiseBlackVarianceSurface", PiecewiseBlackVarianceSurface(today, end, smile, dc));
    blackVol("ExtendedBlackVarianceCurve", ExtendedBlackVarianceCurve(today, expiries, {vol, vol}, dc));
    blackVol("ExtendedBlackVarianceSurface",
             ExtendedBlackVarianceSurface(today, TARGET(), expiries, strikes, {vol, vol, vol, vol}, dc));
    blackVol("HestonBlackVolSurface", HestonBlackVolSurface(heston));
    blackVol("AndreasenHugeVolatilityAdapter", AndreasenHugeVolatilityAdapter(andreasenHuge));
    blackVol("SABRVolTermStructure", SABRVolTermStructure(0.2, 0.9, 0.3, -0.2, 100.0, 0.01, today, dc));

    Visits<LocalVolTermStructure, LocalConstantVol, LocalVolCurve, LocalVolSurface> local(
        out, {"LocalVolTermStructure", "LocalConstantVol", "LocalVolCurve", "LocalVolSurface"});
    const auto localVol = [&](const std::string& name, LocalVolTermStructure&& v) { local.add(name, v); };
    const auto levels = ext::make_shared<std::vector<Real>>(strikes);
    localVol("LocalConstantVol", LocalConstantVol(today, 0.2, dc));
    localVol("LocalVolCurve", LocalVolCurve(Handle<BlackVarianceCurve>(ext::make_shared<BlackVarianceCurve>(
                                  today, expiries, std::vector<Volatility>{0.2, 0.2}, dc))));
    localVol("LocalVolSurface", LocalVolSurface(constant, curve, curve, spot));
    localVol("NoExceptLocalVolSurface", NoExceptLocalVolSurface(constant, curve, curve, spot, 0.1));
    localVol("FixedLocalVolSurface",
             FixedLocalVolSurface(today, expiries, strikes, ext::make_shared<Matrix>(matrix), dc));
    localVol("GridModelLocalVolSurface", GridModelLocalVolSurface(today, expiries, {levels, levels}, dc));
    localVol("AndreasenHugeLocalVolAdapter", AndreasenHugeLocalVolAdapter(andreasenHuge));

    Visits<PathPayoff, Payoff> paths(out, {"PathPayoff", "Payoff"});
    NoPathPayoff path;
    paths.add("PathPayoff", path);
    out.write();
    return 0;
}
