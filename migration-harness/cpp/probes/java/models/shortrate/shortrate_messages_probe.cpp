// migration-harness/cpp/probes/java/models/shortrate/shortrate_messages_probe.cpp
// Checks of the one-factor short rate models, calibration of a Gsr model piece by piece, the trace of a Markov
// functional model, and swaption helpers on overnight indexes.

#include <ql/version.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/models/shortrate/calibrationhelpers/swaptionhelper.hpp>
#include <ql/models/shortrate/onefactormodels/extendedcoxingersollross.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/models/shortrate/onefactormodels/markovfunctional.hpp>
#include <ql/pricingengines/swaption/gaussian1djamshidianswaptionengine.hpp>
#include <ql/pricingengines/swaption/jamshidianswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include <numeric>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const Date today(16, September, 2015);

    std::string message(const std::function<void()>& f) {
        try {
            f();
        } catch (const std::exception& e) {
            return e.what();
        }
        return "none";
    }

    json flags(const std::vector<bool>& v) {
        json result = json::array();
        for (bool b : v)
            result.push_back(b);
        return result;
    }

    Handle<YieldTermStructure> flat(Real rate) {
        return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, rate, Actual365Fixed()));
    }

    Handle<Quote> quote(Real x) { return Handle<Quote>(ext::make_shared<SimpleQuote>(x)); }

    void gsr(ReferenceWriter& out) {
        const auto curve = flat(0.03);
        const std::vector<Date> steps = {today + 1 * Years, today + 2 * Years};
        const std::vector<Real> vols = {0.01, 0.011, 0.012};
        for (const std::vector<Real>& reversions : {std::vector<Real>{0.02}, std::vector<Real>{0.02, 0.03, 0.04}}) {
            Gsr model(curve, steps, vols, reversions);
            out.addCase("gsr, fixed parameters, " + std::to_string(reversions.size()), {{"reversions", reversions}},
                        {{"fixed reversions", flags(model.FixedReversions())},
                         {"fixed volatilities", flags(model.FixedVolatilities())},
                         {"move volatility", flags(model.MoveVolatility(1))},
                         {"move reversion", flags(model.MoveReversion(0))},
                         {"no volatility", message([&] { model.MoveVolatility(3); })},
                         {"no reversion", message([&] { model.MoveReversion(3); })}});
        }
        out.addCase("gsr, messages", json::object(),
                    {message([&] { Gsr(curve, steps, {0.01, 0.02}, 0.01); }),
                     message([&] { Gsr(curve, steps, vols, {0.01, 0.02}); }),
                     message([&] { Gsr(curve, {today, today + 1 * Years}, vols, 0.01); }),
                     message([&] { Gsr(curve, {today + 1 * Years, today + 1 * Years}, vols, 0.01); })});

        const auto model = ext::make_shared<Gsr>(curve, steps, vols, std::vector<Real>{0.02, 0.02, 0.02});
        const auto engine = ext::make_shared<Gaussian1dJamshidianSwaptionEngine>(model);
        const auto index = ext::make_shared<Euribor6M>(curve);
        auto helpers = [&](const std::vector<Period>& maturities, const std::vector<Period>& lengths, const std::vector<Real>& v) {
            std::vector<ext::shared_ptr<BlackCalibrationHelper>> result;
            for (Size i = 0; i < maturities.size(); ++i) {
                result.push_back(ext::make_shared<SwaptionHelper>(maturities[i], lengths[i], quote(v[i]), index, 1 * Years,
                                                                  Thirty360(Thirty360::European), Actual365Fixed(), curve));
                result.back()->setPricingEngine(engine);
            }
            return result;
        };
        LevenbergMarquardt method;
        const EndCriteria criteria(1000, 10, 1e-8, 1e-8, 1e-8);
        auto state = [&] {
            json result = {{"volatility", json::array()}, {"reversion", json::array()}};
            for (Real x : model->volatility())
                result["volatility"].push_back(x);
            for (Real x : model->reversion())
                result["reversion"].push_back(x);
            return result;
        };
        json states = json::array();
        model->calibrateVolatilitiesIterative(helpers({1 * Years, 2 * Years, 3 * Years}, {5 * Years, 5 * Years, 5 * Years}, {0.35, 0.33, 0.31}),
                                              method, criteria);
        states.push_back(state());
        model->calibrateReversionsIterative(helpers({1 * Years, 2 * Years}, {1 * Years, 1 * Years}, {0.36, 0.35}), method, criteria);
        states.push_back(state());
        out.addCase("gsr, one parameter after the other", json::object(), states);
    }

    void overnightSwapRate(ReferenceWriter& out) {
        const Handle<YieldTermStructure> curve = flat(0.03), other = flat(0.02);
        const auto model = ext::make_shared<Gsr>(curve, std::vector<Date>(), std::vector<Real>{0.01}, 0.02);
        const Date fixing = TARGET().adjust(today + 1 * Years);
        json values = json::array();
        for (const auto& forwarding : {Handle<YieldTermStructure>(), curve, other}) {
            const auto index = ext::make_shared<OvernightIndexedSwapIndex>("test", 3 * Years, 2, EURCurrency(), ext::make_shared<Eonia>(forwarding));
            for (Real y : {0.0, 1.0})
                values.push_back({model->swapRate(fixing, 3 * Years, fixing, y, index), model->swapAnnuity(fixing, 3 * Years, fixing, y, index)});
        }
        out.addCase("swap rate of an overnight index", json::object(), values);
    }

    typedef MarkovFunctional::ModelSettings Settings_;

    ext::shared_ptr<MarkovFunctional> markov(const std::vector<Date>& expiries, const std::vector<Period>& tenors, const Settings_& settings,
                                             Real vol = 0.2, Real shift = 0.0) {
        const Handle<SwaptionVolatilityStructure> surface(ext::make_shared<ConstantSwaptionVolatility>(
            today, TARGET(), Following, vol, Actual365Fixed(), ShiftedLognormal, shift));
        const auto curve = flat(0.03);
        return ext::make_shared<MarkovFunctional>(curve, 0.01, std::vector<Date>(), std::vector<Real>{0.01}, surface, expiries, tenors,
                                                  ext::make_shared<EuriborSwapIsdaFixA>(1 * Years), settings);
    }

    std::string text(const MarkovFunctional::ModelOutputs& o) {
        std::ostringstream s;
        s << o;
        return s.str();
    }

    // rates that go up and down with the digital price
    class Wave : public MarkovFunctional::CustomSmileSection {
      public:
        Wave(ext::shared_ptr<SmileSection> source, Real atm) : source_(std::move(source)), atm_(atm) {}
        Real minStrike() const override { return source_->minStrike(); }
        Real maxStrike() const override { return source_->maxStrike(); }
        Real atmLevel() const override { return atm_; }
        const Date& exerciseDate() const override { return source_->exerciseDate(); }
        Time exerciseTime() const override { return source_->exerciseTime(); }
        const DayCounter& dayCounter() const override { return source_->dayCounter(); }
        Real inverseDigitalCall(Real price, Real discount) const override { return atm_ * (1.5 + std::sin(6.0 * price / discount)); }

      protected:
        Volatility volatilityImpl(Rate strike) const override { return source_->volatility(strike); }

      private:
        ext::shared_ptr<SmileSection> source_;
        Real atm_;
    };

    class WaveFactory : public MarkovFunctional::CustomSmileFactory {
      public:
        ext::shared_ptr<MarkovFunctional::CustomSmileSection> smileSection(const ext::shared_ptr<SmileSection>& source, Real atm) const override {
            return ext::make_shared<Wave>(source, atm);
        }
    };

    void markovFunctional(ReferenceWriter& out) {
        const std::vector<Date> expiries = {TARGET().adjust(today + 1 * Years), TARGET().adjust(today + 2 * Years)};
        const std::vector<Period> tenors = {2 * Years, 1 * Years};
        const auto small = Settings_().withYGridPoints(8).withGaussHermitePoints(8);
        const auto caplets = [&](const std::vector<Date>& dates) {
            const Handle<OptionletVolatilityStructure> surface(
                ext::make_shared<ConstantOptionletVolatility>(today, TARGET(), Following, 0.2, Actual365Fixed()));
            return ext::make_shared<MarkovFunctional>(flat(0.03), 0.01, std::vector<Date>(), std::vector<Real>{0.01}, surface, dates,
                                                      ext::make_shared<Euribor6M>(), small);
        };
        auto settings = [&](const Settings_& s) { return message([&] { markov(expiries, tenors, s); }); };
        const int kahale = Settings_::KahaleSmile, sabr = Settings_::SabrSmile, custom = Settings_::CustomSmile;
        out.addCase("markov functional, messages", json::object(),
                    {message([&] { markov(expiries, {1 * Years}, small); }),
                     message([&] { markov({}, {}, small); }),
                     message([&] { caplets({}); }),
                     message([&] { markov({expiries[0], expiries[0]}, tenors, small); }),
                     message([&] { caplets({expiries[0], expiries[0]}); }),
                     settings(Settings_().withAdjustments(kahale | sabr | custom)),
                     settings(Settings_().withYGridPoints(0)),
                     settings(Settings_().withYStdDevs(-1.5)),
                     settings(Settings_().withGaussHermitePoints(0)),
                     settings(Settings_().withDigitalGap(0.0)),
                     settings(Settings_().withMarketRateAccuracy(-1e-7)),
                     settings(Settings_().withLowerRateBound(0.01)),
                     settings(Settings_().withAdjustments(0).withLowerRateBound(3.0)),
                     settings(Settings_().withAdjustments(custom))});

        for (const auto& [name, s] : std::vector<std::pair<std::string, Settings_>>{
                 {"kahale", Settings_(small).withSmileMoneynessCheckpoints({0.5, 0.8, 1.0, 1.25, 1.75})},
                 {"adjusted", Settings_(small).withAdjustments(1023 & ~(custom | sabr | kahale | Settings_::KahaleInterpolation |
                                                                       Settings_::SmileDeleteArbitragePoints))
                                  .withSmileMoneynessCheckpoints({0.7, 0.9, 1.0, 1.2, 1.5})},
                 {"rough", Settings_(small).withAdjustments(0).withDigitalGap(1e-3).withYStdDevs(3.0)
                               .withUpperRateBound(0.1).withSmileMoneynessCheckpoints({0.7, 0.9, 1.1, 1.3})},
                 {"narrow", Settings_(small).withYStdDevs(1.0).withYGridPoints(3).withAdjustments(Settings_::AdjustDigitals)
                                .withSmileMoneynessCheckpoints({0.7, 0.9, 1.1, 1.3})},
                 {"custom", Settings_(small).withYGridPoints(5).withAdjustments(custom).withCustomSmileFactory(ext::make_shared<WaveFactory>())
                                .withSmileMoneynessCheckpoints({0.7, 0.9, 1.1, 1.3})}}) {
            // C++ may refuse a smile on one platform and take it on another
            json result;
            try {
                result = {{"trace", text(markov(expiries, tenors, s)->modelOutputs())}};
            } catch (const std::exception& e) {
                result = {{"message", e.what()}};
            }
    
            out.addCase("markov functional, trace, " + name,
                        {{"adjustments", s.adjustments_}, {"checkpoints", s.smileMoneynessCheckpoints_}, {"gap", s.digitalGap_},
                         {"grid", s.yGridPoints_}, {"std devs", s.yStdDevs_}, {"upper", s.upperRateBound_}},
                        result);
        }
        {
            out.addCase("markov functional, trace of old outputs", json::object(), message([&] {
                            const auto model = markov(expiries, tenors, small);
                            const MarkovFunctional::ModelOutputs copy = model->modelOutputs();
                            model->setParams(Array(1, 0.012));
                            MarkovFunctional::ModelOutputs changed = copy;
                            changed.dirty_ = true;
                            text(changed);
                        }));
        }
    }

    void swaptionHelpers(ReferenceWriter& out) {
        const Handle<YieldTermStructure> curve = flat(0.03), discount = flat(0.02);
        const auto model = ext::make_shared<HullWhite>(discount, 0.05, 0.01);
        const ext::shared_ptr<IborIndex> euribor = ext::make_shared<Euribor6M>(curve), eonia = ext::make_shared<Eonia>(curve);
        const Date exercise = TARGET().adjust(today + 18 * Months), end = TARGET().adjust(today + 60 * Months), weekend(17, September, 2016);
        struct Case {
            std::string name;
            bool overnight;
            int dates; // given ones
            Real strike;
            Natural settlement;
            RateAveraging::Type averaging;
        };
        const Natural none = Null<Natural>();
        for (const Case& c : std::vector<Case>{{"ibor", false, 0, Null<Real>(), none, RateAveraging::Compound},
                                               {"ibor, settlement", false, 1, 0.04, 5, RateAveraging::Compound},
                                               {"ibor on a holiday", false, 3, 0.02, none, RateAveraging::Compound},
                                               {"ibor on a holiday, settlement", false, 3, 0.02, 0, RateAveraging::Compound},
                                               {"overnight", true, 0, Null<Real>(), none, RateAveraging::Compound},
                                               {"overnight, simple", true, 0, 0.025, none, RateAveraging::Simple},
                                               {"overnight, dates", true, 2, 0.04, 2, RateAveraging::Compound}}) {
            const auto index = c.overnight ? eonia : euribor;
            const auto vol = ext::make_shared<SimpleQuote>(0.2);
            const Thirty360 fixed(Thirty360::European);
            const auto type = BlackCalibrationHelper::RelativePriceError;
            ext::shared_ptr<SwaptionHelper> helper;
            const Handle<Quote> v(vol);
            if (c.dates == 0)
                helper = ext::make_shared<SwaptionHelper>(1 * Years, 3 * Years, v, index, 1 * Years, fixed, Actual365Fixed(), discount, type,
                                                          c.strike, 100.0, ShiftedLognormal, 0.0, c.settlement, c.averaging);
            else if (c.dates == 2)
                helper = ext::make_shared<SwaptionHelper>(exercise, end, v, index, 1 * Years, fixed, Actual365Fixed(), discount, type,
                                                          c.strike, 100.0, ShiftedLognormal, 0.0, c.settlement, c.averaging);
            else
                helper = ext::make_shared<SwaptionHelper>(c.dates == 1 ? exercise : weekend, 3 * Years, v, index, 1 * Years, fixed,
                                                          Actual365Fixed(), discount, type, c.strike, 100.0, ShiftedLognormal, 0.0,
                                                          c.settlement, c.averaging);
            const std::string noEngine = message([&] { helper->modelValue(); });
            const std::string swaption = message([&] { helper->swaption()->NPV(); });
            json result = {{"market value", helper->marketValue()},
                           {"no engine", noEngine},
                           {"swaption", swaption},
                           {"black price", helper->blackPrice(0.3)},
                           {"start", helper->underlying()->startDate().serialNumber()},
                           {"maturity", helper->underlying()->maturityDate().serialNumber()},
                           {"fixed rate", helper->underlying()->fixedRate()},
                           {"fair rate", helper->underlying()->fairRate()},
                           {"type", int(helper->underlying()->type())},
                           {"coupons", helper->underlying()->floatingLeg().size()}};
            std::list<Time> times;
            helper->addTimesTo(times);
            result["times"] = {times.size(), times.front(), times.back(), std::accumulate(times.begin(), times.end(), 0.0)};
            helper->setPricingEngine(ext::make_shared<JamshidianSwaptionEngine>(model));
            result["model value"] = helper->modelValue();
            result["error"] = helper->calibrationError();
            vol->setValue(0.0);
            result["market value at 0"] = helper->marketValue();
            result["error at 0"] = helper->calibrationError();
            out.addCase("swaption helper, " + c.name,
                        {{"overnight", c.overnight}, {"dates", c.dates}, {"strike", c.strike == Null<Real>() ? json(nullptr) : json(c.strike)},
                         {"settlement", c.settlement == none ? json(nullptr) : json(c.settlement)}, {"simple", c.averaging == RateAveraging::Simple}},
                        result);
        }
    }

    void coxIngersollRoss(ReferenceWriter& out) {
        const auto rate = ext::make_shared<SimpleQuote>(0.05);
        const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed()));
        const auto cir = ext::make_shared<CoxIngersollRoss>(0.05, 0.1, 0.1, 0.1);
        const auto extended = ext::make_shared<ExtendedCoxIngersollRoss>(curve, 0.1, 0.1, 0.1, 0.05);
        for (const auto& [name, model] : std::vector<std::pair<std::string, ext::shared_ptr<CoxIngersollRoss>>>{{"CIR", cir}, {"extended CIR", extended}}) {
            json values = json::array();
            for (const auto type : {Option::Call, Option::Put})
                for (const auto& [strike, t, s] : std::vector<std::tuple<Real, Time, Time>>{
                         {0.9, 1.0, 2.0}, {0.9, 0.0, 2.0}, {0.9, 1.0, 1.0}, {1.0, 1.0, 1.0}, {1.1, 1.0, 1.0}, {0.9, 0.0, 0.0}, {1e-3, 1.0, 5.0}, {2.0, 1.0, 5.0}}) {
                    try {
                        values.push_back(model->discountBondOption(type, strike, t, s));
                    } catch (const std::exception& e) {
                        values.push_back(e.what());
                    }
                }
            out.addCase(name + ", options", json::object(), {{"values", values}, {"message", message([&, model = model] { model->discountBondOption(Option::Call, 0.0, 1.0, 2.0); })}});
        }
        struct Flag : Observer {
            int count = 0;
            void update() override { ++count; }
        } flag, hullWhite;
        const auto hw = ext::make_shared<HullWhite>(curve);
        flag.registerWith(extended);
        hullWhite.registerWith(hw);
        const Real before = extended->discountBondOption(Option::Call, 0.9, 1.0, 2.0);
        rate->setValue(0.06);
        out.addCase("models and their curve", json::object(),
                    {{"extended CIR", flag.count}, {"Hull-White", hullWhite.count}, {"before", before},
                     {"after", extended->discountBondOption(Option::Call, 0.9, 1.0, 2.0)}});
    }
}

int main() {
    ReferenceWriter out("models/shortrate/shortrate_messages", QL_VERSION, "shortrate_messages_probe");
    Settings::instance().evaluationDate() = today;
    gsr(out);
    overnightSwapRate(out);
    markovFunctional(out);
    swaptionHelpers(out);
    coxIngersollRoss(out);
    out.write();
    return 0;
}
