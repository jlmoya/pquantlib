// probe: v143_markov_adjustments
//
// The smile pretreatments and adjustments of MarkovFunctional that the test of
// its outputs does not use, a calibration set that C++ has to fill up, forced
// arbitrage indices, new volatilities and a moved quote.
//
// Reference: migration-harness/references/v143/markov/adjustments.json

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/models/shortrate/onefactormodels/markovfunctional.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <nlohmann/json.hpp>

#include <iostream>

using namespace QuantLib;
using json = nlohmann::json;
using Settings_ = MarkovFunctional::ModelSettings;

namespace {

    json state(const MarkovFunctional& model) {
        json numeraire = json::array(), zerobond = json::array();
        for (Real t : {0.5, 1.0, 1.7, 2.4})
            for (Real y : {-3.0, -0.4, 0.0, 1.3, 5.0}) {
                numeraire.push_back(model.numeraire(t, y));
                zerobond.push_back(model.zerobond(t + 0.8, t, y));
            }
        json indices = json::array();
        for (const auto& i : model.arbitrageIndices())
            indices.push_back({i.first, i.second});
        const auto& o = model.modelOutputs();
        json expiries = json::array(), tenors = json::array();
        for (const auto& d : o.expiries_)
            expiries.push_back(d.serialNumber());
        for (const auto& p : o.tenors_)
            tenors.push_back({p.length(), int(p.units())});
        return {{"numeraire_date", model.numeraireDate().serialNumber()},
                {"numeraire_time", model.numeraireTime()},
                {"numeraire", numeraire},
                {"zerobond", zerobond},
                {"indices", indices},
                {"expiries", expiries},
                {"tenors", tenors},
                {"atm", o.atm_},
                {"annuity", o.annuity_},
                {"adjustment_factors", o.adjustmentFactors_},
                {"digitals_adjustment_factors", o.digitalsAdjustmentFactors_},
                {"model_zerorate", o.modelZerorate_},
                {"market_call", o.marketCallPremium_},
                {"model_call", o.modelCallPremium_},
                {"model_put", o.modelPutPremium_}};
    }

}

int main() {
    const Date today(14, November, 2012);
    Settings::instance().evaluationDate() = today;
    const auto rate = ext::make_shared<SimpleQuote>(0.03);
    const auto vol = ext::make_shared<SimpleQuote>(0.20);
    const Handle<YieldTermStructure> yts(
        ext::make_shared<FlatForward>(0, TARGET(), Handle<Quote>(rate), Actual365Fixed()));
    const Handle<SwaptionVolatilityStructure> swaptionVol(ext::make_shared<ConstantSwaptionVolatility>(
        0, TARGET(), ModifiedFollowing, Handle<Quote>(vol), Actual365Fixed()));
    const Handle<OptionletVolatilityStructure> capletVol(ext::make_shared<ConstantOptionletVolatility>(
        0, TARGET(), ModifiedFollowing, Handle<Quote>(vol), Actual365Fixed()));
    const std::vector<Date> expiries = {TARGET().advance(today, 1 * Years), TARGET().advance(today, 2 * Years)};
    const std::vector<Date> steps = {expiries[0]};
    const std::vector<Real> vols = {1.0, 1.1};

    json out = json::array();
    for (int adjustments : {Settings_::SabrSmile | Settings_::SmileExponentialExtrapolation,
                            Settings_::KahaleSmile | Settings_::SmileExponentialExtrapolation | Settings_::AdjustDigitals,
                            Settings_::KahaleSmile | Settings_::SmileExponentialExtrapolation | Settings_::AdjustYts,
                            Settings_::KahaleInterpolation | Settings_::AdjustDigitals | Settings_::AdjustYts,
                            Settings_::KahaleSmile | Settings_::SmileDeleteArbitragePoints,
                            int(Settings_::AdjustNone)})
        for (bool caplet : {false, true}) {
            rate->setValue(0.03);
            vol->setValue(0.20);
            // On other grids C++ finds the core of an interpolated flat smile by rounding.
            const bool interpolates =
                (adjustments & (Settings_::KahaleInterpolation | Settings_::SmileDeleteArbitragePoints)) != 0;
            const std::vector<Real> money = interpolates ? std::vector<Real>{0.8, 1.0, 1.2} :
                                                           std::vector<Real>{0.5, 0.75, 1.0, 1.25, 1.5};
            const auto settings = Settings_()
                                      .withYGridPoints(24)
                                      .withYStdDevs(5.0)
                                      .withGaussHermitePoints(16)
                                      .withMarketRateAccuracy(1e-12)
                                      .withAdjustments(adjustments)
                                      .withSmileMoneynessCheckpoints(money);
            ext::shared_ptr<MarkovFunctional> model;
            if (caplet)
                model = ext::make_shared<MarkovFunctional>(yts, 0.01, steps, vols, capletVol, expiries,
                                                           ext::make_shared<Euribor>(6 * Months), settings);
            else
                model = ext::make_shared<MarkovFunctional>(
                    yts, 0.01, steps, vols, swaptionVol, expiries, std::vector<Period>{3 * Years, 2 * Years},
                    ext::make_shared<EuriborSwapIsdaFixA>(1 * Years), settings);
            json c = {{"adjustments", adjustments}, {"caplet", caplet}, {"money", money}};
            c["initial"] = state(*model);
            model->setParams(Array({1.0, 1.3}));
            c["new_volatilities"] = state(*model);
            if ((adjustments & (Settings_::KahaleSmile | Settings_::KahaleInterpolation)) != 0) {
                const std::pair<Size, Size> core(interpolates ? 1 : 2, interpolates ? 2 : 4);
                model->forceArbitrageIndices({core});
                c["core"] = {core.first, core.second};
                c["forced"] = state(*model);
                model->forceArbitrageIndices({});
            }
            rate->setValue(0.04);
            vol->setValue(0.25);
            c["moved_quotes"] = state(*model);
            out.push_back(c);
        }
    std::cout << out.dump(1) << std::endl;
    return 0;
}
