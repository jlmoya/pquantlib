// migration-harness/cpp/probes/models/shortrate/onefactormodels/markov_functional_outputs_probe.cpp
//
// The model outputs of MarkovFunctional: market and model premiums by expiry and strike, for a model calibrated to
// swaptions and one calibrated to caplets, with each way to extrapolate the payoff.

#include <ql/version.hpp>
#include "../../../common.hpp"

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/models/shortrate/onefactormodels/markovfunctional.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <string>
#include <vector>

using namespace jqml_harness;
using namespace QuantLib;

int main() {
    ReferenceWriter out("models/shortrate/onefactormodels/markov_functional_outputs", QL_VERSION,
                        "markov_functional_outputs_probe");
    const Date today(14, November, 2012);
    Settings::instance().evaluationDate() = today;

    const Handle<YieldTermStructure> yts(ext::make_shared<FlatForward>(0, TARGET(), 0.03, Actual365Fixed()));
    const Handle<SwaptionVolatilityStructure> swaptionVts(ext::make_shared<ConstantSwaptionVolatility>(
        0, TARGET(), ModifiedFollowing, 0.20, Actual365Fixed()));
    const Handle<OptionletVolatilityStructure> optionletVts(ext::make_shared<ConstantOptionletVolatility>(
        0, TARGET(), ModifiedFollowing, 0.20, Actual365Fixed()));

    const std::vector<Date> expiries = {TARGET().advance(today, 1 * Years), TARGET().advance(today, 2 * Years)};
    const std::vector<int> adjustments = {
        MarkovFunctional::ModelSettings::KahaleSmile | MarkovFunctional::ModelSettings::SmileExponentialExtrapolation,
        MarkovFunctional::ModelSettings::ExtrapolatePayoffFlat,
        MarkovFunctional::ModelSettings::NoPayoffExtrapolation};

    for (int adjustment : adjustments) {
        for (bool caplet : {false, true}) {
            const auto settings = MarkovFunctional::ModelSettings()
                                      .withYGridPoints(32)
                                      .withYStdDevs(4.0)
                                      .withGaussHermitePoints(16)
                                      .withMarketRateAccuracy(1e-10)
                                      .withAdjustments(adjustment)
                                      .withSmileMoneynessCheckpoints({0.8, 1.0, 1.2});
            ext::shared_ptr<MarkovFunctional> model;
            if (caplet)
                model = ext::make_shared<MarkovFunctional>(yts, 0.01, std::vector<Date>(), std::vector<Real>{1.0},
                                                           optionletVts, expiries,
                                                           ext::make_shared<Euribor>(6 * Months), settings);
            else
                model = ext::make_shared<MarkovFunctional>(
                    yts, 0.01, std::vector<Date>(), std::vector<Real>{1.0}, swaptionVts, expiries,
                    std::vector<Period>{3 * Years, 2 * Years}, ext::make_shared<EuriborSwapIsdaFixA>(1 * Years),
                    settings);
            const auto& o = model->modelOutputs();
            const std::string name = (caplet ? "caplet_" : "swaption_") + std::to_string(adjustment);
            for (Size i = 0; i < o.expiries_.size(); ++i)
                out.addCase(name + "_" + std::to_string(i),
                            json{{"caplet", caplet}, {"adjustments", adjustment}, {"expiry", i}},
                            json{{"count", o.expiries_.size()},
                                 {"atm", o.atm_[i]},
                                 {"annuity", o.annuity_[i]},
                                 {"marketZerorate", o.marketZerorate_[i]},
                                 {"modelZerorate", o.modelZerorate_[i]},
                                 {"strikes", o.smileStrikes_[i]},
                                 {"marketRawCall", o.marketRawCallPremium_[i]},
                                 {"marketRawPut", o.marketRawPutPremium_[i]},
                                 {"marketCall", o.marketCallPremium_[i]},
                                 {"marketPut", o.marketPutPremium_[i]},
                                 {"modelCall", o.modelCallPremium_[i]},
                                 {"modelPut", o.modelPutPremium_[i]},
                                 {"vega", o.marketVega_[i]}});
        }
    }
    out.write();
    return 0;
}
