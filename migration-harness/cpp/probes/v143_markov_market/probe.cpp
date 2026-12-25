// probe: v143_markov_market
//
// The curve and the SABR smiles that MarkovFunctional takes from the market
// data of markov_functional_calibration_probe: the port has no swaption cube
// calibrated to the at-the-money volatilities, so its test starts from these.
//
// Reference: migration-harness/references/v143/markov/market.json

#define main markov_functional_calibration_main
#include "../java/models/shortrate/onefactormodels/markov_functional_calibration_probe.cpp"
#undef main

#include <ql/termstructures/volatility/sabrsmilesection.hpp>

#include <iostream>

int main() {
    Settings::instance().evaluationDate() = Date(14, November, 2012);
    const Handle<YieldTermStructure> yts = md0Yts();
    const Handle<SwaptionVolatilityStructure> vts = md0SwaptionVts();

    json dates = json::array(), discounts = json::array();
    const auto curve = ext::dynamic_pointer_cast<PiecewiseYieldCurve<Discount, LogLinear>>(yts.currentLink());
    for (const auto& node : curve->nodes()) {
        dates.push_back(node.first.serialNumber());
        discounts.push_back(node.second);
    }

    std::vector<Date> steps;
    for (Integer i = 1; i <= 4; ++i)
        steps.push_back(TARGET().advance(Date(14, November, 2012), i * Years));
    const MarkovFunctional model(yts, 0.01, steps, std::vector<Real>(5, 1.0), vts, expiriesCalBasket1(),
                                 tenorsCalBasket1(), ext::make_shared<EuriborSwapIsdaFixA>(1 * Years));
    const auto& o = model.modelOutputs();
    json smiles = json::array();
    for (Size i = 0; i < o.expiries_.size(); ++i) {
        const auto s = ext::dynamic_pointer_cast<SabrSmileSection>(
            vts->smileSection(o.expiries_[i], o.tenors_[i], true));
        smiles.push_back({{"expiry", o.expiries_[i].serialNumber()},
                          {"tenor", {o.tenors_[i].length(), int(o.tenors_[i].units())}},
                          {"time", s->exerciseTime()},
                          {"forward", s->atmLevel()},
                          {"parameters", {s->alpha(), s->beta(), s->nu(), s->rho()}}});
    }
    std::cout << json{{"dates", dates}, {"discounts", discounts}, {"smiles", smiles}}.dump(1) << std::endl;
    return 0;
}
