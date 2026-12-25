// migration-harness/cpp/probes/credit/synthetic_cdo_probe.cpp
// SyntheticCDO with the midpoint engine and the Gaussian LHP loss model: prices and basket statistics while the
// quotes of the model change, and the implied correlation.

#include <ql/version.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/experimental/credit/basket.hpp>
#include <ql/experimental/credit/gaussianlhplossmodel.hpp>
#include <ql/experimental/credit/midpointcdoengine.hpp>
#include <ql/experimental/credit/syntheticcdo.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

const Date inception(15, June, 2010);
const std::vector<Real> notionals{100.0, 150.0, 80.0, 120.0, 50.0};
const std::vector<Real> hazardRates{0.01, 0.02, 0.015, 0.005, 0.03};
const std::vector<Real> recoveries{0.4, 0.3, 0.5, 0.4, 0.25};

struct Setup {
    Handle<YieldTermStructure> curve;
    ext::shared_ptr<Basket> basket;
    ext::shared_ptr<SyntheticCDO> cdo;

    Setup(Protection::Side side, Real attachment, Real detachment, Real upfront, Real running,
          const ext::optional<Real>& notional)
    : curve(ext::make_shared<FlatForward>(inception, 0.03, Actual365Fixed())) {
        const auto pool = ext::make_shared<Pool>();
        std::vector<std::string> names;
        for (Size i = 0; i < notionals.size(); ++i) {
            const Handle<DefaultProbabilityTermStructure> defaults(
                ext::make_shared<FlatHazardRate>(inception, hazardRates[i], Actual365Fixed()));
            names.push_back("issuer-" + std::to_string(i));
            const NorthAmericaCorpDefaultKey curveKey(EURCurrency(), SeniorSec, Period(0, Weeks), 10.0);
            pool->add(names.back(), Issuer({{curveKey, defaults}}),
                      NorthAmericaCorpDefaultKey(EURCurrency(), SeniorSec, Period(), 1.0));
        }
        basket = ext::make_shared<Basket>(inception, names, notionals, pool, attachment, detachment);
        const Schedule schedule =
            MakeSchedule().from(inception).to(Date(15, June, 2015)).withTenor(3 * Months).withCalendar(TARGET());
        cdo = ext::make_shared<SyntheticCDO>(basket, side, schedule, upfront, running, Actual360(), Following,
                                             notional);
        cdo->setPricingEngine(ext::make_shared<MidPointCDOEngine>(curve));
    }
};

json prices(const Setup& s) {
    return json{{"npv", s.cdo->NPV()},
                {"premium", s.cdo->premiumValue()},
                {"protection", s.cdo->protectionValue()},
                {"fair_premium", s.cdo->fairPremium()},
                {"fair_upfront", s.cdo->fairUpfrontPremium()},
                {"leverage", s.cdo->leverageFactor()},
                {"tranche_losses", s.cdo->expectedTrancheLoss()}};
}

void quotes(ReferenceWriter& out) {
    const auto first = ext::make_shared<SimpleQuote>(0.2);
    const auto second = ext::make_shared<SimpleQuote>(0.35);
    RelinkableHandle<Quote> correlation(first);
    std::vector<ext::shared_ptr<RecoveryRateQuote>> recoveryQuotes;
    std::vector<Handle<RecoveryRateQuote>> recoveryHandles;
    for (Real r : recoveries) {
        recoveryQuotes.push_back(ext::make_shared<RecoveryRateQuote>(r));
        recoveryHandles.emplace_back(recoveryQuotes.back());
    }
    const Setup s(Protection::Seller, 0.03, 0.12, 0.0, 0.05, ext::nullopt);
    s.basket->setLossModel(ext::make_shared<GaussianLHPLossModel>(correlation, recoveryHandles));

    const Date date(15, June, 2013);
    const auto add = [&](const std::string& name) {
        json expected = prices(s);
        expected["over_loss"] = s.basket->probOverLoss(date, 0.3);
        expected["percentile"] = s.basket->percentile(date, 0.97);
        expected["shortfall"] = s.basket->expectedShortfall(date, 0.9);
        expected["recovery"] = s.basket->recoveryRate(date, 1);
        out.addCase("quotes/" + name, json::object(), expected);
    };
    add("0_start");
    first->setValue(0.5);
    add("1_correlation_changed");
    correlation.linkTo(second);
    add("2_correlation_relinked");
    second->setValue(0.05);
    add("3_new_correlation_changed");
    recoveryQuotes[1]->setValue(0.6);
    add("4_recovery_changed");
}

struct Implied {
    std::string name;
    Protection::Side side;
    Real attachment, detachment, upfront, running;
    ext::optional<Real> notional;
    Date evaluationDate;
    Rate discountRate;
    Real target, accuracy;
};

void impliedCorrelation(ReferenceWriter& out) {
    const Date later(1, March, 2012);
    const auto none = ext::nullopt;
    const Real defaultAccuracy = 1.0e-3;
    for (const Implied& c : std::vector<Implied>{
             {"equity", Protection::Seller, 0.0, 0.03, 0.0, 0.25, none, inception, 0.03, 0.0, defaultAccuracy},
             {"equity_accurate", Protection::Seller, 0.0, 0.03, 0.0, 0.25, none, inception, 0.03, 0.0, 1.0e-10},
             {"equity_buyer", Protection::Buyer, 0.0, 0.03, 0.0, 0.25, none, inception, 0.03, 0.0, 1.0e-10},
             {"equity_upfront", Protection::Seller, 0.0, 0.03, 0.4, 0.05, none, inception, 0.03, 0.0, 1.0e-10},
             {"equity_target", Protection::Seller, 0.0, 0.03, 0.0, 0.25, none, inception, 0.03, 5.0, 1.0e-10},
             {"equity_other_curve", Protection::Seller, 0.0, 0.03, 0.0, 0.25, none, inception, 0.08, 0.0, 1.0e-10},
             {"equity_levered", Protection::Seller, 0.0, 0.03, 0.0, 0.25, Real(16.5), inception, 0.03, 0.0, 1.0e-10},
             {"equity_later", Protection::Seller, 0.0, 0.03, 0.0, 0.25, none, later, 0.03, 0.0, 1.0e-10},
             {"mezzanine_target", Protection::Seller, 0.03, 0.07, 0.0, 0.08, none, inception, 0.03, 1.0, 1.0e-10},
             {"mezzanine_no_root", Protection::Seller, 0.03, 0.07, 0.0, 0.08, none, inception, 0.03, 0.0, 1.0e-10},
             {"senior", Protection::Seller, 0.12, 0.22, 0.0, 0.01, none, inception, 0.03, 0.0, defaultAccuracy},
             {"senior_accurate", Protection::Seller, 0.12, 0.22, 0.0, 0.01, none, inception, 0.03, 0.0, 1.0e-10},
             {"super_senior", Protection::Seller, 0.22, 0.6, 0.0, 0.001, none, inception, 0.03, 0.0, 1.0e-10},
             {"whole_basket", Protection::Seller, 0.0, 1.0, 0.0, 0.01, none, inception, 0.03, 0.0, 1.0e-10}}) {
        Settings::instance().evaluationDate() = c.evaluationDate;
        const Setup s(c.side, c.attachment, c.detachment, c.upfront, c.running, c.notional);
        const Handle<YieldTermStructure> curve(
            ext::make_shared<FlatForward>(inception, c.discountRate, Actual365Fixed()));
        json expected{{"error", ""}};
        try {
            expected["correlation"] = c.accuracy != defaultAccuracy ?
                                          s.cdo->implicitCorrelation(recoveries, curve, c.target, c.accuracy) :
                                          s.cdo->implicitCorrelation(recoveries, curve);
        } catch (const std::exception& e) {
            expected["error"] = e.what();
        }
        // the basket keeps the model that was used to solve
        expected["prices"] = prices(s);
        json inputs{{"buyer", c.side == Protection::Buyer},
                    {"attachment", c.attachment},
                    {"detachment", c.detachment},
                    {"upfront", c.upfront},
                    {"running", c.running},
                    {"evaluation_date", c.evaluationDate.serialNumber()},
                    {"discount_rate", c.discountRate},
                    {"target", c.target},
                    {"accuracy", c.accuracy}};
        inputs["notional"] = c.notional ? json(*c.notional) : json(nullptr);
        out.addCase("implied/" + c.name, inputs, expected);
    }
}

int main() {
    ReferenceWriter out("credit/synthetic_cdo", QL_VERSION, "synthetic_cdo_probe");
    Settings::instance().evaluationDate() = inception;
    quotes(out);
    impliedCorrelation(out);
    out.write();
    return 0;
}
