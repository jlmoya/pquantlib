// migration-harness/cpp/probes/v143_credit_basket/probe.cpp
//
// A credit basket with default events: what is left of it at several evaluation dates, and the statistics of the
// default loss models. Each case is run twice: with a new basket and model, and with objects that have been used at
// the earlier evaluation dates as well (a model keeps what it has read from a basket until it gets another one).

#include <ql/currencies/america.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/experimental/credit/basecorrelationlossmodel.hpp>
#include <ql/experimental/credit/basecorrelationstructure.hpp>
#include <ql/experimental/credit/basket.hpp>
#include <ql/experimental/credit/binomiallossmodel.hpp>
#include <ql/experimental/credit/constantlosslatentmodel.hpp>
#include <ql/experimental/credit/gaussianlhplossmodel.hpp>
#include <ql/experimental/credit/homogeneouspooldef.hpp>
#include <ql/experimental/credit/inhomogeneouspooldef.hpp>
#include <ql/experimental/credit/midpointcdoengine.hpp>
#include <ql/experimental/credit/randomdefaultlatentmodel.hpp>
#include <ql/experimental/credit/recursivelossmodel.hpp>
#include <ql/experimental/credit/saddlepointlossmodel.hpp>
#include <ql/experimental/credit/syntheticcdo.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <cmath>
#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using namespace QuantLib;
using json = nlohmann::json;

namespace {

const Date inception(15, June, 2010);
const Date horizon(15, June, 2015);
const std::vector<Real> notionals{100.0, 150.0, 80.0, 120.0, 50.0};
const std::vector<Real> hazardRates{0.03, 0.06, 0.045, 0.015, 0.09};
const std::vector<Real> recoveries{0.4, 0.3, 0.5, 0.4, 0.25};

template <class F>
json attempt(const F& f) {
    try {
        return json(f());
    } catch (std::exception& e) {
        return json{{"error", e.what()}};
    }
}

DefaultEventSet events(Size i) {
    DefaultEventSet set;
    const auto add = [&](const ext::shared_ptr<DefaultEvent>& e) { set.insert(e); };
    switch (i) {
      case 0: // far in the future
        add(ext::make_shared<DefaultEvent>(Date(16, May, 2016), DefaultType(AtomicDefault::Restructuring,
                                                                           Restructuring::CR),
                                           EURCurrency(), SeniorSec, Date(15, June, 2016), 0.35));
        break;
      case 1: // settled
        add(ext::make_shared<BankruptcyEvent>(Date(20, December, 2010), EURCurrency(), SeniorSec,
                                              Date(20, January, 2011), 0.25));
        break;
      case 2: // another currency, and one that is too small for the contract
        add(ext::make_shared<BankruptcyEvent>(Date(20, July, 2010), USDCurrency(), SeniorSec,
                                              Date(20, August, 2010), 0.25));
        add(ext::make_shared<FailureToPayEvent>(Date(20, August, 2010), EURCurrency(), SeniorSec, 5.0,
                                                Date(20, September, 2010), 0.25));
        break;
      case 3: // not settled, and within the grace period of the contract at first
        add(ext::make_shared<FailureToPayEvent>(Date(10, March, 2011), EURCurrency(), SeniorSec, 100.0, Date(), 0.4));
        break;
      default: // before the basket was set up
        add(ext::make_shared<BankruptcyEvent>(Date(1, June, 2010), EURCurrency(), SeniorSec, Date(1, July, 2010),
                                              0.1));
    }
    return set;
}

ext::shared_ptr<Basket> makeBasket(Real attachment, Real detachment) {
    const auto pool = ext::make_shared<Pool>();
    std::vector<std::string> names;
    for (Size i = 0; i < notionals.size(); ++i) {
        names.push_back("issuer-" + std::to_string(i));
        const NorthAmericaCorpDefaultKey key(EURCurrency(), SeniorSec, Period(30, Days), 10.0);
        const Handle<DefaultProbabilityTermStructure> curve(
            ext::make_shared<FlatHazardRate>(inception, hazardRates[i], Actual365Fixed()));
        pool->add(names.back(), Issuer({{key, curve}}, events(i)), key);
    }
    return ext::make_shared<Basket>(inception, names, notionals, pool, attachment, detachment);
}

json inspect(const ext::shared_ptr<Basket>& b) {
    json out;
    out["settled_loss"] = b->settledLoss();
    out["cumulated_loss"] = b->cumulatedLoss();
    out["remaining_notional"] = b->remainingNotional();
    out["remaining_notionals"] = b->remainingNotionals();
    out["remaining_names"] = b->remainingNames();
    out["live_list"] = b->liveList();
    out["remaining_size"] = b->remainingSize();
    out["remaining_keys"] = b->remainingDefaultKeys().size();
    out["remaining_attachment"] = b->remainingAttachmentAmount();
    out["remaining_detachment"] = b->remainingDetachmentAmount();
    out["remaining_probabilities"] = b->remainingProbabilities(horizon);
    out["probabilities"] = b->probabilities(horizon);
    out["remaining_tranche"] = attempt([&] { return b->remainingTrancheNotional(); });
    json dated = json::array();
    for (const Date& d : {Date(14, June, 2010), inception, Date(31, January, 2011), Date(1, July, 2011),
                          Date(1, July, 2016)}) {
        dated.push_back({{"date", d.serialNumber()},
                         {"settled_loss", attempt([&] { return b->settledLoss(d); })},
                         {"cumulated_loss", attempt([&] { return b->cumulatedLoss(d); })},
                         {"remaining_notional", attempt([&] { return b->remainingNotional(d); })},
                         {"remaining_notionals", attempt([&] { return b->remainingNotionals(d); })},
                         {"remaining_names", attempt([&] { return b->remainingNames(d); })},
                         {"live_list", attempt([&] { return b->liveList(d); })},
                         {"remaining_size", attempt([&] { return b->remainingSize(d); })},
                         {"remaining_attachment", attempt([&] { return b->remainingAttachmentAmount(d); })},
                         {"remaining_detachment", attempt([&] { return b->remainingDetachmentAmount(d); })},
                         {"remaining_probabilities", attempt([&] { return b->remainingProbabilities(d); })}});
    }
    out["dated"] = dated;
    return out;
}

json statistics(const ext::shared_ptr<Basket>& b, const Date& horizon) {
    json out;
    out["remaining_tranche"] = attempt([&] { return b->remainingTrancheNotional(); });
    out["remaining_tranche_at"] = attempt([&] { return b->remainingTrancheNotional(horizon); });
    out["loss"] = attempt([&] { return b->expectedTrancheLoss(horizon); });
    for (Real x : {0.2, 0.8})
        out["over_loss"].push_back(attempt([&] { return b->probOverLoss(horizon, x); }));
    // at both ends of a discrete distribution the shortfall steps out of the map
    for (Real p : {0.92, 0.96}) {
        out["percentile"].push_back(attempt([&] { return b->percentile(horizon, p); }));
        out["shortfall"].push_back(attempt([&] { return b->expectedShortfall(horizon, p); }));
    }
    out["recovery"] = attempt([&] { return b->recoveryRate(horizon, 1); });
    for (Size n : {1, 2, 3}) {
        out["at_least"].push_back(attempt([&] { return b->probAtLeastNEvents(n, horizon); }));
        out["nth"].push_back(attempt([&] { return b->probsBeingNthEvent(n, horizon); }));
    }
    out["correlation"] = attempt([&] { return b->defaultCorrelation(horizon, 0, 2); });
    return out;
}

typedef BaseCorrelationTermStructure<BilinearInterpolation> Surface;

Handle<Surface> makeSurface() {
    std::vector<std::vector<Handle<Quote>>> quotes;
    for (const auto& row : std::vector<std::vector<Real>>{{0.20, 0.30, 0.45}, {0.25, 0.35, 0.50}, {0.30, 0.40, 0.55}}) {
        quotes.emplace_back();
        for (Real x : row)
            quotes.back().emplace_back(ext::make_shared<SimpleQuote>(x));
    }
    const auto surface = ext::make_shared<Surface>(0, TARGET(), Following,
                                                   std::vector<Period>{1 * Years, 3 * Years, 6 * Years},
                                                   std::vector<Real>{0.03, 0.10, 0.60}, quotes, Actual365Fixed());
    return Handle<Surface>(surface);
}

typedef std::function<ext::shared_ptr<DefaultLossModel>()> Factory;

std::vector<std::pair<std::string, Factory>> models() {
    const auto latent = [] {
        std::vector<std::vector<Real>> weights;
        for (Real w : {0.5, 0.4, 0.6, 0.3, 0.55})
            weights.push_back({w});
        return ext::make_shared<GaussianConstantLossLM>(weights, recoveries,
                                                        LatentModelIntegrationType::GaussianQuadrature,
                                                        GaussianCopulaPolicy::initTraits());
    };
    return {
        {"lhp", [] { return ext::make_shared<GaussianLHPLossModel>(0.25, recoveries); }},
        {"binomial", [=] { return ext::make_shared<GaussianBinomialLossModel>(latent()); }},
        {"recursive", [=] { return ext::make_shared<RecursiveGaussLossModel>(latent(), 1); }},
        {"saddlepoint", [=] { return ext::make_shared<SaddlePointLossModel<GaussianCopulaPolicy>>(latent()); }},
        {"homogeneous", [=] { return ext::make_shared<HomogGaussPoolLossModel>(latent(), 20); }},
        {"inhomogeneous", [=] { return ext::make_shared<IHGaussPoolLossModel>(latent(), 20); }},
        {"random", [=] { return ext::make_shared<GaussianRandomDefaultLM>(latent(), 400); }},
        {"base_correlation",
         [] {
             return ext::make_shared<GaussianLHPFlatBCLM>(makeSurface(), recoveries,
                                                          GaussianCopulaPolicy::initTraits());
         }},
        {"constant_loss",
         [] {
             std::vector<std::vector<Real>> weights;
             for (Real w : {0.5, 0.4, 0.6, 0.3, 0.55})
                 weights.push_back({w});
             return ext::make_shared<ConstantLossModel<GaussianCopulaPolicy>>(
                 weights, recoveries, LatentModelIntegrationType::GaussianQuadrature,
                 GaussianCopulaPolicy::initTraits());
         }},
    };
}

}

int main() {
    const std::vector<Date> dates{inception, Date(21, December, 2010), Date(21, March, 2011), Date(20, June, 2011)};
    const std::vector<std::pair<Real, Real>> tranches{{0.0, 0.2}, {0.05, 0.4}, {0.3, 1.0}};
    json out;
    out["horizon"] = horizon.serialNumber();
    json& baskets = out["baskets"] = json::array();
    json& stats = out["statistics"] = json::array();

    for (const auto& t : tranches) {
        Settings::instance().evaluationDate() = dates.front();
        const auto used = makeBasket(t.first, t.second);
        for (const Date& today : dates) {
            Settings::instance().evaluationDate() = today;
            baskets.push_back({{"attachment", t.first},
                               {"detachment", t.second},
                               {"today", today.serialNumber()},
                               {"new", inspect(makeBasket(t.first, t.second))},
                               {"used", inspect(used)}});
        }
        for (const auto& m : models()) {
            Settings::instance().evaluationDate() = dates.front();
            const auto usedToo = makeBasket(t.first, t.second);
            usedToo->setLossModel(m.second());
            for (const Date& today : dates) {
                Settings::instance().evaluationDate() = today;
                // these two read beyond the notionals once a name has gone
                if (today > dates[0] && (m.first == "homogeneous" || m.first == "inhomogeneous"))
                    continue;
                const auto fresh = makeBasket(t.first, t.second);
                fresh->setLossModel(m.second());
                // no name may default between today and the date of the statistics, for the same reason
                const Date d = today == dates[0] ? Date(1, December, 2010) : horizon;
                // and these two do so if they are used again after a default
                const bool again = today == dates[0] || (m.first != "recursive" && m.first != "saddlepoint");
                stats.push_back({{"model", m.first},
                                 {"attachment", t.first},
                                 {"detachment", t.second},
                                 {"today", today.serialNumber()},
                                 {"date", d.serialNumber()},
                                 {"new", statistics(fresh, d)},
                                 {"used", again ? statistics(usedToo, d) : json()}});
            }
        }
    }

    for (const auto& a : std::vector<std::pair<Real, Real>>{
             {0.25, 0.4}, {0.0, 0.0}, {1.0, 0.4}, {1.5, 0.4}, {-0.1, 0.4}, {0.25, 1.0}, {0.25, 1.5}, {0.25, -0.1}})
        out["lhp"].push_back({{"correlation", a.first},
                              {"recovery", a.second},
                              {"built", attempt([&] {
                                   GaussianLHPLossModel(a.first, std::vector<Real>(5, a.second));
                                   return true;
                               })}});

    // the failure to pay counts when its grace period is over
    const FailureToPayEvent failure(Date(10, March, 2011), EURCurrency(), SeniorSec, 100.0, Date(), 0.4);
    for (Integer n : {0, 29, 30, 31}) {
        Settings::instance().evaluationDate() = failure.date() + n;
        out["grace"].push_back(
            {{"days", n}, {"matches", failure.matchesEventType(ext::make_shared<FailureToPay>(30 * Days, 10.0))}});
    }

    // a curve that starts between the end of the accrual and the payment, an odd number of days off
    for (const Date& today : {Date(18, December, 2010), Date(19, December, 2010)}) {
        Settings::instance().evaluationDate() = today;
        const auto basket = makeBasket(0.05, 0.4);
        basket->setLossModel(ext::make_shared<GaussianLHPLossModel>(0.25, recoveries));
        const Schedule schedule(Date(20, June, 2010), Date(18, December, 2010), 3 * Months, TARGET(), Unadjusted,
                                Unadjusted, DateGeneration::Backward, false);
        SyntheticCDO cdo(basket, Protection::Seller, schedule, 0.02, 0.05, Actual360(), Following);
        cdo.setPricingEngine(ext::make_shared<MidPointCDOEngine>(
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()))));
        out["gap"].push_back({{"today", today.serialNumber()},
                              {"npv", cdo.NPV()},
                              {"premium", cdo.premiumValue()},
                              {"protection", cdo.protectionValue()},
                              {"losses", cdo.expectedTrancheLoss()}});
    }

    // before the inception
    Settings::instance().evaluationDate() = inception - 1;
    out["early"] = attempt([] { return makeBasket(0.0, 1.0)->remainingNotional(); });
    std::cout << out.dump(1) << std::endl;
    return 0;
}
