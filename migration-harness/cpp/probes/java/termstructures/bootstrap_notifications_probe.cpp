// migration-harness/cpp/probes/java/termstructures/bootstrap_notifications_probe.cpp
// How often a bootstrapped curve and the curves of a MultiCurve notify: they observe what the helpers and the member
// curves observe, not the helpers and the member curves themselves.

#include <ql/version.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/math/interpolations/convexmonotoneinterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/defaultprobabilityhelpers.hpp>
#include <ql/termstructures/credit/piecewisedefaultcurve.hpp>
#include <ql/termstructures/globalbootstrap.hpp>
#include <ql/termstructures/inflation/inflationhelpers.hpp>
#include <ql/termstructures/inflation/piecewisezeroinflationcurve.hpp>
#include <ql/termstructures/localbootstrap.hpp>
#include <ql/termstructures/multicurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/oisratehelper.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/termstructures/yield/zerospreadedtermstructure.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    using GlobalCurve = PiecewiseYieldCurve<Discount, LogLinear, GlobalBootstrap>;
    static_assert(sizeof(GlobalCurve) > 0, "the curve has to be complete before its bootstrap");
    using Rates = std::vector<ext::shared_ptr<RateHelper>>;
    using Changes = std::vector<std::pair<std::string, std::function<void()>>>;

    const Date today(16, September, 2015);

    class Counter : public Observer {
      public:
        int count = 0;
        void update() override { ++count; }
    };

    ext::shared_ptr<SimpleQuote> quote(Real x) { return ext::make_shared<SimpleQuote>(x); }

    void move(const ext::shared_ptr<SimpleQuote>& q) { q->setValue(q->value() * 1.01); }

    // for each change: the notifications of a curve that was used before it, and of one that forwards all of them
    template <class Curve>
    json notified(const ext::shared_ptr<Curve>& curve, const std::function<void()>& use, const Changes& changes) {
        json result = json::object();
        for (const auto& [name, change] : changes) {
            json counts = json::array();
            for (const bool all : {false, true}) {
                Settings::instance().evaluationDate() = today;
                if (all)
                    curve->alwaysForwardNotifications();
                else
                    curve->forwardFirstNotificationOnly();
                use();
                Counter counter;
                counter.registerWith(curve);
                change();
                counts.push_back(counter.count);
            }
            result[name] = counts;
        }
        return result;
    }

    struct Market {
        ext::shared_ptr<SimpleQuote> deposit = quote(0.01), first = quote(0.02), second = quote(0.025), extra = quote(0.03),
                                     rate = quote(0.015);
        Handle<YieldTermStructure> discount{ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed())};
        ext::shared_ptr<IborIndex> index = ext::make_shared<Euribor6M>();

        ext::shared_ptr<RateHelper> swap(const ext::shared_ptr<SimpleQuote>& q, Integer years) const {
            return ext::make_shared<SwapRateHelper>(Handle<Quote>(q), years * Years, TARGET(), Annual, Unadjusted,
                                                    Thirty360(Thirty360::BondBasis), index, Handle<Quote>(), 0 * Days,
                                                    discount);
        }
        Rates helpers() const {
            return {ext::make_shared<DepositRateHelper>(Handle<Quote>(deposit), index), swap(first, 2), swap(second, 5)};
        }
        Changes changes(const ext::shared_ptr<RateHelper>& helper) const {
            return {{"deposit", [this] { move(deposit); }},
                    {"swap", [this] { move(second); }},
                    {"additional helper", [this] { move(extra); }},
                    {"discount", [this] { move(rate); }},
                    {"fixing", [this] { index->addFixing(Date(9, September, 2015), 0.01, true); }},
                    {"evaluation date", [] { Settings::instance().evaluationDate() = today + 1; }},
                    {"helper updates", [helper] { helper->update(); }},
                    {"helper notifies", [helper] { helper->notifyObservers(); }}};
        }
    };
}

int main() {
    ReferenceWriter out("java/termstructures/bootstrap/notifications", QL_VERSION, "bootstrap_notifications_probe");
    Settings::instance().evaluationDate() = today;
    const Date end(16, September, 2019);
    {
        const Market market;
        const Rates helpers = market.helpers();
        const auto curve = ext::make_shared<PiecewiseYieldCurve<Discount, LogLinear>>(today, helpers, Actual365Fixed());
        out.addCase("iterative", json::object(), notified(curve, [&] { curve->discount(end); }, market.changes(helpers[2])));
    }
    {
        const Market market;
        const Rates helpers = market.helpers();
        const auto curve = ext::make_shared<PiecewiseYieldCurve<Discount, LogLinear>>(0, TARGET(), helpers, Actual365Fixed());
        out.addCase("iterative, moving", json::object(),
                    notified(curve, [&] { curve->discount(end); }, market.changes(helpers[2])));
    }
    {
        const Market market;
        const Rates helpers = market.helpers();
        const auto curve = ext::make_shared<PiecewiseYieldCurve<ForwardRate, ConvexMonotone, LocalBootstrap>>(
            today, helpers, Actual365Fixed());
        out.addCase("local", json::object(), notified(curve, [&] { curve->discount(end); }, market.changes(helpers[2])));
    }
    {
        const Market market;
        const Rates helpers = market.helpers();
        const auto curve = ext::make_shared<GlobalCurve>(
            today, helpers, Actual365Fixed(), LogLinear(),
            GlobalCurve::bootstrap_type({market.swap(market.extra, 3)}, nullptr, std::function<Array()>(), 1.0e-10));
        out.addCase("global", json::object(), notified(curve, [&] { curve->discount(end); }, market.changes(helpers[2])));
    }
    {
        const auto first = quote(0.01), second = quote(0.015), rate = quote(0.02);
        const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed()));
        std::vector<ext::shared_ptr<DefaultProbabilityHelper>> helpers;
        for (const auto& [q, years] : {std::make_pair(first, 2), std::make_pair(second, 5)})
            helpers.push_back(ext::make_shared<SpreadCdsHelper>(Handle<Quote>(q), years * Years, 0, TARGET(), Quarterly,
                                                                Following, DateGeneration::TwentiethIMM, Actual360(), 0.4,
                                                                discount));
        const auto curve = ext::make_shared<PiecewiseDefaultCurve<HazardRate, BackwardFlat>>(today, helpers, Actual365Fixed());
        out.addCase("default", json::object(),
                    notified(curve, [&] { curve->survivalProbability(end); },
                             {{"quote", [&] { move(second); }},
                              {"discount", [&] { move(rate); }},
                              {"evaluation date", [] { Settings::instance().evaluationDate() = today + 1; }},
                              {"helper updates", [&] { helpers[1]->update(); }},
                              {"helper notifies", [&] { helpers[1]->notifyObservers(); }}}));
    }
    {
        const auto first = quote(0.01), second = quote(0.015);
        const auto index = ext::make_shared<EUHICP>();
        const Date base(1, June, 2015);
        index->addFixing(base, 100.0);
        index->addFixing(Date(1, July, 2015), 100.1);
        std::vector<ext::shared_ptr<BootstrapHelper<ZeroInflationTermStructure>>> helpers;
        for (const auto& [q, years] : {std::make_pair(first, 2), std::make_pair(second, 5)})
            helpers.push_back(ext::make_shared<ZeroCouponInflationSwapHelper>(
                Handle<Quote>(q), 3 * Months, today + years * Years, TARGET(), Following, Actual365Fixed(), index, CPI::Flat));
        const auto curve = ext::make_shared<PiecewiseZeroInflationCurve<Linear>>(today, base, Monthly, Actual365Fixed(), helpers);
        out.addCase("zero inflation", json::object(),
                    notified(curve, [&] { curve->zeroRate(Date(1, June, 2018)); },
                             {{"quote", [&] { move(second); }},
                              {"fixing", [&] { index->addFixing(Date(1, July, 2015), 100.1, true); }},
                              {"helper updates", [&] { helpers[1]->update(); }},
                              {"helper notifies", [&] { helpers[1]->notifyObservers(); }}}));
    }
    {
        Settings::instance().evaluationDate() = today;
        RelinkableHandle<YieldTermStructure> toForwarding, toDiscount;
        const auto index = ext::make_shared<Euribor6M>(toForwarding);
        const auto first = quote(0.02), second = quote(0.025), spread = quote(-0.01);
        Rates helpers;
        for (const auto& [q, years] : {std::make_pair(first, 2), std::make_pair(second, 5)})
            helpers.push_back(ext::make_shared<SwapRateHelper>(Handle<Quote>(q), years * Years, TARGET(), Annual, Unadjusted,
                                                               Thirty360(Thirty360::BondBasis), index, Handle<Quote>(),
                                                               0 * Days, toDiscount));
        const auto forwarding = ext::make_shared<GlobalCurve>(today, helpers, Actual365Fixed(), LogLinear(),
                                                              GlobalCurve::bootstrap_type(1.0e-10));
        const auto curves = ext::make_shared<MultiCurve>(1.0e-10);
        Counter ofForwarding, ofDiscount, ofFirstLink, ofSecondLink;
        ofForwarding.registerWith(forwarding);
        ofFirstLink.registerWith(toForwarding);
        ofSecondLink.registerWith(toDiscount);
        ext::shared_ptr<YieldTermStructure> discount;
        json steps = json::object();
        const auto step = [&](const std::string& name, bool solved, const std::function<void()>& change) {
            if (solved) {
                Settings::instance().evaluationDate() = today;
                forwarding->discount(end);
                discount->discount(end);
            }
            std::vector<Counter*> counters = {&ofForwarding, &ofDiscount, &ofFirstLink, &ofSecondLink};
            for (Counter* c : counters)
                c->count = 0;
            change();
            json counts = json::array();
            for (Counter* c : counters)
                counts.push_back(c->count);
            steps[name] = counts;
        };
        Handle<YieldTermStructure> external, externalDiscount;
        step("add the bootstrapped curve", false, [&] {
            ext::shared_ptr<YieldTermStructure> c = forwarding;
            external = curves->addBootstrappedCurve(toForwarding, std::move(c));
        });
        discount = ext::make_shared<ZeroSpreadedTermStructure>(toForwarding, Handle<Quote>(spread));
        ofDiscount.registerWith(discount);
        step("add the other curve", false, [&] {
            ext::shared_ptr<YieldTermStructure> c = discount;
            externalDiscount = curves->addNonBootstrappedCurve(toDiscount, std::move(c));
        });
        step("quote", true, [&] { move(first); });
        step("quote again", false, [&] { move(first); });
        step("spread", true, [&] { move(spread); });
        step("evaluation date", true, [&] { Settings::instance().evaluationDate() = today + 1; });
        step("update", true, [&] { ext::static_pointer_cast<Observer>(curves)->update(); });
        step("update again", false, [&] { ext::static_pointer_cast<Observer>(curves)->update(); });
        step("forwarding curve updates", true, [&] { forwarding->update(); });
        step("discount curve updates", true, [&] { discount->update(); });
        forwarding->alwaysForwardNotifications();
        step("quote, all forwarded", true, [&] { move(second); });
        step("spread, all forwarded", true, [&] { move(spread); });
        step("fixing, all forwarded", true, [&] { index->addFixing(Date(9, September, 2015), 0.01, true); });
        step("evaluation date, all forwarded", true, [&] { Settings::instance().evaluationDate() = today + 1; });
        out.addCase("multi curve", json::object(), steps);
    }
    {
        const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed()));
        const auto check = [&](const std::string& name, const auto& construct) {
            Settings::instance().evaluationDate() = today;
            const auto rate = quote(0.02);
            const Handle<Quote> h(rate);
            // Observer::registerWith retains the observable link until unregistration.
            const ext::shared_ptr<Observable> link = h;
            const auto before = link.use_count();
            bool refused = false;
            try {
                construct(h);
            } catch (const Error&) {
                refused = true;
            }
            Settings::instance().evaluationDate() = today + 1;
            move(rate);
            out.addCase(name, json::object(), json{{"refused", refused}, {"retained", link.use_count() != before}});
        };
        check("FRA", [&](const Handle<Quote>& h) {
            FraRateHelper helper(h, 3, ext::make_shared<Euribor6M>(), Pillar::CustomDate, today);
        });
        check("OIS", [&](const Handle<Quote>& h) {
            OISRateHelper helper(2, 5 * Years, h, ext::make_shared<Eonia>(), {}, false, 0, Following, Annual,
                                 TARGET(), 0 * Days, 0.0, Pillar::CustomDate, today);
        });
        check("spread CDS", [&](const Handle<Quote>& h) {
            SpreadCdsHelper helper(h, 1 * Months, 0, TARGET(), Quarterly, Following, DateGeneration::CDS2015,
                                   Actual360(), 0.4, curve);
        });
        check("upfront CDS", [&](const Handle<Quote>& h) {
            UpfrontCdsHelper helper(h, 0.01, 1 * Months, 0, TARGET(), Quarterly, Following, DateGeneration::CDS2015,
                                    Actual360(), 0.4, curve);
        });
        check("zero coupon", [&](const Handle<Quote>& h) {
            ZeroCouponInflationSwapHelper helper(h, 3 * Months, today + 4 * Years, TARGET(), Following, Actual360(),
                                                 ext::make_shared<EUHICP>(), CPI::Linear, Pillar::CustomDate, today);
        });
        check("year on year", [&](const Handle<Quote>& h) {
            YearOnYearInflationSwapHelper helper(h, 3 * Months, today + 4 * Years, TARGET(), Following, Actual360(),
                                                ext::make_shared<YYEUHICP>(), CPI::Linear, curve,
                                                Pillar::CustomDate, today);
        });
    }
    out.write();
    return 0;
}
