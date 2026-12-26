// migration-harness/cpp/probes/termstructures/yield/rate_helper_notifications_probe.cpp
// What the rate helpers listen to: for each helper, whether its observers are notified when the curve is set, when that
// curve moves, and when a quote, a fixing, the evaluation date, the index's own curve or the discount curve changes.

#include <ql/version.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/experimental/termstructures/basisswapratehelpers.hpp>
#include <ql/experimental/termstructures/crosscurrencyratehelpers.hpp>
#include <ql/experimental/termstructures/overnightindexedfundingratehelper.hpp>
#include <ql/indexes/bmaindex.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/multipleresetsswaphelper.hpp>
#include <ql/termstructures/yield/oisratehelper.hpp>
#include <ql/termstructures/yield/overnightindexfutureratehelper.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include <map>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015);
    const Date fixingDate(9, September, 2015);

    struct Flag : public Observer {
        bool up = false;
        void update() override { up = true; }
        bool lower() {
            bool was = up;
            up = false;
            return was;
        }
    };

    struct Curve {
        ext::shared_ptr<SimpleQuote> rate = ext::make_shared<SimpleQuote>(0.02);
        ext::shared_ptr<YieldTermStructure> curve =
            ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed());
        Handle<YieldTermStructure> handle{curve};
    };

    struct Market {
        Handle<Quote> quote{ext::make_shared<SimpleQuote>(0.02)}, second{ext::make_shared<SimpleQuote>(0.001)};
        Curve forwarding, otherForwarding, discount;
        void move(const Handle<Quote>& q) const {
            ext::dynamic_pointer_cast<SimpleQuote>(*q)->setValue(q->value() * 1.01);
        }
    };

    typedef std::function<ext::shared_ptr<RateHelper>(const Market&)> Factory;

}

int main() {
    ReferenceWriter out("termstructures/yield/rate_helper_notifications", QL_VERSION,
                        "rate_helper_notifications_probe");

    auto euribor = [](const Market& m) { return ext::make_shared<Euribor6M>(m.forwarding.handle); };
    auto euribor3 = [](const Market& m) { return ext::make_shared<Euribor3M>(m.otherForwarding.handle); };
    auto estr = [](const Market& m) { return ext::make_shared<Estr>(m.forwarding.handle); };
    auto libor = [](const Market& m) { return ext::make_shared<USDLibor>(3 * Months, m.otherForwarding.handle); };
    const Calendar target = TARGET();
    const DayCounter thirty360 = Thirty360(Thirty360::BondBasis);
    const Date start(18, September, 2015), end(18, September, 2020);

    // the helper, and the index that gets a new fixing
    std::map<std::string, std::pair<Factory, ext::shared_ptr<Index>>> helpers;
    auto add = [&](const std::string& name, const Factory& f, const ext::shared_ptr<Index>& index) {
        helpers[name] = {f, index};
    };
    auto e6 = ext::make_shared<Euribor6M>();
    auto e3 = ext::make_shared<Euribor3M>();
    auto e1 = ext::make_shared<Euribor1M>();
    auto es = ext::make_shared<Estr>();
    auto l3 = ext::make_shared<USDLibor>(3 * Months);
    auto bma = ext::make_shared<BMAIndex>();

    add("deposit", [&](const Market& m) { return ext::make_shared<DepositRateHelper>(m.quote, euribor(m)); }, e6);
    add("fra", [&](const Market& m) { return ext::make_shared<FraRateHelper>(m.quote, 3 * Months, euribor(m)); }, e6);
    add("futures", [&](const Market& m) {
        return ext::make_shared<FuturesRateHelper>(m.quote, Date(16, December, 2015), euribor3(m), m.second);
    }, e3);
    add("swap", [&](const Market& m) {
        return ext::make_shared<SwapRateHelper>(m.quote, 5 * Years, target, Annual, Unadjusted, thirty360, euribor(m),
                                                m.second, 0 * Days, m.discount.handle);
    }, e6);
    add("swap_without_discount", [&](const Market& m) {
        return ext::make_shared<SwapRateHelper>(m.quote, 5 * Years, target, Annual, Unadjusted, thirty360, euribor(m));
    }, e6);
    add("swap_dates", [&](const Market& m) {
        return ext::make_shared<SwapRateHelper>(m.quote, start, end, target, Annual, Unadjusted, thirty360, euribor(m),
                                                m.second, m.discount.handle);
    }, e6);
    add("swap_index", [&](const Market& m) {
        return ext::make_shared<SwapRateHelper>(
            m.quote, ext::make_shared<EuriborSwapIsdaFixA>(5 * Years, m.forwarding.handle), m.second, 0 * Days,
            m.discount.handle);
    }, e6);
    add("ois", [&](const Market& m) {
        return ext::make_shared<OISRateHelper>(2, 5 * Years, m.quote, estr(m), m.discount.handle, false, 0, Following,
                                               Annual, Calendar(), 0 * Days, m.second);
    }, es);
    add("ois_dates", [&](const Market& m) {
        return ext::make_shared<OISRateHelper>(start, end, m.quote, estr(m), m.discount.handle, false, 0, Following,
                                               Annual, Calendar(), m.second);
    }, es);
    add("multiple_resets", [&](const Market& m) {
        return ext::make_shared<MultipleResetsSwapRateHelper>(2, 5 * Years, m.quote, euribor3(m), 2,
                                                              m.discount.handle);
    }, e3);
    add("overnight_future", [&](const Market& m) {
        return ext::make_shared<OvernightIndexFutureRateHelper>(m.quote, Date(16, December, 2015),
                                                                Date(16, March, 2016), estr(m), m.second);
    }, es);
    add("bma_swap", [&](const Market& m) {
        return ext::make_shared<BMASwapRateHelper>(m.quote, 5 * Years, 1, UnitedStates(UnitedStates::Settlement),
                                                   3 * Months, Following, Actual365Fixed(),
                                                   ext::make_shared<BMAIndex>(m.forwarding.handle), libor(m));
    }, bma);
    add("fx_swap", [&](const Market& m) {
        return ext::make_shared<FxSwapRateHelper>(m.quote, m.second, 1 * Years, 2, target, Following, false, true,
                                                  m.discount.handle);
    }, nullptr);
    add("ibor_ibor_base", [&](const Market& m) {
        return ext::make_shared<IborIborBasisSwapRateHelper>(m.quote, 5 * Years, 2, target, Following, false,
                                                             euribor3(m), euribor(m), m.discount.handle, true);
    }, e6);
    add("ibor_ibor_other", [&](const Market& m) {
        return ext::make_shared<IborIborBasisSwapRateHelper>(m.quote, 5 * Years, 2, target, Following, false,
                                                             euribor3(m), euribor(m), m.discount.handle, false);
    }, e6);
    add("overnight_ibor", [&](const Market& m) {
        return ext::make_shared<OvernightIborBasisSwapRateHelper>(m.quote, 5 * Years, 2, target, Following, false,
                                                                  estr(m), euribor3(m), m.discount.handle);
    }, e3);
    add("overnight_overnight", [&](const Market& m) {
        return ext::make_shared<OvernightOvernightBasisSwapRateHelper>(
            m.quote, 5 * Years, 2, target, Following, false, ext::make_shared<Eonia>(m.otherForwarding.handle), estr(m),
            m.discount.handle);
    }, es);
    // only a candidate for the stubs has the forwarding curve and the new fixing
    add("ibor_ibor_stub", [&](const Market& m) {
        const auto e6m = ext::make_shared<Euribor6M>(m.otherForwarding.handle);
        const StubIndexSelection stubs(StubIndexSelection::ClosestIndex,
                                       {ext::make_shared<Euribor1M>(m.forwarding.handle), e6m});
        return ext::make_shared<IborIborBasisSwapRateHelper>(m.quote, 5 * Years, 2, target, Following, false,
                                                             ext::make_shared<Euribor3M>(), e6m, m.discount.handle,
                                                             true, true, DateGeneration::Backward, 0,
                                                             StubIndexSelection(), stubs);
    }, e1);
    const auto funding = [&](const Market& m, bool dated) {
        const DayCounter dc = Actual365Fixed();
        return dated ? ext::make_shared<OvernightIndexedFundingRateHelper>(m.quote, start, end, target, Following,
                                                                           false, estr(m), 3 * Months, dc) :
                       ext::make_shared<OvernightIndexedFundingRateHelper>(m.quote, 5 * Years, 2, target, Following,
                                                                           false, estr(m), 3 * Months, dc);
    };
    add("funding", [&](const Market& m) { return funding(m, false); }, es);
    add("funding_dates", [&](const Market& m) { return funding(m, true); }, es);
    add("xccy_basis", [&](const Market& m) {
        return ext::make_shared<ConstNotionalCrossCurrencyBasisSwapRateHelper>(
            m.quote, 5 * Years, 2, target, Following, false, euribor3(m), libor(m), m.discount.handle, true, true);
    }, e3);
    add("xccy_mtm_basis", [&](const Market& m) {
        return ext::make_shared<MtMCrossCurrencyBasisSwapRateHelper>(m.quote, 5 * Years, 2, target, Following, false,
                                                                     euribor3(m), libor(m), m.discount.handle, true,
                                                                     true, true);
    }, e3);
    add("xccy_swap", [&](const Market& m) {
        return ext::make_shared<ConstNotionalCrossCurrencySwapRateHelper>(m.quote, 5 * Years, 2, target, Following,
                                                                          false, Annual, thirty360, libor(m),
                                                                          m.discount.handle, true);
    }, l3);

    for (const auto& [name, entry] : helpers) {
        IndexManager::instance().clearHistories();
        Settings::instance().evaluationDate() = today;
        Market m;
        auto helper = entry.first(m);
        Flag flag;
        flag.registerWith(helper);
        Curve curve, another;
        json events;
        helper->setTermStructure(curve.curve.get());
        events["curve"] = flag.lower();
        helper->setTermStructure(another.curve.get());
        events["another_curve"] = flag.lower();
        m.move(Handle<Quote>(another.rate));
        events["curve_moves"] = flag.lower();
        m.move(m.quote);
        events["quote"] = flag.lower();
        m.move(m.second);
        events["second_quote"] = flag.lower();
        m.move(Handle<Quote>(m.forwarding.rate));
        events["forwarding"] = flag.lower();
        m.move(Handle<Quote>(m.otherForwarding.rate));
        events["other_forwarding"] = flag.lower();
        m.move(Handle<Quote>(m.discount.rate));
        events["discount"] = flag.lower();
        if (entry.second) {
            entry.second->addFixing(fixingDate, 0.02);
            events["fixing"] = flag.lower();
        }
        Settings::instance().evaluationDate() = today + 1;
        events["evaluation_date"] = flag.lower();
        out.addCase(name, json::object(), events);
    }
    out.write();
    return 0;
}
