// migration-harness/cpp/probes/experimental/volatility/surfaces_on_quotes_probe.cpp
// ExtendedBlackVarianceCurve and SabrVolSurface on quotes that change, with the number of notifications.

#include <ql/version.hpp>
#include <ql/experimental/volatility/abcdatmvolcurve.hpp>
#include <ql/experimental/volatility/extendedblackvariancecurve.hpp>
#include <ql/experimental/volatility/sabrvolsurface.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/smilesection.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    struct Counter : public Observer {
        int notified = 0;
        void update() override { ++notified; }
        int take() {
            const int n = notified;
            notified = 0;
            return n;
        }
    };

    std::string error(const std::function<void()>& f) {
        try {
            f();
        } catch (const std::exception& e) {
            return e.what();
        }
        return "no error";
    }
}

int main() {
    ReferenceWriter out("experimental/volatility/surfaces_on_quotes", QL_VERSION, "surfaces_on_quotes_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();

    {
        auto q1 = ext::make_shared<SimpleQuote>(0.20), q2 = ext::make_shared<SimpleQuote>(0.25);
        RelinkableHandle<Quote> h2(q2);
        auto curve = ext::make_shared<ExtendedBlackVarianceCurve>(
            today, std::vector<Date>{today + 365, today + 730}, std::vector<Handle<Quote> >{Handle<Quote>(q1), h2}, dc);
        Counter counter;
        counter.registerWith(curve);
        const auto state = [&] {
            const int n = counter.take();
            return json{{"notified", n},
                        {"variance", {curve->blackVariance(0.5, 0.03), curve->blackVariance(1.7, 0.03),
                                      curve->blackVariance(3.0, 0.03, true)}}};
        };
        json expected = {{"min_strike", curve->minStrike()}, {"max_strike", curve->maxStrike()}};
        expected["first"] = state();
        q1->setValue(0.21);
        expected["quote"] = state();
        h2.linkTo(ext::make_shared<SimpleQuote>(0.27));
        expected["relinked"] = state();
        expected["decreasing"] = error([&] { q1->setValue(0.5); });
        out.addCase("extended variance curve", json::object(), expected);
    }
    {
        const Handle<YieldTermStructure> yts(ext::make_shared<FlatForward>(today, 0.02, dc));
        std::vector<Period> atmTenors = {1 * Years, 2 * Years, 3 * Years, 5 * Years, 7 * Years, 10 * Years};
        std::vector<Handle<Quote> > atmVols;
        for (Real v : {0.30, 0.28, 0.26, 0.24, 0.23, 0.22})
            atmVols.emplace_back(ext::make_shared<SimpleQuote>(v));
        const Handle<BlackAtmVolCurve> atm(ext::make_shared<AbcdAtmVolCurve>(0, TARGET(), atmTenors, atmVols,
                                                                             std::vector<bool>(1, true), Following, dc));
        std::vector<Period> tenors = {1 * Years, 2 * Years};
        std::vector<Spread> spreads = {-0.01, -0.005, 0.0, 0.005, 0.01};
        std::vector<std::vector<Handle<Quote> > > vols;
        std::vector<ext::shared_ptr<SimpleQuote> > quotes;
        for (Real level : {0.0, 0.01}) {
            std::vector<Handle<Quote> > row;
            for (Real v : {0.04, 0.015, 0.0, -0.005, 0.005}) {
                quotes.push_back(ext::make_shared<SimpleQuote>(level + v));
                row.emplace_back(quotes.back());
            }
            vols.push_back(row);
        }
        const auto index = ext::make_shared<Euribor6M>(yts);
        auto surface = ext::make_shared<SabrVolSurface>(index, atm, tenors, spreads, vols);
        Counter counter;
        counter.registerWith(surface);
        const auto state = [&] {
            const int n = counter.take();
            const auto s = surface->smileSection(today + 504, false);
            return json{{"notified", n}, {"spreads", surface->volatilitySpreads(today + 504)},
                        {"atm_level", s->atmLevel()}, {"exercise_time", s->exerciseTime()},
                        {"day_counter", s->dayCounter().name()},
                        {"volatility", {s->volatility(0.01), s->volatility(0.02), s->volatility(0.03)}}};
        };
        json expected = {{"min_strike", surface->minStrike()}, {"max_strike", surface->maxStrike()}};
        expected["first"] = state();
        quotes[1]->setValue(0.018);
        expected["quote"] = state();
        expected["beyond"] = error([&] { surface->smileSection(today + 4004, true); });
        Settings::instance().evaluationDate() = today + 30;
        expected["later"] = state();
        Settings::instance().evaluationDate() = today;
        out.addCase("sabr surface", json::object(), expected);

        out.addCase("one strike", json::object(), error([&] {
            SabrVolSurface(index, atm, tenors, {0.0}, {{vols[0][0]}, {vols[1][0]}});
        }));
        out.addCase("strikes in the wrong order", json::object(), error([&] {
            SabrVolSurface(index, atm, tenors, {0.0, 0.0125, 0.01, 0.02, 0.03}, vols);
        }));
        out.addCase("too few volatilities", json::object(), error([&] {
            SabrVolSurface(index, atm, tenors, spreads, {vols[0], {vols[1][0], vols[1][1]}});
        }));
    }
    out.write();
    return 0;
}
