// migration-harness/cpp/probes/pricingengines/vanna_volga_probe.cpp
// Vanna-volga engines for one and for two barriers.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/barrieroption/vannavolgabarrierengine.hpp>
#include <ql/experimental/barrieroption/vannavolgadoublebarrierengine.hpp>
#include <ql/instruments/barrieroption.hpp>
#include <ql/instruments/doublebarrieroption.hpp>
#include <ql/pricingengines/barrier/analyticdoublebarrierengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/vanna_volga", QL_VERSION, "vanna_volga_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto quote = [](Real x) { return Handle<Quote>(ext::make_shared<SimpleQuote>(x)); };
    const auto flat = [&](Rate r) { return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, Actual365Fixed())); };

    struct Market {
        std::string name;
        Real spot, domestic, foreign, atm, put, call;
        Integer days;
        bool adapt;
    };
    const Handle<YieldTermStructure> none;
    for (const Market& m : std::vector<Market>{{"one year", 1.30265, 0.0033871, 0.0003541, 0.08925, 0.10087, 0.08463, 365, true},
                                               {"half a year", 1.2, 0.03, 0.01, 0.12, 0.11, 0.14, 182, false},
                                               {"two years", 100.0, 0.01, 0.04, 0.2, 0.22, 0.21, 730, true},
                                               {"no smile", 1.3, 0.02, 0.01, 0.1, 0.1, 0.1, 365, false},
                                               {"no volatility", 1.3, 0.02, 0.01, 0.0, 0.0, 0.0, 365, false}}) {
        const Time t = m.days / 365.0;
        const auto atm = Handle<DeltaVolQuote>(ext::make_shared<DeltaVolQuote>(quote(m.atm), DeltaVolQuote::Fwd, t, DeltaVolQuote::AtmDeltaNeutral));
        const auto put = Handle<DeltaVolQuote>(ext::make_shared<DeltaVolQuote>(-0.25, quote(m.put), t, DeltaVolQuote::Fwd));
        const auto call = Handle<DeltaVolQuote>(ext::make_shared<DeltaVolQuote>(0.25, quote(m.call), t, DeltaVolQuote::Fwd));
        const auto domestic = flat(m.domestic), foreign = flat(m.foreign);
        const auto exercise = ext::make_shared<EuropeanExercise>(today + m.days);
        const Real withSmile = 0.07 * m.spot;
        const auto values = [&](Instrument& option) {
            json result;
            try {
                result = {{"value", option.NPV()}};
                for (const char* key : {"VanillaPrice", "BarrierInPrice", "BarrierOutPrice", "lambda"})
                    if (option.additionalResults().count(key) != 0)
                        result[key] = option.result<Real>(key);
            } catch (const std::exception& e) {
                result = e.what();
            }
            return result;
        };
        const json inputs = {{"spot", m.spot}, {"domestic", m.domestic}, {"foreign", m.foreign}, {"vols", {m.put, m.atm, m.call}},
                             {"days", m.days}, {"adapt", m.adapt}, {"with smile", withSmile}};
        for (const auto type : {Option::Call, Option::Put}) {
            const auto payoff = ext::make_shared<PlainVanillaPayoff>(type, 0.98 * m.spot);
            json single = json::object(), twin = json::object();
            for (const auto& [name, kind, level] : std::vector<std::tuple<std::string, Barrier::Type, Real>>{
                     {"up out", Barrier::UpOut, 1.15}, {"up in", Barrier::UpIn, 1.15}, {"down out", Barrier::DownOut, 0.85},
                     {"down in", Barrier::DownIn, 0.85}, {"up out, passed", Barrier::UpOut, 0.99}, {"down in, passed", Barrier::DownIn, 1.01}}) {
                BarrierOption option(kind, level * m.spot, 0.0, payoff, exercise);
                option.setPricingEngine(ext::make_shared<VannaVolgaBarrierEngine>(atm, put, call, quote(m.spot), domestic, foreign, m.adapt, withSmile));
                single[name] = values(option);
            }
            for (const auto& [name, kind, low] : std::vector<std::tuple<std::string, DoubleBarrier::Type, Real>>{
                     {"out", DoubleBarrier::KnockOut, 0.8}, {"in", DoubleBarrier::KnockIn, 0.8}, {"in, passed", DoubleBarrier::KnockIn, 1.01}}) {
                DoubleBarrierOption option(kind, low * m.spot, 1.2 * m.spot, 0.0, payoff, exercise);
                option.setPricingEngine(ext::make_shared<VannaVolgaDoubleBarrierEngine<AnalyticDoubleBarrierEngine>>(
                    atm, put, call, quote(m.spot), domestic, foreign, m.adapt, withSmile));
                twin[name] = values(option);
            }
            out.addCase(m.name + (type == Option::Call ? ", call" : ", put"), inputs, {{"one barrier", single}, {"two barriers", twin}});
        }
    }
    out.write();
    return 0;
}
