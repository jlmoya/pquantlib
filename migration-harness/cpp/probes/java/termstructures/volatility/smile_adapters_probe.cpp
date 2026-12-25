// migration-harness/cpp/probes/java/termstructures/volatility/smile_adapters_probe.cpp
// Smile sections with another at-the-money level, what they tell their observers, and what an observer of a fitted
// section sees while it is told.

#include <ql/version.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/atmadjustedsmilesection.hpp>
#include <ql/termstructures/volatility/atmsmilesection.hpp>
#include <ql/termstructures/volatility/sabrinterpolatedsmilesection.hpp>
#include <ql/termstructures/volatility/sabrsmilesection.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    struct Watcher : public Observer {
        std::function<void()> action;
        int n = 0;
        void update() override {
            ++n;
            if (action)
                action();
        }
    };
}

int main() {
    ReferenceWriter out("termstructures/volatility/smile_adapters", QL_VERSION, "smile_adapters_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Date expiry(16, September, 2017);

    const auto base = ext::make_shared<SabrSmileSection>(2.0, 0.05, std::vector<Real>{0.04, 0.5, 0.4, -0.1});
    const std::map<std::string, ext::shared_ptr<SmileSection>> sections = {
        {"level", ext::make_shared<AtmSmileSection>(base, 0.06)},
        {"adjusted", ext::make_shared<AtmAdjustedSmileSection>(base, 0.06)},
        {"recentered", ext::make_shared<AtmAdjustedSmileSection>(base, 0.06, true)}};
    for (const auto& section : sections)
        for (const Real strike : {0.02, 0.05, 0.06, 0.08}) {
            const SmileSection& s = *section.second;
            out.addCase(section.first + " " + std::to_string(int(strike * 100.0 + 0.5)),
                        {{"section", section.first}, {"strike", strike}},
                        {{"atm", s.atmLevel()},
                         {"volatility", s.volatility(strike)},
                         {"variance", s.variance(strike)},
                         {"call", s.optionPrice(strike, Option::Call, 0.9)},
                         {"put", s.optionPrice(strike, Option::Put, 0.9)},
                         {"digital", s.digitalOptionPrice(strike, Option::Call, 0.9)},
                         {"density", s.density(strike, 0.9)},
                         {"vega", s.vega(strike, 0.9)},
                         {"normal volatility", s.volatility(strike, Normal)}});
        }

    const auto forward = ext::make_shared<SimpleQuote>(0.03);
    const std::vector<Rate> strikes = {0.01, 0.02, 0.03, 0.04, 0.06};
    std::vector<Handle<Quote>> vols;
    for (const Real v : {0.25, 0.22, 0.20, 0.205, 0.22})
        vols.emplace_back(ext::make_shared<SimpleQuote>(v));
    const auto fitted = ext::make_shared<SabrInterpolatedSmileSection>(
        expiry, Handle<Quote>(forward), strikes, false, Handle<Quote>(ext::make_shared<SimpleQuote>(0.2)), vols, 0.04, 0.5,
        0.4, -0.1, false, true);
    const auto level = ext::make_shared<AtmSmileSection>(fitted, 0.031);
    const auto adjusted = ext::make_shared<AtmAdjustedSmileSection>(fitted, 0.031, true);
    Watcher ofFitted, ofLevel, ofAdjusted;
    ofFitted.registerWith(fitted);
    ofLevel.registerWith(level);
    ofAdjusted.registerWith(adjusted);
    fitted->atmLevel();
    forward->setValue(0.032);
    out.addCase("told", json::object(),
                {{"fitted", ofFitted.n}, {"level", ofLevel.n}, {"adjusted", ofAdjusted.n}});

    json seen = json::object();
    fitted->atmLevel();
    seen["before"] = fitted->exerciseTime();
    ofFitted.action = [&] { seen["while told"] = fitted->exerciseTime(); };
    Settings::instance().evaluationDate() = Date(16, December, 2015);
    seen["after"] = fitted->exerciseTime();
    out.addCase("exercise time", json::object(), seen);
    out.write();
    return 0;
}
