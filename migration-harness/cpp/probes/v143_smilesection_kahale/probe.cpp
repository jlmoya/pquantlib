// migration-harness/cpp/probes/v143_smilesection_kahale/probe.cpp
//
// KahaleSmileSection (ql/termstructures/volatility/kahalesmilesection.{hpp,cpp},
// v1.43) over sources with and without arbitrage and with a shift: the core
// region, prices, volatilities, digitals and densities, for each combination of
// interpolation, exponential extrapolation and deletion of arbitrage points,
// with the default and a given moneyness grid and with forced indices.
//
// Left out: some interpolations without deletion, see below. There C++ erases
// behind the end of cFunctions_ when an interval cannot be interpolated
// (kahalesmilesection.cpp:163), which is undefined; the address sanitizer finds
// no other case here that does it.
//
// Emits JSON on stdout, stored as references/v143/smilesection/kahale.json.

#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/termstructures/volatility/interpolatedsmilesection.hpp>
#include <ql/termstructures/volatility/kahalesmilesection.hpp>
#include <ql/termstructures/volatility/sabrsmilesection.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <nlohmann/json.hpp>

using namespace QuantLib;
using json = nlohmann::json;

namespace {

    // a flat section with a peak of the volatility, or with a drop from a strike on
    class BrokenSmileSection : public FlatSmileSection {
      public:
        BrokenSmileSection(Real f, Volatility vol, Volatility other, Rate strike, bool peak)
        : FlatSmileSection(1.0, vol, Actual365Fixed(), f), vol_(vol), other_(other), strike_(strike), peak_(peak) {}

      protected:
        Volatility volatilityImpl(Rate k) const override {
            if (peak_)
                return vol_ + (other_ - vol_) * std::exp(-(k - strike_) * (k - strike_) / (2 * 0.005 * 0.005));
            return k >= strike_ ? other_ : vol_;
        }

      private:
        Volatility vol_, other_;
        Rate strike_;
        bool peak_;
    };

}

int main() {
    json out = json::array();

    const Time t = 2.0;
    const Real f = 0.05;
    const std::vector<Rate> strikes = {0.005, 0.015, 0.025, 0.035, 0.045, 0.05, 0.055, 0.07, 0.09, 0.12, 0.20};
    // the volatility at 0.055 and the one at 0.12 break the convexity
    const std::vector<Volatility> vols = {0.60, 0.45, 0.36, 0.30, 0.26, 0.25, 0.225, 0.26, 0.28, 0.20, 0.45};
    std::vector<Real> stdDevs;
    for (Volatility v : vols)
        stdDevs.push_back(v * std::sqrt(t));

    // the sources for the forward f, which is 0.05 or a neighbour of it
    const auto section = [&](const std::string& name, Real f) -> ext::shared_ptr<SmileSection> {
        if (name == "flat")
            return ext::make_shared<FlatSmileSection>(t, 0.20, Actual365Fixed(), f);
        if (name == "sabr")
            return ext::make_shared<SabrSmileSection>(t, f, std::vector<Real>{0.04, 0.5, 0.4, -0.1});
        if (name == "sabr_wild")
            return ext::make_shared<SabrSmileSection>(t, f, std::vector<Real>{0.15, 0.8, 0.9, -0.4});
        if (name == "shifted")
            return ext::make_shared<SabrSmileSection>(t,
                                                      f == 0.05 ? 0.01 : std::nextafter(0.01, f > 0.05 ? 1.0 : 0.0),
                                                      std::vector<Real>{0.03, 0.5, 0.4, -0.2}, 0.03);
        if (name == "interpolated")
            return ext::make_shared<InterpolatedSmileSection<Linear>>(t, strikes, stdDevs, f);
        if (name == "flat_1y")
            return ext::make_shared<FlatSmileSection>(1.0, 0.20, Actual365Fixed(), f);
        if (name == "peak")
            return ext::make_shared<BrokenSmileSection>(f, 0.18, 0.22, 0.05, true);
        if (name == "sharp_peak")
            return ext::make_shared<BrokenSmileSection>(f, 0.18, 0.40, 0.05, true);
        return ext::make_shared<BrokenSmileSection>(f, 0.25, 0.05, 0.06, false);
    };
    const std::vector<std::string> sources = {"flat",    "sabr", "sabr_wild",  "shifted", "interpolated",
                                              "flat_1y", "peak", "sharp_peak", "drop"};
    const std::vector<std::pair<std::string, std::vector<Real>>> grids = {
        {"default", {}}, {"three", {0.8, 1.0, 1.2}}, {"wide", {0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.1, 1.4, 1.8, 2.4, 4.0}}};
    const std::vector<std::pair<int, int>> forced = {{-1, QL_MAX_INTEGER}, {3, 6}};

    for (const auto& s : sources)
        for (const auto& g : grids)
            for (const auto& r : forced)
                for (bool interpolate : {false, true})
                    for (bool exponential : {false, true})
                        for (bool deletePoints : {false, true}) {
                            const auto source = section(s, f);
                            const bool oneYear = source->exerciseTime() < t;
                            if (interpolate && !deletePoints && g.first != "three" &&
                                (oneYear || (g.first == "default" && (s == "flat" || s == "sabr_wild"))))
                                continue;
                            json c = {{"source", s},         {"grid", g.second},
                                      {"left", r.first},     {"right", r.second},
                                      {"interpolate", interpolate},
                                      {"exponential", exponential},
                                      {"delete", deletePoints}};
                            const auto kahale = [&](Real forward) {
                                return KahaleSmileSection(section(s, forward),
                                                          s == "flat" ? forward : Null<Real>(), interpolate,
                                                          exponential, deletePoints, g.second, 1.0e-5, r.first,
                                                          r.second);
                            };
                            // some cores are decided by rounding: does the last bit of the forward move this one?
                            const auto core = [&](Real forward) {
                                try {
                                    return kahale(forward).coreIndices();
                                } catch (const std::exception&) {
                                    return std::pair<Size, Size>(0, 0);
                                }
                            };
                            c["stable"] = core(f) == core(std::nextafter(f, 1.0)) &&
                                          core(f) == core(std::nextafter(f, 0.0));
                            try {
                                const KahaleSmileSection k = kahale(f);
                                c["core"] = {k.coreIndices().first, k.coreIndices().second};
                                c["core_strikes"] = {k.leftCoreStrike(), k.rightCoreStrike()};
                                c["atm"] = k.atmLevel();
                                c["min_strike"] = k.minStrike();
                                c["max_strike"] = k.maxStrike();
                                json points = json::array();
                                for (Real m : {0.0, 0.05, 0.25, 0.6, 0.85, 1.0, 1.15, 1.5, 2.2, 3.5, 8.0}) {
                                    const Real strike =
                                        m * (source->atmLevel() + source->shift()) - source->shift();
                                    points.push_back({{"strike", strike},
                                                      {"call", k.optionPrice(strike, Option::Call)},
                                                      {"put", k.optionPrice(strike, Option::Put, 0.9)},
                                                      {"vol", k.volatility(strike)},
                                                      {"digital", k.digitalOptionPrice(strike, Option::Call, 0.9)},
                                                      {"density", k.density(strike)}});
                                }
                                c["points"] = points;
                            } catch (const std::exception& e) {
                                c["error"] = e.what();
                            }
                            out.push_back(c);
                        }

    std::cout << out.dump(1) << '\n';
    return 0;
}
