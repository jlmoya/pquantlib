// migration-harness/cpp/probes/methods/finitedifferences/utilities/smile_section_rnd_probe.cpp
// SmileSectionRNDCalculator of v1.44.1: densities, probabilities and quantiles of smiles with thin and fat wings, with a
// shift, with normal volatilities, and what it says about smiles that it cannot tabulate. "change" is the distance between
// the largest and the smallest value of C++ when the forward, the expiry or a parameter of the smile change by up to thirty
// units in their last digit.

#include <ql/version.hpp>
#include <ql/experimental/volatility/svismilesection.hpp>
#include <ql/math/distributions/normaldistribution.hpp>
#include <ql/math/integrals/gaussianquadratures.hpp>
#include <ql/methods/finitedifferences/utilities/smilesectionrndcalculator.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include "../../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct Smile {
        std::string kind;
        Time expiry;
        Real forward;
        std::vector<Real> parameters; // of the SVI formula, or volatility and shift
    };

    ext::shared_ptr<SmileSection> make(const Smile& s) {
        if (s.kind == "svi")
            return ext::make_shared<SviSmileSection>(s.expiry, s.forward, s.parameters);
        return ext::make_shared<FlatSmileSection>(s.expiry, s.parameters[0], Actual365Fixed(), s.forward,
                                                  s.kind == "normal" ? Normal : ShiftedLognormal, s.parameters[1]);
    }

    std::vector<Smile> neighbours(const Smile& s) {
        std::vector<Smile> result;
        for (Size i = 0; i < 2 + s.parameters.size(); ++i)
            for (const Real towards : {-QL_MAX_REAL, QL_MAX_REAL}) {
                Smile moved = s;
                Real& x = i == 0 ? moved.expiry : i == 1 ? moved.forward : moved.parameters[i - 2];
                // a parameter that is zero stays: the next number is not a digit away from it
                for (Size n = 0; x != 0.0 && n < 30; ++n) {
                    x = std::nextafter(x, towards);
                    result.push_back(moved);
                }
            }
        return result;
    }

    struct Grid {
        Size strikes = 0;
        Real deviations = 0.0;
        SmileSectionRNDCalculator calculator(const Smile& s) const {
            return strikes == 0 ? SmileSectionRNDCalculator(make(s)) : SmileSectionRNDCalculator(make(s), strikes, deviations);
        }
    };

    // offsets from the logarithm of the forward, and probabilities
    const std::vector<Real> offsets = {-3.0, -1.2, -0.6, -0.3, -0.1, 0.0, 0.05, 0.25, 0.7, 1.5};
    const std::vector<Real> probabilities = {1.0e-300, 6.0e-16, 1.0e-12, 1.0e-6, 1.0e-3, 0.02, 0.2, 0.5,
                                             0.7, 0.975, 0.9999, 1.0 - 1.0e-9, 1.0 - 1.0e-15, 1.0 - QL_EPSILON / 2.0};

    using Values = std::map<std::string, std::vector<Real>>;

    Values values(const Smile& s, const Grid& g, Real centre) {
        const SmileSectionRNDCalculator c = g.calculator(s);
        Values v;
        for (const Real offset : offsets) {
            v["pdf"].push_back(c.pdf(centre + offset));
            v["cdf"].push_back(c.cdf(centre + offset));
        }
        for (const Real p : probabilities)
            v["invcdf"].push_back(c.invcdf(p));
        return v;
    }

    void add(ReferenceWriter& out, const std::string& name, const Smile& s, const Grid& g = Grid()) {
        const Real centre = std::log(s.forward);
        const Values expected = values(s, g, centre);
        Values lowest = expected, change = expected;
        for (const Smile& moved : neighbours(s))
            for (const auto& v : values(moved, g, centre))
                for (Size k = 0; k < v.second.size(); ++k) {
                    lowest[v.first][k] = std::min(lowest[v.first][k], v.second[k]);
                    change[v.first][k] = std::max(change[v.first][k], v.second[k]);
                }
        for (auto& c : change)
            for (Size k = 0; k < c.second.size(); ++k)
                c.second[k] -= lowest[c.first][k];
        json inputs = {{"kind", s.kind}, {"expiry", s.expiry}, {"forward", s.forward}, {"parameters", s.parameters},
                       {"x", json::array()}, {"p", probabilities}};
        for (const Real offset : offsets)
            inputs["x"].push_back(centre + offset);
        if (g.strikes != 0)
            inputs["grid"] = {g.strikes, g.deviations};
        out.addCase(name, inputs, {{"values", expected}, {"change", change}});
    }

    // the probability below a strike is given, which reaches the failures that no real smile has
    class Tabulated : public SmileSection {
      public:
        Tabulated(Real deviation, std::function<Real(Real)> quantile)
        : SmileSection(1.0, Actual365Fixed()), deviation_(deviation), quantile_(std::move(quantile)) {}
        Real minStrike() const override { return 0.0; }
        Real maxStrike() const override { return QL_MAX_REAL; }
        Real atmLevel() const override { return 1.0; }
        Real digitalOptionPrice(Rate strike, Option::Type type, Real, Real) const override {
            const Real z = quantile_(std::log(strike));
            return CumulativeNormalDistribution()(type == Option::Put ? z : -z);
        }

      protected:
        Volatility volatilityImpl(Rate) const override { return deviation_; }

      private:
        Real deviation_;
        std::function<Real(Real)> quantile_;
    };
}

int main() {
    ReferenceWriter out("methods/finitedifferences/utilities/smile_section_rnd", QL_VERSION, "smile_section_rnd_probe");

    // the smiles of testSmileSectionRNDMartingale, whose third is also that of testSmileSectionRNDLeftTailCdf
    for (const Real c : {0.7, 1.0, 1.5, 2.0, 2.5})
        add(out, "scaled wings/" + std::to_string(int(std::lround(10 * c))),
            {"svi", 1.0, 50.0, {c * c * 0.1125, c * c * 0.10, 0.10, 0.525, 0.0}});
    const Smile fat = {"svi", 1.0, 50.0, {-0.7124561725, 0.2210528950, 3.2365013812, -0.0171352352, -0.0547257886}};
    add(out, "fat wings", fat);
    add(out, "fat wings/coarse", fat, {12, 5.0});
    const Smile flat = {"lognormal", 1.0, 100.0, {0.20, 0.0}};
    add(out, "flat", flat);
    add(out, "flat/narrow", flat, {200, 1.0});
    add(out, "flat/coarse", flat, {4, 6.0});
    add(out, "flat/fine", flat, {600, 7.0});
    add(out, "flat/short", {"lognormal", 0.02, 4000.0, {0.05, 0.0}});
    add(out, "flat/long", {"lognormal", 20.0, 1.2, {0.60, 0.0}});
    // no probability below the lowest strike of the logarithm: the lower end is where the smile stops
    add(out, "shifted", {"lognormal", 2.0, 0.03, {0.25, 0.02}});
    add(out, "normal", {"normal", 1.0, 0.03, {0.009, 0.0}});
    add(out, "normal/far", {"normal", 0.5, 100.0, {12.0, 0.0}});

    // the sum of testSmileSectionRNDMartingale
    json means = json::array();
    GaussHermiteIntegration gh(64);
    const CumulativeNormalDistribution Phi;
    const auto meanOf = [&](const Smile& s) {
        const SmileSectionRNDCalculator rnd(make(s));
        Real mean = 0.0;
        for (Size i = 0; i < gh.order(); ++i) {
            const Real x = gh.x()[i];
            const Real u = std::clamp(Phi(M_SQRT2 * x), Real(QL_EPSILON), Real(1.0 - QL_EPSILON));
            mean += gh.weights()[i] * std::exp(-x * x) * std::exp(rnd.invcdf(u));
        }
        return mean / std::sqrt(M_PI);
    };
    for (const Real c : {0.7, 1.0, 1.5, 2.0, 2.5}) {
        const Smile s = {"svi", 1.0, 50.0, {c * c * 0.1125, c * c * 0.10, 0.10, 0.525, 0.0}};
        const Real mean = meanOf(s);
        Real lowest = mean, highest = mean;
        for (const Smile& moved : neighbours(s)) {
            const Real m = meanOf(moved);
            lowest = std::min(lowest, m);
            highest = std::max(highest, m);
        }
        means.push_back({c, mean, highest - lowest});
    }
    out.addCase("means", json::object(), means);

    json messages = json::object();
    const auto refused = [&](const std::string& name, const ext::shared_ptr<SmileSection>& s, Size strikes = 200) {
        try {
            SmileSectionRNDCalculator(s, strikes).invcdf(0.4);
            messages[name] = "no error";
        } catch (const std::exception& e) {
            messages[name] = e.what();
        }
    };
    refused("no level", ext::make_shared<FlatSmileSection>(1.0, 0.2, Actual365Fixed()));
    refused("no volatility", make({"lognormal", 1.0, 100.0, {0.0, 0.0}}));
    refused("negative volatility", make({"lognormal", 1.0, 100.0, {-0.123456789, 0.0}}));
    refused("negative forward", make({"normal", 1.0, -0.01, {0.008, 0.0}}));
    refused("no quantile at the forward", ext::make_shared<Tabulated>(0.2, [](Real) { return -40.0; }));
    refused("no quantile around the forward",
            ext::make_shared<Tabulated>(0.2, [](Real x) { return x == 0.0 ? 0.0 : std::copysign(40.0, x); }));
    refused("no refinement",
            ext::make_shared<Tabulated>(0.2, [](Real x) { return x > 1.65 && x < 1.95 ? 40.0 : 5.0 * x; }));
    refused("no slope",
            ext::make_shared<Tabulated>(0.2, [](Real x) { return std::fabs(x) < 1.0 ? 0.0 : std::copysign(40.0, x); }));
    refused("no nodes",
            ext::make_shared<Tabulated>(4.0, [](Real x) {
                const Real z = 2.0 * std::asinh(4.0 * x);
                return std::fabs(z) > 1.0 && std::fabs(z) < 4.0 ? std::copysign(40.0, x) : z;
            }), 4);
    out.addCase("messages", json::object(), messages);
    out.write();
    return 0;
}
