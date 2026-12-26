// migration-harness/cpp/probes/termstructures/volatility/smile_section_gaps_probe.cpp
// Digital prices and densities of a smile section: how wide the difference quotient is at large strikes, at the lowest
// strike of a shifted smile and with a gap of the caller. "change" is how far C++ itself moves when the forward, the
// volatility or the strike change in their last digit.

#include <ql/version.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/termstructures/volatility/interpolatedsmilesection.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <cmath>
#include <functional>
#include <sstream>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct Smile {
        std::string kind;
        Real forward, volatility, shift;
    };

    ext::shared_ptr<SmileSection> make(const Smile& s) {
        if (s.kind == "interpolated") {
            const std::vector<Rate> strikes = {0.9 * s.forward, s.forward, 1.1 * s.forward};
            const std::vector<Real> deviations(3, s.volatility);
            return ext::make_shared<InterpolatedSmileSection<Linear>>(1.0, strikes, deviations, s.forward);
        }
        return ext::make_shared<FlatSmileSection>(1.0, s.volatility, Actual365Fixed(), s.forward,
                                                  s.kind == "normal" ? Normal : ShiftedLognormal, s.shift);
    }

    using Quantity = std::function<Real(const SmileSection&, Real)>;

    Real change(const Smile& s, Real strike, const Quantity& f) {
        const Real value = f(*make(s), strike);
        Real largest = 0.0;
        for (const Real towards : {-QL_MAX_REAL, QL_MAX_REAL}) {
            Smile moved = s;
            moved.forward = std::nextafter(s.forward, towards);
            largest = std::max(largest, std::fabs(f(*make(moved), strike) - value));
            moved = s;
            moved.volatility = std::nextafter(s.volatility, towards);
            largest = std::max(largest, std::fabs(f(*make(moved), strike) - value));
            const Real k = std::nextafter(strike, towards);
            // the lowest strike cannot be lowered
            if (strike != -s.shift || k > strike)
                largest = std::max(largest, std::fabs(f(*make(s), k) - value));
        }
        return largest;
    }

    void add(ReferenceWriter& out, const Smile& s, Real strike, Real gap) {
        const bool given = gap != Null<Real>();
        const auto section = make(s);
        const Quantity call = [&](const SmileSection& x, Real k) {
            return given ? x.digitalOptionPrice(k, Option::Call, 0.9, gap) : x.digitalOptionPrice(k, Option::Call, 0.9);
        };
        const Quantity put = [&](const SmileSection& x, Real k) {
            return given ? x.digitalOptionPrice(k, Option::Put, 0.9, gap) : x.digitalOptionPrice(k, Option::Put, 0.9);
        };
        const Quantity density = [&](const SmileSection& x, Real k) {
            return given ? x.density(k, 0.9, gap) : x.density(k, 0.9);
        };
        json inputs = {{"kind", s.kind}, {"forward", s.forward}, {"volatility", s.volatility}, {"shift", s.shift},
                       {"strike", strike}};
        if (given)
            inputs["gap"] = gap;
        json expected;
        const std::pair<std::string, Quantity> all[] = {{"call", call}, {"put", put}, {"density", density}};
        for (const auto& q : all)
            expected[q.first] = {{"value", q.second(*section, strike)}, {"change", change(s, strike, q.second)}};
        std::ostringstream name;
        name << s.kind << "/" << s.forward << "/" << strike;
        if (given)
            name << "/" << gap;
        out.addCase(name.str(), inputs, expected);
    }
}

int main() {
    ReferenceWriter out("termstructures/volatility/smile_section_gaps", QL_VERSION, "smile_section_gaps_probe");
    const Real none = Null<Real>();

    // the levels of testDigitalOptionPriceAtLargeStrikes and testDensityAtLargeStrikes, and around them
    for (const Real level : {1.0e2, 1.0e3, 2.5e3, 5.0e3, 3.8e4, 1.0e5, 1.2e5, 1.0e6, 1.0e9, 1.0e11}) {
        const Smile s = {"interpolated", level, 0.20, 0.0};
        for (const Real moneyness : {0.7, 1.0, 1.25})
            add(out, s, moneyness * level, none);
        for (const Real gap : {1.0e-3 * level, 0.1 * level})
            add(out, s, level, gap);
        add(out, s, level, 1.0e-7);
    }
    // rates, with a shift and with normal volatilities
    const Smile plain = {"lognormal", 0.03, 0.25, 0.0}, shifted = {"lognormal", 0.01, 0.30, 0.02}, normal = {"normal", 0.01, 0.008, 0.0};
    for (const Real strike : {0.0, 1.0e-6, 0.02, 0.03, 0.05})
        add(out, plain, strike, none);
    for (const Real strike : {-0.02, -0.02 + 1.0e-6, -0.005, 0.0, 0.01, 0.03})
        add(out, shifted, strike, none);
    for (const Real strike : {-0.03, -0.01, 0.0, 0.01, 0.02})
        add(out, normal, strike, none);
    // the width follows the size of the strike, also of a negative one
    const Smile large = {"normal", -3.0e4, 5.0e3, 0.0};
    for (const Real strike : {-4.0e4, -3.0e4, -1.0e2, 0.0})
        add(out, large, strike, none);
    out.write();
    return 0;
}
