// migration-harness/cpp/probes/pricingengines/vanilla/option_results.hpp
// Everything a VanillaOption reports, for probes that compare a whole engine and not only its value.

#ifndef JQUANTLIB_HARNESS_OPTION_RESULTS_HPP
#define JQUANTLIB_HARNESS_OPTION_RESULTS_HPP

#include <ql/instruments/vanillaoption.hpp>
#include <cmath>
#include "../../common.hpp"

namespace jqml_harness {

// JSON has no NaN; "absent" is a result that the engine does not provide
template <class F> json optionResult(F f) {
    try {
        const QuantLib::Real x = f();
        if (std::isnan(x))
            return "NaN";
        if (std::isinf(x))
            return x > 0 ? "Infinity" : "-Infinity";
        return x;
    } catch (const std::exception&) {
        return "absent";
    }
}

inline json optionResults(const QuantLib::VanillaOption& o) {
    try {
        o.NPV();
    } catch (const std::exception&) {
        return json{{"throws", true}};
    }
    return json{{"npv", optionResult([&] { return o.NPV(); })},
                {"delta", optionResult([&] { return o.delta(); })},
                {"gamma", optionResult([&] { return o.gamma(); })},
                {"theta", optionResult([&] { return o.theta(); })},
                {"vega", optionResult([&] { return o.vega(); })},
                {"rho", optionResult([&] { return o.rho(); })},
                {"dividend_rho", optionResult([&] { return o.dividendRho(); })},
                {"delta_forward", optionResult([&] { return o.deltaForward(); })},
                {"elasticity", optionResult([&] { return o.elasticity(); })},
                {"theta_per_day", optionResult([&] { return o.thetaPerDay(); })},
                {"strike_sensitivity", optionResult([&] { return o.strikeSensitivity(); })},
                {"itm_cash_probability", optionResult([&] { return o.itmCashProbability(); })}};
}

} // namespace jqml_harness

#endif
