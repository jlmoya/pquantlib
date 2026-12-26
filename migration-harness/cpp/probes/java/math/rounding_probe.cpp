// migration-harness/cpp/probes/java/math/rounding_probe.cpp
// Every kind of Rounding for amounts beyond the range of an int, for all precisions of its table of powers and for some outside of it.

#include "../common.hpp"
#include <ql/math/rounding.hpp>
#include <ql/version.hpp>
#include <cmath>

using namespace QuantLib;
using jqml_harness::json;

namespace {

    json number(Real x) {
        if (std::isnan(x))
            return "NaN";
        if (std::isinf(x))
            return x > 0.0 ? "Infinity" : "-Infinity";
        return x;
    }

}

int main() {
    jqml_harness::ReferenceWriter out("math/rounding", QL_VERSION, "rounding_probe");
    const std::vector<std::pair<std::string, Rounding::Type>> types{
        {"Up", Rounding::Up}, {"Down", Rounding::Down}, {"Closest", Rounding::Closest},
        {"Floor", Rounding::Floor}, {"Ceiling", Rounding::Ceiling}};
    const std::vector<Real> values{0.0, 0.035, 0.86313513, -7.64555346, 21474836.47, 21474836.485, 30000000.126, -30000000.126,
                                   1234567890.12345, 9.87654321e15, -1.5e18, 1e300};
    for (const auto& [name, type] : types)
        for (const Integer digit : {5, 1})
            for (Integer precision = -1; precision <= 33; ++precision) {
                json rounded = json::array();
                for (const Real v : values)
                    rounded.push_back(number(Rounding(precision, type, digit)(v)));
                out.addCase(name + ", digit " + std::to_string(digit) + ", precision " + std::to_string(precision),
                            {{"type", name}, {"digit", digit}, {"precision", precision}, {"values", values}}, rounded);
            }
    out.write();
    return 0;
}
