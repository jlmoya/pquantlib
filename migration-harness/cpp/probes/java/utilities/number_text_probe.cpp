// migration-harness/cpp/probes/utilities/number_text_probe.cpp
// How C++ streams print a number, which is what the messages of QuantLib's errors contain: by default, with
// std::scientific, with 12 and 16 digits, and as a rate. A case is a number; its texts are expected. The last case has two vectors.

#include <ql/version.hpp>
#include <ql/qldefines.hpp>
#include <ql/utilities/dataformatters.hpp>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("utilities/number_text", QL_VERSION, "number_text_probe");
    const std::vector<double> numbers = {
        0.0, -0.0, 1.0, -1.0, 0.5, 0.1, 1.0 / 3.0, -2.0 / 3.0, 100.0, 1100.0, 99999.0, 100000.0, 999999.0, 999999.4,
        999999.5, 1000000.0, 1234567.0, 123456.5, 123457.5, 0.0001, 0.00012345678, 0.00009999995, 0.000099999949,
        0.00001, 1.0e-12, 2.220446049250313e-16, -0.0136986301369863, 1.5e10, 1.0e100, 1.234567e-100, 1.0e-300,
        4.9e-324, 1.7976931348623157e308, 0.99999949, 0.9999995, 0.00795508112, 2.5, 1.0000005, 1.0000015, 262144.5};
    for (const double x : numbers) {
        std::ostringstream name, plain, scientific, rate, digits12, digits16;
        name << std::setprecision(17) << x;
        plain << x;
        scientific << std::scientific << x;
        rate << io::rate(x);
        digits12 << std::setprecision(12) << x;
        digits16 << std::setprecision(16) << x;
        out.addCase(name.str(), {{"number", x}}, {{"plain", plain.str()}, {"scientific", scientific.str()}, {"rate", rate.str()},
                                                  {"digits12", digits12.str()}, {"digits16", digits16.str()}});
    }
    const double infinity = std::numeric_limits<double>::infinity();
    std::ostringstream a, b, c;
    a << infinity;
    b << -infinity;
    c << std::numeric_limits<double>::quiet_NaN();
    out.addCase("special", json::object(), {a.str(), b.str(), c.str()});
    std::ostringstream none, several;
    none << io::sequence(std::vector<Real>());
    several << io::sequence(std::vector<Real>{1.0, 0.25, 1.0 / 3.0});
    out.addCase("sequence", json::object(), {none.str(), several.str()});
    out.write();
    return 0;
}
