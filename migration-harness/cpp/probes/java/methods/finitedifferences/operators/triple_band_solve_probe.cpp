// migration-harness/cpp/probes/java/methods/finitedifferences/operators/triple_band_solve_probe.cpp
// Solving with the derivative operators along either direction, also where a pivot of the elimination is zero.

#include <ql/version.hpp>
#include <ql/methods/finitedifferences/meshers/fdmmeshercomposite.hpp>
#include <ql/methods/finitedifferences/meshers/uniform1dmesher.hpp>
#include <ql/methods/finitedifferences/operators/fdmlinearoplayout.hpp>
#include <ql/methods/finitedifferences/operators/firstderivativeop.hpp>
#include <ql/methods/finitedifferences/operators/secondderivativeop.hpp>
#include <sstream>
#include "../../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("methods/finitedifferences/operators/triple_band_solve", QL_VERSION, "triple_band_solve_probe");
    const auto mesher = ext::make_shared<FdmMesherComposite>(ext::make_shared<Uniform1dMesher>(0.0, 1.0, 5),
                                                             ext::make_shared<Uniform1dMesher>(-1.0, 1.0, 5));
    Array rhs(mesher->layout()->size());
    for (Size i = 0; i < rhs.size(); ++i)
        rhs[i] = 1.0 + 0.5 * i - 0.03 * i * i;

    // The steps are 1/4 and 1/2. For the first derivative a = step gives a first pivot of zero with b = 1, for the second
    // derivative a = step^2 / 2 gives a second one; without b every row at the border of the second derivative is zero.
    for (Size direction : {0, 1})
        for (const std::string derivative : {"first", "second"})
            for (const auto& [a, b] : std::vector<std::pair<Real, Real>>{
                     {-0.01, 1.0}, {0.25, 1.0}, {0.5, 1.0}, {0.03125, 1.0}, {0.125, 1.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 2.0}}) {
                json expected;
                try {
                    const TripleBandLinearOp op = derivative == "first"
                                                      ? TripleBandLinearOp(FirstDerivativeOp(direction, mesher))
                                                      : TripleBandLinearOp(SecondDerivativeOp(direction, mesher));
                    expected = json::array();
                    for (Real x : op.solve_splitting(rhs, a, b))
                        expected.push_back(x);
                } catch (const std::exception& e) {
                    expected = e.what();
                }
                std::ostringstream name;
                name << derivative << " derivative, direction " << direction << ", a = " << a << ", b = " << b;
                out.addCase(name.str(), {{"direction", direction}, {"derivative", derivative}, {"a", a}, {"b", b}}, expected);
            }
    out.write();
    return 0;
}
