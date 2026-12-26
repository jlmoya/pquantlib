// migration-harness/cpp/probes/java/experimental/processes/kluge_moments_probe.cpp
// ExtOUWithJumpsProcess and KlugeExtOUProcess: initial values, drift, diffusion and one step of a path, with and
// without a jump, and for parameters that make no sense.
//
// The diffusion of KlugeExtOUProcess is not here: klugeextouprocess.cpp:68-69 writes behind the end of the matrix.

#include "../../common.hpp"
#include <ql/experimental/processes/extendedornsteinuhlenbeckprocess.hpp>
#include <ql/experimental/processes/extouwithjumpsprocess.hpp>
#include <ql/experimental/processes/klugeextouprocess.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using jqml_harness::json;

namespace {
    json numbers(const Array& a) { return std::vector<Real>(a.begin(), a.end()); }

    json rows(const Matrix& m) {
        json r = json::array();
        for (Size i = 0; i < m.rows(); ++i)
            r.push_back(std::vector<Real>(m.row_begin(i), m.row_end(i)));
        return r;
    }

    Real level(Time t) { return 3.0 + 0.4 * t; }

    const std::vector<std::vector<Real>> draws{
        {0.3, 0.2, -0.4, 0.9}, {-1.2, 1.6, 0.7, -0.5}, {0.0, 9.0, -9.0, 0.0}, {2.1, -9.0, 0.0, 1.3}, {-0.4, 2.5, 9.0, -2.0}};
}

int main() {
    jqml_harness::ReferenceWriter out("experimental/processes/kluge/moments", QL_VERSION, "kluge_moments_probe");
    struct Parameters { std::string name; Real beta, intensity, eta, rho; };
    const std::vector<Parameters> all{{"usual", 5.0, 4.0, 2.5, 0.7},
                                      {"no jumps", 5.0, 0.0, 2.5, -0.4},
                                      {"negative beta", -1.0, 4.0, 2.5, 1.0},
                                      {"negative intensity", 5.0, -4.0, 2.5, 0.2},
                                      {"no jump size", 5.0, 40.0, 0.0, 0.2},
                                      {"negative eta", 5.0, 40.0, -2.5, 0.2},
                                      {"correlation above one", 5.0, 4.0, 2.5, 1.5}};
    for (const auto& p : all) {
        const auto ou = ext::make_shared<ExtendedOrnsteinUhlenbeckProcess>(1.2, 0.6, 3.1, level);
        const auto kluge = ext::make_shared<ExtOUWithJumpsProcess>(ou, 0.25, p.beta, p.intensity, p.eta);
        const KlugeExtOUProcess both(p.rho, kluge, ext::make_shared<ExtendedOrnsteinUhlenbeckProcess>(
                                                       0.8, 0.35, 2.7, level, ExtendedOrnsteinUhlenbeckProcess::Trapezodial));
        const Array x{3.4, 0.6, 2.2};
        json steps = json::array();
        for (const auto& d : draws)
            for (Time dt : {0.01, 0.5}) {
                const Array dw(d.begin(), d.end());
                steps.push_back({{"dw", d}, {"dt", dt},
                                 {"kluge", numbers(kluge->evolve(0.75, x, dt, dw))},
                                 {"both", numbers(both.evolve(0.75, x, dt, dw))}});
            }
        out.addCase(p.name,
                    {{"beta", p.beta}, {"jump_intensity", p.intensity}, {"eta", p.eta}, {"rho", p.rho}, {"x", numbers(x)}},
                    {{"size", {kluge->size(), both.size()}},
                     {"factors", {kluge->factors(), both.factors()}},
                     {"initial_values", {numbers(kluge->initialValues()), numbers(both.initialValues())}},
                     {"drift", {numbers(kluge->drift(0.75, x)), numbers(both.drift(0.75, x))}},
                     {"diffusion", rows(kluge->diffusion(0.75, x))},
                     {"steps", steps}});
    }
    out.write();
    return 0;
}
