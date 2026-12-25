// migration-harness/cpp/probes/math/randomnumbers/rng_traits_probe.cpp
// First two sequences of the generators that the random-number traits build, with the default inverse cumulative
// function and with one set by the user.

#include <ql/version.hpp>
#include <ql/math/randomnumbers/lecuyeruniformrng.hpp>
#include <ql/math/randomnumbers/rngtraits.hpp>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    template <class Traits>
    void add(ReferenceWriter& out, const std::string& name, Size dimension, BigNatural seed) {
        typename Traits::rsg_type rsg = Traits::make_sequence_generator(dimension, seed);
        const std::vector<Real> first = rsg.nextSequence().value;
        const auto second = rsg.nextSequence();
        out.addCase(name, json{{"dimension", dimension}, {"seed", seed}},
                    json{{"dimension", rsg.dimension()},
                         {"allows_error_estimate", int(Traits::allowsErrorEstimate) != 0},
                         {"first", first},
                         {"second", second.value},
                         {"weight", second.weight}});
    }
}

int main() {
    ReferenceWriter out("math/randomnumbers/rng_traits", QL_VERSION, "rng_traits_probe");

    add<PseudoRandom>(out, "PseudoRandom", 100, 1234);
    PseudoRandom::icInstance = ext::make_shared<InverseCumulativeNormal>(1.0, 2.0);
    add<PseudoRandom>(out, "PseudoRandom/custom", 100, 1234);
    PseudoRandom::icInstance.reset();

    add<PoissonPseudoRandom>(out, "PoissonPseudoRandom", 100, 1234);
    PoissonPseudoRandom::icInstance = ext::make_shared<InverseCumulativePoisson>(4.0);
    add<PoissonPseudoRandom>(out, "PoissonPseudoRandom/custom", 100, 1234);
    PoissonPseudoRandom::icInstance.reset();

    add<LowDiscrepancy>(out, "LowDiscrepancy", 7, 1234);
    LowDiscrepancy::icInstance = ext::make_shared<InverseCumulativeNormal>(1.0, 2.0);
    add<LowDiscrepancy>(out, "LowDiscrepancy/custom", 7, 1234);
    LowDiscrepancy::icInstance.reset();

    typedef GenericPseudoRandom<LecuyerUniformRng, InverseCumulativeNormal> Lecuyer;
    add<Lecuyer>(out, "Lecuyer", 7, 1234);
    Lecuyer::icInstance = ext::make_shared<InverseCumulativeNormal>(1.0, 2.0);
    add<Lecuyer>(out, "Lecuyer/custom", 7, 1234);

    typedef GenericLowDiscrepancy<SobolRsg, InverseCumulativePoisson> PoissonSobol;
    add<PoissonSobol>(out, "PoissonSobol", 7, 1234);
    PoissonSobol::icInstance = ext::make_shared<InverseCumulativePoisson>(4.0);
    add<PoissonSobol>(out, "PoissonSobol/custom", 7, 1234);

    out.write();
    return 0;
}
