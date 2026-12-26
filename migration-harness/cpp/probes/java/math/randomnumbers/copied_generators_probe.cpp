// migration-harness/cpp/probes/java/math/randomnumbers/copied_generators_probe.cpp
// Every class that is given a generator keeps a copy of it: two of them made from one generator give the same numbers,
// and the generator itself goes on as if they were not there. The three are asked in turn.

#include <ql/experimental/math/claytoncopularng.hpp>
#include <ql/experimental/math/farliegumbelmorgensterncopularng.hpp>
#include <ql/experimental/math/frankcopularng.hpp>
#include <ql/experimental/math/polarstudenttrng.hpp>
#include <ql/math/distributions/normaldistribution.hpp>
#include <ql/math/randomnumbers/boxmullergaussianrng.hpp>
#include <ql/math/randomnumbers/centrallimitgaussianrng.hpp>
#include <ql/math/randomnumbers/inversecumulativerng.hpp>
#include <ql/math/randomnumbers/inversecumulativersg.hpp>
#include <ql/math/randomnumbers/mt19937uniformrng.hpp>
#include <ql/math/randomnumbers/randomizedlds.hpp>
#include <ql/math/randomnumbers/randomsequencegenerator.hpp>
#include <ql/math/randomnumbers/sobolrsg.hpp>
#include <ql/math/randomnumbers/xoshiro256starstaruniformrng.hpp>
#include <ql/math/randomnumbers/zigguratgaussianrng.hpp>
#include <ql/methods/montecarlo/multipathgenerator.hpp>
#include <ql/methods/montecarlo/pathgenerator.hpp>
#include <ql/processes/ornsteinuhlenbeckprocess.hpp>
#include <ql/processes/stochasticprocessarray.hpp>
#include <ql/version.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json numbers(Real x) { return x; }
    json numbers(const std::vector<Real>& x) { return x; }
    json numbers(const Array& x) { return std::vector<Real>(x.begin(), x.end()); }
    json numbers(const Path& path) { return std::vector<Real>(path.begin(), path.end()); }
    json numbers(const MultiPath& paths) {
        json r = json::array();
        for (Size i = 0; i < paths.assetNumber(); ++i)
            r.push_back(numbers(paths[i]));
        return r;
    }

    template <class G>
    auto draw(G& g, int) -> decltype(g.nextSequence(), json()) { return numbers(g.nextSequence().value); }
    template <class G>
    auto draw(G& g, long) -> decltype(g.next(), json()) { return numbers(g.next().value); }

    // the numbers of two objects made from one generator, and those of the generator
    template <class Generator, class Make>
    void compare(ReferenceWriter& out, const std::string& name, Generator generator, const Make& make) {
        draw(generator, 0);
        auto first = make(generator);
        auto second = make(generator);
        json a = json::array(), b = json::array(), c = json::array();
        for (Size i = 0; i < 4; ++i) {
            a.push_back(draw(first, 0));
            b.push_back(draw(second, 0));
            c.push_back(draw(generator, 0));
        }
        out.addCase(name, json::object(), {{"first", a}, {"second", b}, {"generator", c}});
    }
}

int main() {
    ReferenceWriter out("java/math/randomnumbers/copied/generators", QL_VERSION, "copied_generators_probe");
    typedef MersenneTwisterUniformRng Twister;
    typedef RandomSequenceGenerator<Twister> Uniforms;
    typedef InverseCumulativeRsg<Uniforms, InverseCumulativeNormal> Gaussians;
    const Twister twister(42);
    compare(out, "Box-Muller", twister, [](const Twister& g) { return BoxMullerGaussianRng<Twister>(g); });
    compare(out, "central limit", twister, [](const Twister& g) { return CLGaussianRng<Twister>(g); });
    compare(out, "inverse cumulative", twister,
            [](const Twister& g) { return InverseCumulativeRng<Twister, InverseCumulativeNormal>(g); });
    compare(out, "polar Student", twister, [](const Twister& g) { return PolarStudentTRng<Twister>(5.0, g); });
    compare(out, "Clayton", twister, [](const Twister& g) { return ClaytonCopulaRng<Twister>(g, 1.5); });
    compare(out, "Frank", twister, [](const Twister& g) { return FrankCopulaRng<Twister>(g, 1.5); });
    compare(out, "Farlie-Gumbel-Morgenstern", twister,
            [](const Twister& g) { return FarlieGumbelMorgensternCopulaRng<Twister>(g, 0.5); });
    compare(out, "sequence", twister, [](const Twister& g) { return Uniforms(3, g); });
    compare(out, "inverse cumulative sequence", Uniforms(3, twister), [](const Uniforms& g) { return Gaussians(g); });
    compare(out, "randomized Sobol", SobolRsg(3, 42),
            [&](const SobolRsg& g) { return RandomizedLDS<SobolRsg>(g, Uniforms(3, twister)); });
    compare(out, "Sobol, randomized", Uniforms(3, twister),
            [&](const Uniforms& g) { return RandomizedLDS<SobolRsg>(SobolRsg(3, 42), g); });

    const auto process = ext::make_shared<OrnsteinUhlenbeckProcess>(0.5, 0.2, 0.03, 0.05);
    compare(out, "path", Gaussians(Uniforms(3, twister)),
            [&](const Gaussians& g) { return PathGenerator<Gaussians>(process, 1.0, 3, g, true); });
    Matrix correlation(2, 2, 1.0);
    correlation[0][1] = correlation[1][0] = 0.5;
    const auto processes = ext::make_shared<StochasticProcessArray>(
        std::vector<ext::shared_ptr<StochasticProcess1D>>{process, process}, correlation);
    compare(out, "paths", Gaussians(Uniforms(6, twister)),
            [&](const Gaussians& g) { return MultiPathGenerator<Gaussians>(processes, TimeGrid(1.0, 3), g, false); });

    // draws numbers without a name for them, of 64 bits
    {
        Xoshiro256StarStarUniformRng generator(42);
        generator.nextReal();
        const ZigguratGaussianRng<Xoshiro256StarStarUniformRng> first(generator), second(generator);
        json a = json::array(), b = json::array(), c = json::array();
        for (Size i = 0; i < 4; ++i) {
            a.push_back(first.nextReal());
            b.push_back(second.nextReal());
            c.push_back(generator.nextReal());
        }
        out.addCase("ziggurat", json::object(), {{"first", a}, {"second", b}, {"generator", c}});
    }
    out.write();
    return 0;
}
