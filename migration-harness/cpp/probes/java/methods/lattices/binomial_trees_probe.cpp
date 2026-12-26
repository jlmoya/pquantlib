// migration-harness/cpp/probes/methods/lattices/binomial_trees_probe.cpp
// Nodes and probabilities of the binomial trees and of the extended ones, for odd and even numbers of steps and for
// parameters that some trees refuse.

#include <ql/version.hpp>
#include <ql/experimental/lattices/extendedbinomialtree.hpp>
#include <ql/methods/lattices/binomialtree.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <cmath>
#include <sstream>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct Case {
        Rate q, r;
        Volatility vol;
        Time end;
        Size steps;
        Real strike;
    };

    const Date today(15, June, 2026);

    json number(Real x) {
        if (std::isnan(x))
            return "NaN";
        if (std::isinf(x))
            return x > 0 ? "Infinity" : "-Infinity";
        return x;
    }

    template <class T> void add(ReferenceWriter& out, const std::string& tree, const Case& c) {
        const auto process = ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, c.q, Actual365Fixed())),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, c.r, Actual365Fixed())),
            Handle<BlackVolTermStructure>(
                ext::make_shared<BlackConstantVol>(today, NullCalendar(), c.vol, Actual365Fixed())));
        json expected;
        try {
            const T t(process, c.end, c.steps, c.strike);
            json nodes = json::array();
            for (Size i = 0; i <= c.steps; ++i)
                for (Size j = 0; j < t.size(i); ++j)
                    nodes.push_back(number(t.underlying(i, j)));
            expected = {{"down", number(t.probability(0, 0, 0))}, {"up", number(t.probability(0, 0, 1))},
                        {"nodes", nodes}};
        } catch (const std::exception& e) {
            expected = {{"throws", e.what()}};
        }
        std::ostringstream name;
        name << tree << "/q" << c.q << "/r" << c.r << "/v" << c.vol << "/t" << c.end << "/n" << c.steps << "/k"
             << c.strike;
        out.addCase(name.str(),
                    json{{"tree", tree}, {"q", c.q}, {"r", c.r}, {"vol", c.vol}, {"end", c.end},
                         {"steps", c.steps}, {"strike", c.strike}},
                    expected);
    }

}

int main() {
    ReferenceWriter out("methods/lattices/binomial_trees", QL_VERSION, "binomial_trees_probe");
    Settings::instance().evaluationDate() = today;

    std::vector<Case> cases;
    for (Size steps : {1, 2, 5, 6})
        for (Real strike : {80.0, 100.0, 130.0}) {
            cases.push_back({0.01, 0.06, 0.20, 1.0, steps, strike});
            cases.push_back({0.06, 0.01, 0.35, 0.4, steps, strike});
        }
    for (Size steps : {3, 4}) {
        cases.push_back({0.0, 0.05, 0.0, 1.0, steps, 100.0});  // no volatility: an infinite probability
        cases.push_back({0.03, 0.03, 0.0, 1.0, steps, 100.0}); // no drift either: 0/0
        cases.push_back({0.0, 1.5, 0.1, 1.0, steps, 100.0});   // the drift of a step exceeds its volatility
        cases.push_back({1.5, 0.0, 0.1, 1.0, steps, 100.0});
        cases.push_back({0.01, 0.06, 0.2, 1.0, steps, 0.0});
        cases.push_back({0.01, 0.06, 0.2, 1.0, steps, -5.0});
    }
    for (const auto& c : cases) {
        add<JarrowRudd>(out, "JarrowRudd", c);
        add<CoxRossRubinstein>(out, "CoxRossRubinstein", c);
        add<AdditiveEQPBinomialTree>(out, "AdditiveEQPBinomialTree", c);
        add<Trigeorgis>(out, "Trigeorgis", c);
        add<Tian>(out, "Tian", c);
        add<LeisenReimer>(out, "LeisenReimer", c);
        add<Joshi4>(out, "Joshi4", c);
        add<ExtendedJarrowRudd>(out, "ExtendedJarrowRudd", c);
        add<ExtendedCoxRossRubinstein>(out, "ExtendedCoxRossRubinstein", c);
        add<ExtendedAdditiveEQPBinomialTree>(out, "ExtendedAdditiveEQPBinomialTree", c);
        add<ExtendedTrigeorgis>(out, "ExtendedTrigeorgis", c);
        add<ExtendedTian>(out, "ExtendedTian", c);
        add<ExtendedLeisenReimer>(out, "ExtendedLeisenReimer", c);
        add<ExtendedJoshi4>(out, "ExtendedJoshi4", c);
    }
    out.write();
    return 0;
}
