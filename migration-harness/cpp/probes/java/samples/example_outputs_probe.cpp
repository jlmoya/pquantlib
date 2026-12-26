// migration-harness/cpp/probes/java/samples/example_outputs_probe.cpp
// What the examples of QuantLib print, line by line. The sources are those of the submodule, unchanged; each one gets a
// namespace of its own. The headers which they include are read before, so that nothing of them falls into the namespace.
// The first case is a sample of the ports only, with the market and the options of the EquityOption example.

#include <ql/quantlib.hpp>
#include <ql/version.hpp>
#include <iostream>
#include <sstream>
#include <vector>
#include "../common.hpp"

#define main example
namespace replication {
#include <Examples/Replication/Replication.cpp>
}
namespace bermudan_swaption {
#include <Examples/BermudanSwaption/BermudanSwaption.cpp>
}
namespace equity_option {
#include <Examples/EquityOption/EquityOption.cpp>
}
namespace bonds {
#include <Examples/Bonds/Bonds.cpp>
}
namespace fra {
#include <Examples/FRA/FRA.cpp>
}
namespace repo {
#include <Examples/Repo/Repo.cpp>
}
// This one starts from the date of today. Here that is always 16 September 2015.
namespace convertible_bonds {
struct Date : QuantLib::Date {
    using QuantLib::Date::Date;
    Date(const QuantLib::Date& d) : QuantLib::Date(d) {}
    static Date todaysDate() { return Date(16, QuantLib::September, 2015); }
};
#include <Examples/ConvertibleBonds/ConvertibleBonds.cpp>
}
namespace asian_option {
#include <Examples/AsianOption/AsianOption.cpp>
}
namespace callable_bonds {
#include <Examples/CallableBonds/CallableBonds.cpp>
}
namespace cvairs {
#include <Examples/CVAIRS/CVAIRS.cpp>
}
namespace basket_losses {
#include <Examples/BasketLosses/BasketLosses.cpp>
}
namespace latent_model {
#include <Examples/LatentModel/LatentModel.cpp>
}
namespace multidim_integral {
#include <Examples/MultidimIntegral/MultidimIntegral.cpp>
}
#undef main

using namespace jqml_harness;

namespace {

    /** Runs an example as if it were the only one of the process and stores its output. */
    void record(ReferenceWriter& out, const std::string& name, int (*example)(int, char**)) {
        const QuantLib::SavedSettings settings;
        QuantLib::IndexManager::instance().clearHistories();
        std::ostringstream text;
        const std::ios standard(nullptr);
        std::cout.copyfmt(standard);
        std::streambuf* const console = std::cout.rdbuf(text.rdbuf());
        const int status = example(0, nullptr);
        std::cout.rdbuf(console);
        std::cout.copyfmt(standard);
        if (status != 0)
            throw std::runtime_error(name + " failed");

        std::vector<std::string> lines;
        std::istringstream in(text.str());
        for (std::string line; std::getline(in, line);)
            lines.push_back(line);
        out.addCase(name, {}, lines);
    }

    void coxRossWithHullWhite(ReferenceWriter& out) {
        using namespace QuantLib;
        const SavedSettings settings;
        const Date settlementDate(17, May, 1998), maturity(17, May, 1999);
        Settings::instance().evaluationDate() = Date(15, May, 1998);
        const DayCounter dayCounter = Actual365Fixed();
        const Handle<YieldTermStructure> rates(ext::make_shared<FlatForward>(settlementDate, 0.06, dayCounter));
        const Handle<YieldTermStructure> dividends(ext::make_shared<FlatForward>(settlementDate, 0.00, dayCounter));
        const auto process = ext::make_shared<BlackScholesMertonProcess>(
            makeQuoteHandle(36.0), dividends, rates,
            Handle<BlackVolTermStructure>(
                ext::make_shared<BlackConstantVol>(settlementDate, TARGET(), 0.20, dayCounter)));
        const auto payoff = ext::make_shared<PlainVanillaPayoff>(Option::Put, 40.0);
        std::vector<Date> dates;
        for (Integer i = 1; i <= 4; i++)
            dates.push_back(settlementDate + 3 * i * Months);
        VanillaOption european(payoff, ext::make_shared<EuropeanExercise>(maturity));
        VanillaOption bermudan(payoff, ext::make_shared<BermudanExercise>(dates));
        VanillaOption american(payoff, ext::make_shared<AmericanExercise>(settlementDate, maturity));
        json expected = json::array();
        for (VanillaOption* option : {&european, &bermudan, &american}) {
            option->setPricingEngine(
                ext::make_shared<BinomialVanillaEngine<ExtendedCoxRossRubinstein>>(process, 801));
            expected.push_back(option->NPV());
        }
        european.setPricingEngine(ext::make_shared<AnalyticBSMHullWhiteEngine>(
            0.0, process, ext::make_shared<HullWhite>(rates, 0.1, 0.01)));
        expected.push_back(european.NPV());
        out.addCase("CoxRossWithHullWhite", {}, expected);
    }
}

int main() {
    ReferenceWriter out("java/samples/example/outputs", QL_VERSION, "example_outputs_probe");
    coxRossWithHullWhite(out);  // first: BasketLosses leaves observers behind that refuse this evaluation date
    record(out, "Replication", replication::example);
    record(out, "BermudanSwaption", bermudan_swaption::example);
    record(out, "EquityOption", equity_option::example);
    record(out, "Bonds", bonds::example);
    record(out, "FRA", fra::example);
    record(out, "Repo", repo::example);
    record(out, "ConvertibleBonds", convertible_bonds::example);
    record(out, "AsianOption", asian_option::example);
    record(out, "CallableBonds", callable_bonds::example);
    record(out, "CVAIRS", cvairs::example);
    record(out, "BasketLosses", basket_losses::example);
    record(out, "LatentModel", latent_model::example);
    record(out, "MultidimIntegral", [](int, char**) { return multidim_integral::example(); });
    out.write();
    return 0;
}
