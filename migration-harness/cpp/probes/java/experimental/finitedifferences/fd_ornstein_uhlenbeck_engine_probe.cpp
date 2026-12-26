// migration-harness/cpp/probes/java/experimental/finitedifferences/fd_ornstein_uhlenbeck_engine_probe.cpp
// Options on an Ornstein-Uhlenbeck process: every exercise, dividends, grids, damping steps and schemes.

#include <ql/version.hpp>
#include <ql/cashflows/dividend.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/finitedifferences/fdornsteinuhlenbeckvanillaengine.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/processes/ornsteinuhlenbeckprocess.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/experimental/finitedifferences/fd/ornstein/uhlenbeck/engine", QL_VERSION,
                        "fd_ornstein_uhlenbeck_engine_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto curve = ext::make_shared<FlatForward>(today, 0.05, Actual365Fixed());
    const auto process = ext::make_shared<OrnsteinUhlenbeckProcess>(1.0, 20.0, 100.0, 105.0);
    const DividendSchedule dividends = {ext::make_shared<FixedDividend>(4.0, today + 182),
                                        ext::make_shared<FractionalDividend>(0.02, 100.0, today + 270),
                                        ext::make_shared<FixedDividend>(4.0, today + 400)};
    const std::vector<std::pair<std::string, ext::shared_ptr<Exercise> > > exercises = {
        {"european", ext::make_shared<EuropeanExercise>(today + 365)},
        {"american", ext::make_shared<AmericanExercise>(today, today + 365)},
        {"bermudan", ext::make_shared<BermudanExercise>(std::vector<Date>{today + 100, today + 230, today + 365})}};
    const std::vector<std::pair<std::string, ext::shared_ptr<StrikedTypePayoff> > > payoffs = {
        {"call", ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0)},
        {"put", ext::make_shared<PlainVanillaPayoff>(Option::Put, 95.0)},
        {"digital", ext::make_shared<CashOrNothingPayoff>(Option::Put, 98.0, 10.0)}};
    const std::vector<std::pair<std::string, ext::shared_ptr<PricingEngine> > > engines = {
        {"as given", ext::make_shared<FdOrnsteinUhlenbeckVanillaEngine>(process, curve)},
        {"dividends", ext::make_shared<FdOrnsteinUhlenbeckVanillaEngine>(process, curve, dividends)},
        {"dividends and grid", ext::make_shared<FdOrnsteinUhlenbeckVanillaEngine>(process, curve, dividends, 50, 60, 3,
                                                                                 0.001)},
        {"Hundsdorfer", ext::make_shared<FdOrnsteinUhlenbeckVanillaEngine>(process, curve, 40, 80, 2, 1.0e-5,
                                                                          FdmSchemeDesc::Hundsdorfer())}};
    for (const auto& exercise : exercises) {
        for (const auto& payoff : payoffs) {
            VanillaOption option(payoff.second, exercise.second);
            for (const auto& engine : engines) {
                option.setPricingEngine(engine.second);
                out.addCase(exercise.first + "/" + payoff.first + "/" + engine.first, json::object(),
                            {option.NPV(), option.delta(), option.gamma(), option.theta()});
            }
        }
    }
    out.write();
    return 0;
}
