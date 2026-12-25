// migration-harness/cpp/probes/models/marketmodels/one_step_optionlets_probe.cpp
// The simulations of testOneStepForwardsAndOptionlets and testOneStepNormalForwardsAndOptionlets in marketmodel.cpp:
// means and error estimates of the forwards and optionlets, for each model, measure and evolver.

#include <ql/version.hpp>
#include <ql/instruments/payoffs.hpp>
#include <ql/math/statistics/sequencestatistics.hpp>
#include <ql/models/marketmodels/accountingengine.hpp>
#include <ql/models/marketmodels/browniangenerators/mtbrowniangenerator.hpp>
#include <ql/models/marketmodels/correlations/expcorrelations.hpp>
#include <ql/models/marketmodels/correlations/timehomogeneousforwardcorrelation.hpp>
#include <ql/models/marketmodels/evolutiondescription.hpp>
#include <ql/models/marketmodels/evolvers/lognormalfwdrateballand.hpp>
#include <ql/models/marketmodels/evolvers/lognormalfwdrateipc.hpp>
#include <ql/models/marketmodels/evolvers/lognormalfwdratepc.hpp>
#include <ql/models/marketmodels/evolvers/normalfwdratepc.hpp>
#include <ql/models/marketmodels/models/abcdvol.hpp>
#include <ql/models/marketmodels/models/flatvol.hpp>
#include <ql/models/marketmodels/products/multiproductcomposite.hpp>
#include <ql/models/marketmodels/products/onestep/onestepforwards.hpp>
#include <ql/models/marketmodels/products/onestep/onestepoptionlets.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/simpledaycounter.hpp>
#include <ql/time/schedule.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("models/marketmodels/one_step_optionlets", QL_VERSION, "one_step_optionlets_probe");
    const Date today(15, January, 2026);
    const Size paths = 1023;

    const Schedule dates(today, today + 5 * Years, Period(Semiannual), NullCalendar(), Following, Following,
                         DateGeneration::Backward, false);
    std::vector<Time> rateTimes(dates.size() - 1);
    for (Size i = 1; i < dates.size(); ++i)
        rateTimes[i - 1] = SimpleDayCounter().yearFraction(today, dates[i]);
    const std::vector<Time> paymentTimes(rateTimes.begin() + 1, rateTimes.end());
    const Size n = paymentTimes.size();
    const std::vector<Volatility> mktVols{0.15541283, 0.18719678, 0.20890740, 0.22318179, 0.23212717,
                                          0.23731450, 0.23988649, 0.24066384, 0.24023111};
    std::vector<Real> accruals(n), forwards(n), strikes(n), normalVols(n);
    std::vector<DiscountFactor> discounts(n + 1, 0.95);
    std::vector<ext::shared_ptr<Payoff>> payoffs(n);
    for (Size i = 0; i < n; ++i) {
        accruals[i] = rateTimes[i + 1] - rateTimes[i];
        forwards[i] = 0.03 + 0.0010 * i;
        strikes[i] = forwards[i] + 0.01;
        normalVols[i] = mktVols[i] * forwards[i];
        discounts[i + 1] = discounts[i] / (1.0 + forwards[i] * accruals[i]);
        payoffs[i] = ext::make_shared<PlainVanillaPayoff>(Option::Call, forwards[i]);
    }

    MultiProductComposite product;
    product.add(OneStepForwards(rateTimes, accruals, paymentTimes, strikes));
    product.add(OneStepOptionlets(rateTimes, accruals, paymentTimes, payoffs));
    product.finalize();
    const EvolutionDescription evolution = product.evolution();
    const auto corr = ext::make_shared<TimeHomogeneousForwardCorrelation>(
        exponentialCorrelations(evolution.rateTimes(), 0.5, 0.2), evolution.rateTimes());
    const std::vector<Spread> displacements(n, 0.0);

    for (const std::string evolverName : {"Pc", "Balland", "Ipc", "NormalPc"})
        for (const std::string modelName : {"Flat", "Abcd"})
            for (const std::string measure : {"MoneyMarket", "Terminal"}) {
                const auto numeraires =
                    measure == "Terminal" ? terminalMeasure(evolution) : moneyMarketMeasure(evolution);
                // the C++ tests leave these evolvers out for other measures
                if (!isInTerminalMeasure(evolution, numeraires) && (evolverName == "Ipc" || evolverName == "NormalPc"))
                    continue;
                const auto& vols = evolverName == "NormalPc" ? normalVols : mktVols;
                ext::shared_ptr<MarketModel> model;
                if (modelName == "Flat")
                    model = ext::make_shared<FlatVol>(vols, corr, evolution, n, forwards, displacements);
                else
                    model = ext::make_shared<AbcdVol>(0.0, 0.0, 1.0, 1.0, vols, corr, evolution, n, forwards,
                                                      displacements);
                const MTBrownianGeneratorFactory factory(42);
                ext::shared_ptr<MarketModelEvolver> evolver;
                if (evolverName == "Pc")
                    evolver = ext::make_shared<LogNormalFwdRatePc>(model, factory, numeraires);
                else if (evolverName == "Balland")
                    evolver = ext::make_shared<LogNormalFwdRateBalland>(model, factory, numeraires);
                else if (evolverName == "Ipc")
                    evolver = ext::make_shared<LogNormalFwdRateIpc>(model, factory, numeraires);
                else
                    evolver = ext::make_shared<NormalFwdRatePc>(model, factory, numeraires);

                AccountingEngine engine(evolver, product, discounts[evolver->numeraires().front()]);
                SequenceStatisticsInc stats(product.numberOfProducts());
                engine.multiplePathValues(stats, paths);
                out.addCase(evolverName + "/" + modelName + "/" + measure,
                            json{{"evolver", evolverName}, {"model", modelName}, {"measure", measure},
                                 {"paths", paths}, {"date", "2026-01-15"}},
                            json{{"means", stats.mean()}, {"error_estimates", stats.errorEstimate()}});
            }
    out.write();
    return 0;
}
