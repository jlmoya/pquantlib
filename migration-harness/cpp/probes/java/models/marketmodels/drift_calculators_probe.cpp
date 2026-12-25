// migration-harness/cpp/probes/models/marketmodels/drift_calculators_probe.cpp
//
// Drifts of coterminal and constant-maturity swap rates, for several numeraires and first alive rates.

#include <ql/version.hpp>
#include "../../common.hpp"

#include <ql/math/matrix.hpp>
#include <ql/models/marketmodels/curvestates/cmswapcurvestate.hpp>
#include <ql/models/marketmodels/curvestates/coterminalswapcurvestate.hpp>
#include <ql/models/marketmodels/curvestates/lmmcurvestate.hpp>
#include <ql/models/marketmodels/driftcomputation/cmsmmdriftcalculator.hpp>
#include <ql/models/marketmodels/driftcomputation/smmdriftcalculator.hpp>

#include <string>
#include <vector>

using namespace jqml_harness;
using namespace QuantLib;

int main() {
    ReferenceWriter out("models/marketmodels/drift_calculators", QL_VERSION, "drift_calculators_probe");

    const std::vector<Time> rateTimes = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const std::vector<Time> taus(5, 1.0);
    const std::vector<Real> data = {0.10, 0.05, 0.02, 0.01, 0.00,
                                    0.05, 0.12, 0.04, 0.01, 0.00,
                                    0.02, 0.04, 0.10, 0.03, 0.01,
                                    0.01, 0.01, 0.03, 0.08, 0.02,
                                    0.00, 0.00, 0.01, 0.02, 0.07};
    Matrix pseudo(5, 5);
    std::copy(data.begin(), data.end(), pseudo.begin());

    const std::vector<std::vector<Rate>> curves = {{0.05, 0.05, 0.05, 0.05, 0.05}, {0.03, 0.035, 0.04, 0.05, 0.045}};
    const std::vector<std::vector<Spread>> displacements = {{0.0, 0.0, 0.0, 0.0, 0.0}, {0.01, 0.01, 0.02, 0.0, 0.01}};

    for (Size curve = 0; curve < curves.size(); ++curve) {
        const std::vector<Spread>& shifts = displacements[curve];
        for (Size alive : {0, 1, 3}) {
            for (Size numeraire = alive; numeraire <= 5; ++numeraire) {
                const json inputs{{"rates", curves[curve]}, {"displacements", shifts},
                                  {"alive", alive}, {"numeraire", numeraire}};
                const std::string name = std::to_string(curve) + "_" + std::to_string(alive) + "_" +
                                         std::to_string(numeraire);
                std::vector<Real> drifts(5, 0.0);
                // The coterminal calculator exists for the terminal numeraire only.
                if (numeraire == 5) {
                    CoterminalSwapCurveState coterminal(rateTimes);
                    coterminal.setOnCoterminalSwapRates(curves[curve]);
                    SMMDriftCalculator(pseudo, shifts, taus, numeraire, alive).compute(coterminal, drifts);
                    out.addCase("smm_" + name, inputs, drifts);
                }

                const Size spanning = 2;
                LMMCurveState forwards(rateTimes);
                forwards.setOnForwardRates(curves[curve]);
                std::vector<Rate> rates;
                for (Size i = 0; i < 5; ++i)
                    rates.push_back(forwards.cmSwapRate(i, spanning));
                CMSwapCurveState constant(rateTimes, spanning);
                constant.setOnCMSwapRates(rates);
                std::fill(drifts.begin(), drifts.end(), 0.0);
                CMSMMDriftCalculator(pseudo, shifts, taus, numeraire, alive, spanning).compute(constant, drifts);
                out.addCase("cmsmm_" + name, inputs, drifts);
            }
        }
    }
    out.write();
    return 0;
}
