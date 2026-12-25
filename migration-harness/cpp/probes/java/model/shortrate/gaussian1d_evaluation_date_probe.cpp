// migration-harness/cpp/probes/model/shortrate/gaussian1d_evaluation_date_probe.cpp
// Forward and swap rates of a Gaussian one-factor model, frozen and not, while the evaluation date passes the fixing.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("model/shortrate/gaussian1d_evaluation_date", QL_VERSION, "gaussian1d_evaluation_date_probe");
    const Date today(15, January, 2026), fixing(27, January, 2026);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto ibor = ext::make_shared<Euribor6M>(curve);
    const auto swap = ext::make_shared<EuriborSwapIsdaFixA>(5 * Years, curve);
    ibor->addFixing(fixing, 0.051);
    swap->addFixing(fixing, 0.052);
    const auto model = ext::make_shared<Gsr>(curve, std::vector<Date>(), std::vector<Real>(1, 0.01), 0.02);

    json steps = json::array();
    const auto step = [&](const std::string& name) {
        steps.push_back({{"name", name},
                         {"forwardRate", model->forwardRate(fixing, Date(), 0.0, ibor)},
                         {"swapRate", model->swapRate(fixing, 5 * Years, Date(), 0.0, swap)}});
    };
    step("before");
    model->freeze();
    Settings::instance().evaluationDate() = Date(10, February, 2026);
    step("frozen");
    model->unfreeze();
    step("thawed");
    Settings::instance().evaluationDate() = fixing;
    step("on the fixing date");
    Settings::instance().enforcesTodaysHistoricFixings() = true;
    step("today's fixing enforced");
    model->recalculate();
    step("recalculated");
    out.addCase("steps", json::object(), steps);
    out.write();
    return 0;
}
