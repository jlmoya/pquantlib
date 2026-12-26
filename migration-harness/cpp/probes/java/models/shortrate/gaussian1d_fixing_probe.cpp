// migration-harness/cpp/probes/models/shortrate/gaussian1d_fixing_probe.cpp
// Rates of a Gaussian1dModel for a fixing of today, with and without the setting that wants the stored one.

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
    ReferenceWriter out("models/shortrate/gaussian1d_fixing", QL_VERSION, "gaussian1d_fixing_probe");
    const Date today(16, September, 2015), yesterday(15, September, 2015), tomorrow(17, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto ibor = ext::make_shared<Euribor6M>(curve);
    const auto swap = ext::make_shared<EuriborSwapIsdaFixA>(5 * Years, curve);
    const auto model = ext::make_shared<Gsr>(curve, std::vector<Date>{}, std::vector<Real>{0.01}, 0.02, 60.0);

    const auto rates = [&](const Date& d) {
        json result = json::array();
        for (const bool isSwap : {false, true})
            try {
                result.push_back(isSwap ? model->swapRate(d, 5 * Years, Date(), 0.0, swap) : model->forwardRate(d, Date(), 0.0, ibor));
            } catch (const std::exception& e) {
                result.push_back(e.what());
            }
        return result;
    };
    const auto add = [&](const std::string& name) {
        out.addCase(name, json::object(), {rates(yesterday), rates(today), rates(tomorrow)});
    };
    add("no fixings");
    Settings::instance().enforcesTodaysHistoricFixings() = true;
    add("no fixings, enforced after the calculation");
    static_cast<Observer&>(static_cast<LazyObject&>(*model)).update();
    add("no fixings, enforced");
    for (const Date& d : {yesterday, today}) {
        ibor->addFixing(d, d == today ? 0.05 : 0.04);
        swap->addFixing(d, d == today ? 0.06 : 0.07);
    }
    add("fixings, enforced");
    Settings::instance().enforcesTodaysHistoricFixings() = false;
    static_cast<Observer&>(static_cast<LazyObject&>(*model)).update();
    add("fixings");
    out.write();
    return 0;
}
