// migration-harness/cpp/probes/models/shortrate/onefactormodels/gaussian1d_two_curves_probe.cpp
// Swap rate, swap annuity and forward rate of a Gaussian1dModel when the index has no curve, the model's curve or another
// curve. A swap index without its own discount curve is always discounted on the model's curve.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/indexes/swap/usdliborswap.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("models/shortrate/onefactormodels/gaussian1d_two_curves", QL_VERSION,
                        "gaussian1d_two_curves_probe");
    const Date today(15, May, 2026);
    Settings::instance().evaluationDate() = today;
    const auto flat = [&](Rate r) {
        return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, Actual365Fixed()));
    };
    const Handle<YieldTermStructure> modelCurve = flat(0.03);
    const auto gsr = ext::make_shared<Gsr>(modelCurve, std::vector<Date>{today + 1 * Years, today + 2 * Years},
                                           std::vector<Real>{0.01, 0.012, 0.015}, 0.01);

    const std::vector<std::pair<std::string, Handle<YieldTermStructure>>> curves{
        {"none", Handle<YieldTermStructure>()}, {"model", modelCurve}, {"other", flat(0.045)}};
    for (const auto& c : curves)
        for (const std::string family : {"EuriborSwapIsdaFixA", "UsdLiborSwapIsdaFixAm"})
            for (Integer expiry : {1, 3})
                for (Integer tenor : {1, 5})
                    for (bool atFixing : {false, true})
                        for (Real y : {-1.0, 0.0, 2.0}) {
                            ext::shared_ptr<SwapIndex> index;
                            if (family == "EuriborSwapIsdaFixA")
                                index = ext::make_shared<EuriborSwapIsdaFixA>(tenor * Years, c.second);
                            else
                                index = ext::make_shared<UsdLiborSwapIsdaFixAm>(tenor * Years, c.second);
                            const Date fixing = index->fixingCalendar().adjust(today + expiry * Years);
                            const Date reference = atFixing ? fixing : Date();
                            out.addCase(c.first + "/" + family + "/" + std::to_string(expiry) + "Y" +
                                            std::to_string(tenor) + "Y/" + (atFixing ? "fixing" : "today") + "/y" +
                                            std::to_string(Integer(y)),
                                        json{{"curve", c.first},
                                             {"index", family},
                                             {"fixing", fixing.serialNumber()},
                                             {"tenor_years", tenor},
                                             {"reference_is_fixing", atFixing},
                                             {"y", y}},
                                        json{{"rate", gsr->swapRate(fixing, tenor * Years, reference, y, index)},
                                             {"annuity", gsr->swapAnnuity(fixing, tenor * Years, reference, y, index)},
                                             {"forward", gsr->forwardRate(fixing, reference, y,
                                                                          ext::make_shared<Euribor6M>(c.second))}});
                        }
    out.write();
    return 0;
}
