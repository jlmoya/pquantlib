// migration-harness/cpp/probes/java/models/shortrate/g2_affine_model_probe.cpp
// G2 where C++ takes an AffineModel: options on discount bonds with and without the start of the bond, and caps and
// floors priced by AnalyticCapFloorEngine, whose curve is the one of the model.

#include <ql/version.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/makecapfloor.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/models/shortrate/twofactormodels/g2.hpp>
#include <ql/pricingengines/capfloor/analyticcapfloorengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/models/shortrate/g2/affine/model", QL_VERSION, "g2_affine_model_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const Handle<YieldTermStructure> other(ext::make_shared<FlatForward>(today, 0.05, Actual365Fixed()));
    const ext::shared_ptr<AffineModel> g2 = ext::make_shared<G2>(curve, 0.05, 0.01, 0.3, 0.012, -0.7);
    const ext::shared_ptr<AffineModel> hullWhite = ext::make_shared<HullWhite>(curve, 0.05, 0.01);
    for (const auto& [name, model] : {std::make_pair(std::string("g2"), g2), std::make_pair(std::string("hull-white"), hullWhite)}) {
        for (const Option::Type type : {Option::Call, Option::Put})
            out.addCase(name + (type == Option::Call ? " call" : " put"), json::object(),
                        json{model->discountBondOption(type, 0.9, 1.0, 4.0), model->discountBondOption(type, 0.9, 1.0, 1.25, 4.0)});
        json values = json::array();
        for (const CapFloor::Type type : {CapFloor::Cap, CapFloor::Floor})
            for (const Rate strike : {0.02, 0.035}) {
                const ext::shared_ptr<CapFloor> cap = MakeCapFloor(type, 5 * Years, ext::make_shared<Euribor6M>(curve), strike)
                                                          .withPricingEngine(ext::make_shared<AnalyticCapFloorEngine>(model, other));
                values.push_back(cap->NPV());
            }
        out.addCase(name + " caps and floors", json::object(), values);
    }
    out.write();
    return 0;
}
