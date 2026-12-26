// migration-harness/cpp/probes/java/models/shortrate/hull_white_calibration_probe.cpp
// HullWhite calibrated to swaptions that JamshidianSwaptionEngine prices: the three calibrations of
// test-suite/shortratemodels.cpp with all their digits, with coupons at par and without.

#include <ql/cashflows/iborcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/models/shortrate/calibrationhelpers/swaptionhelper.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/pricingengines/swaption/jamshidianswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/version.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json calibrated(bool fixedReversion, bool noDelay) {
        const Handle<YieldTermStructure> curve(
            ext::make_shared<FlatForward>(Date(19, February, 2002), 0.04875825, Actual365Fixed()));
        const auto model = fixedReversion ? ext::make_shared<HullWhite>(curve, 0.05, 0.01) : ext::make_shared<HullWhite>(curve);
        ext::shared_ptr<IborIndex> index = ext::make_shared<Euribor6M>(curve);
        if (noDelay)
            index = ext::make_shared<IborIndex>(index->familyName(), index->tenor(), 0, index->currency(),
                                                index->fixingCalendar(), index->businessDayConvention(),
                                                index->endOfMonth(), index->dayCounter(), curve);
        const auto engine = ext::make_shared<JamshidianSwaptionEngine>(model);
        const std::vector<Real> volatilities = {0.1148, 0.1108, 0.1070, 0.1021, 0.1000};
        std::vector<ext::shared_ptr<CalibrationHelper>> helpers;
        std::vector<ext::shared_ptr<SwaptionHelper>> swaptions;
        for (Integer i = 0; i < 5; ++i) {
            swaptions.push_back(ext::make_shared<SwaptionHelper>(
                (i + 1) * Years, (5 - i) * Years, makeQuoteHandle(volatilities[i]), index, 1 * Years,
                Thirty360(Thirty360::BondBasis), Actual360(), curve));
            swaptions.back()->setPricingEngine(engine);
            helpers.push_back(swaptions.back());
        }
        if (fixedReversion) {
            LevenbergMarquardt method;
            model->calibrate(helpers, method, EndCriteria(1000, 500, 1e-8, 1e-8, 1e-8), Constraint(), {},
                             HullWhite::FixedReversion());
        } else {
            LevenbergMarquardt method(1.0e-8, 1.0e-8, 1.0e-8);
            model->calibrate(helpers, method, EndCriteria(10000, 100, 1e-6, 1e-8, 1e-8));
        }
        json market = json::array(), prices = json::array(), errors = json::array();
        for (const auto& s : swaptions) {
            market.push_back(s->marketValue());
            prices.push_back(s->modelValue());
            errors.push_back(s->calibrationError());
        }
        const Array parameters = model->params();
        return {{"parameters", std::vector<Real>(parameters.begin(), parameters.end())},
                {"value", model->value(parameters, helpers)}, {"market values", market}, {"model values", prices},
                {"errors", errors}, {"end criteria", Integer(model->endCriteria())},
                {"evaluations", model->functionEvaluation()}};
    }
}

int main() {
    Settings::instance().evaluationDate() = Date(15, February, 2002);
    ReferenceWriter out("java/models/shortrate/hull/white/calibration", QL_VERSION, "hull_white_calibration_probe");
    for (const bool atPar : {true, false}) {
        if (atPar)
            IborCoupon::Settings::instance().createAtParCoupons();
        else
            IborCoupon::Settings::instance().createIndexedCoupons();
        for (const auto& [name, fixedReversion, noDelay] :
             std::vector<std::tuple<std::string, bool, bool>>{{"both parameters", false, false},
                                                              {"fixed reversion", true, false},
                                                              {"no delay", false, true}})
            out.addCase(name + (atPar ? ", at par" : ", indexed"),
                        {{"at par", atPar}, {"fixed reversion", fixedReversion}, {"no delay", noDelay}},
                        calibrated(fixedReversion, noDelay));
    }
    out.write();
    return 0;
}
