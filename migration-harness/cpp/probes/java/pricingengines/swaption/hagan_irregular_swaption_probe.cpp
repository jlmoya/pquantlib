// migration-harness/cpp/probes/pricingengines/swaption/hagan_irregular_swaption_probe.cpp
// Swaptions on swaps with a changing notional, priced with a normal volatility that
// depends on the length of the swap.

#include <ql/version.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/swaptions/haganirregularswaptionengine.hpp>
#include <ql/experimental/swaptions/irregularswaption.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/swaptionvolmatrix.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/swaption/hagan_irregular_swaption", QL_VERSION,
                        "hagan_irregular_swaption_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Calendar target = TARGET();
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, dc));
    const auto index = ext::make_shared<Euribor6M>(curve);

    // rows: 6 months, 1 and 2 years to the exercise; columns: length of the swap
    const auto surface = [&](Integer years, VolatilityType type) {
        const std::vector<Period> options = {6 * Months, 1 * Years, 2 * Years};
        std::vector<Period> swaps;
        Matrix vols(3, years);
        for (Integer j = 0; j < years; ++j) {
            swaps.push_back((j + 1) * Years);
            for (Size i = 0; i < 3; ++i)
                vols[i][j] = 0.0060 + 0.0005 * i + 0.0011 * j;
        }
        return Handle<SwaptionVolatilityStructure>(ext::make_shared<SwaptionVolatilityMatrix>(
            today, target, ModifiedFollowing, options, swaps, vols, dc, false, type));
    };

    const auto value = [&](Swap::Type type, const Date& end, Spread spread,
                           const Handle<SwaptionVolatilityStructure>& v,
                           const Handle<YieldTermStructure>& discount) {
        const Date start(20, September, 2016);
        const Schedule fixed(start, end, 1 * Years, target, ModifiedFollowing, ModifiedFollowing,
                             DateGeneration::Backward, false);
        const Schedule floating(start, end, 6 * Months, target, ModifiedFollowing,
                                ModifiedFollowing, DateGeneration::Backward, false);
        std::vector<Real> fixedNotionals, floatingNotionals;
        for (Size i = 0; i + 1 < fixed.size(); ++i)
            fixedNotionals.push_back(1.0e6 - 1.5e5 * i);
        for (Size i = 0; i + 1 < floating.size(); ++i) {
            Size j = 0;
            while (fixed.date(j + 1) < floating.date(i + 1))
                ++j;
            floatingNotionals.push_back(fixedNotionals[j]);
        }
        const Leg fixedLeg = FixedRateLeg(fixed)
                                 .withNotionals(fixedNotionals)
                                 .withCouponRates(0.032, Thirty360(Thirty360::BondBasis))
                                 .withPaymentAdjustment(ModifiedFollowing);
        const Leg floatingLeg = IborLeg(floating, index)
                                    .withNotionals(floatingNotionals)
                                    .withPaymentDayCounter(Actual360())
                                    .withPaymentAdjustment(ModifiedFollowing)
                                    .withSpreads(spread);
        IrregularSwaption option(
            ext::make_shared<IrregularSwap>(type, fixedLeg, floatingLeg),
            ext::make_shared<EuropeanExercise>(Date(16, September, 2016)));
        option.setPricingEngine(ext::make_shared<HaganIrregularSwaptionEngine>(v, discount));
        return option.NPV();
    };
    const auto tried = [&](const std::string& name, Swap::Type type, const Date& end,
                           Spread spread, const Handle<SwaptionVolatilityStructure>& v,
                           const Handle<YieldTermStructure>& discount) {
        try {
            out.addCase(name, json::object(), value(type, end, spread, v, discount));
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };

    const auto vols = surface(6, Normal);
    const Date five(20, September, 2021), half(20, March, 2019);
    tried("payer, 5 years", Swap::Payer, five, 0.0, vols, curve);
    tried("receiver, 5 years", Swap::Receiver, five, 0.0, vols, curve);
    tried("payer, 5 years, spread", Swap::Payer, five, 0.004, vols, curve);
    tried("receiver, 30 months", Swap::Receiver, half, 0.0, vols, curve);
    tried("payer, 30 months, spread", Swap::Payer, half, -0.002, vols, curve);
    tried("swap longer than the volatilities", Swap::Payer, five, 0.0, surface(3, Normal), curve);
    tried("lognormal volatility", Swap::Payer, five, 0.0, surface(6, ShiftedLognormal), curve);
    tried("no curve", Swap::Payer, five, 0.0, vols, Handle<YieldTermStructure>());
    tried("no volatility", Swap::Payer, five, 0.0, Handle<SwaptionVolatilityStructure>(), curve);

    out.write();
    return 0;
}
