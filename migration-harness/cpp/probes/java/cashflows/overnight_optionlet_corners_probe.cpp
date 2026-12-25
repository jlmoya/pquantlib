// migration-harness/cpp/probes/java/cashflows/overnight_optionlet_corners_probe.cpp
// Caps and floors on an overnight coupon with a volatility surface that starts before, within or after the fixings.

#include <ql/version.hpp>
#include <ql/cashflows/blackovernightindexedcouponpricer.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json value(Real x) { return x == Null<Real>() ? json("absent") : json(x); }

    template <class Pricer>
    json caplets(const ext::shared_ptr<OvernightIndexedCoupon>& coupon,
                 const Handle<OptionletVolatilityStructure>& vol,
                 bool effective,
                 bool daily) {
        json out = json::object();
        for (const bool cap : {true, false}) {
            Pricer pricer(vol, effective);
            pricer.initialize(*coupon);
            json one = json::object();
            try {
                one["rate"] = value(cap ? pricer.capletRate(0.02, daily) : pricer.floorletRate(0.02, daily));
                one["volatility"] =
                    value(cap ? pricer.effectiveCapletVolatility() : pricer.effectiveFloorletVolatility());
            } catch (const std::exception& e) {
                one["message"] = e.what();
            }
            out[cap ? "cap" : "floor"] = one;
        }
        return out;
    }
}

int main() {
    ReferenceWriter out("cashflows/overnight_optionlet_corners", QL_VERSION, "overnight_optionlet_corners_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;
    const auto index = ext::make_shared<Eonia>(Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.03, dc)));
    const Date start(16, October, 2015);
    for (const bool oneDay : {false, true})
        for (const bool averaged : {false, true}) {
            const Date end = oneDay ? Date(19, October, 2015) : Date(16, December, 2015);
            const auto coupon = ext::make_shared<OvernightIndexedCoupon>(
                end + 2, 100.0, start, end, index, 1.0, 0.0, Date(), Date(), DayCounter(), false,
                averaged ? RateAveraging::Simple : RateAveraging::Compound);
            const Date last = coupon->fixingDates().back();
            for (const Date& reference : {today, start, Date(16, November, 2015), last - 1, last, last + 1, end + 30})
                for (const VolatilityType type : {ShiftedLognormal, Normal})
                    for (const int mode : {0, 1, 2}) {
                        const Handle<OptionletVolatilityStructure> vol(ext::make_shared<ConstantOptionletVolatility>(
                            reference, TARGET(), Following, type == Normal ? 0.006 : 0.2, dc, type));
                        const json inputs = {{"start", start.serialNumber()}, {"end", end.serialNumber()},
                                             {"averaged", averaged},          {"reference", reference.serialNumber()},
                                             {"normal", type == Normal},      {"effective", mode == 1},
                                             {"daily", mode == 2}};
                        const std::string name = std::string(oneDay ? "one day " : "two months ") +
                                                 (averaged ? "averaged " : "compounded ") +
                                                 std::to_string(reference.serialNumber()) +
                                                 (type == Normal ? " normal" : " lognormal") +
                                                 (mode == 1 ? " effective" : mode == 2 ? " daily" : "");
                        out.addCase(name, inputs,
                                    averaged ? caplets<BlackAveragingOvernightIndexedCouponPricer>(coupon, vol, mode == 1,
                                                                                                   mode == 2)
                                             : caplets<BlackCompoundingOvernightIndexedCouponPricer>(
                                                   coupon, vol, mode == 1, mode == 2));
                    }
        }
    out.write();
    return 0;
}
