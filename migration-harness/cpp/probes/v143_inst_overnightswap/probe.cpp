// migration-harness/cpp/probes/v143_inst_overnightswap/probe.cpp
//
// Pins the fixing conventions of OvernightIndexedSwap (overnightindexedswap.cpp)
// and what MakeOIS (makeois.cpp) hands on to it.
//
// The swaps started before the evaluation date, so part of the first coupon
// comes from stored fixings that vary from day to day: with a flat curve and no
// history most of these conventions hardly show.
//
// The "make_" cases leave the fixed rate to MakeOIS. In v1.43 that rate comes
// from a swap built without the averaging method, lookback, lockout and
// observation shift, so the result is not worth zero when one of them is set.
//
// Emits JSON on stdout; stored as references/v143/inst/overnightswap.json.

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/instruments/makeois.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/schedule.hpp>

using namespace QuantLib;

namespace {

    const Date kToday(23, November, 2021);
    const Date kStart(4, November, 2021);
    const Date kEnd(4, November, 2023);

    std::string str(Real x) {
        if (x == Null<Real>())
            return "null";
        std::ostringstream out;
        out << std::setprecision(17) << x;
        return out.str();
    }
    std::string str(bool x) { return x ? "true" : "false"; }
    std::string str(const std::vector<Real>& v) {
        std::string s = "[";
        for (Size i = 0; i < v.size(); ++i)
            s += (i == 0 ? "" : ", ") + str(v[i]);
        return s + "]";
    }
    std::string natural(Natural n) { return n == Null<Natural>() ? "null" : std::to_string(n); }

    Handle<YieldTermStructure> curve() {
        return Handle<YieldTermStructure>(
            ext::make_shared<FlatForward>(kToday, 0.0200, Actual360(), Continuous, Annual));
    }

    struct Case {
        std::string key;
        bool make = false;
        std::vector<Real> fixedNominals = {1.0};
        std::vector<Real> overnightNominals = {1.0};
        Real fixedRate = 0.0300;
        Real spread = 0.0;
        Integer lag = 0;
        BusinessDayConvention adjustment = Following;
        bool target = false; // payment calendar, else none given
        bool telescopic = false;
        bool simple = false;
        Natural lookback = Null<Natural>();
        Natural lockout = 0;
        bool shift = false;
    };

    // Annual against semiannual.
    Schedule schedule(const Period& tenor) {
        return Schedule(kStart, kEnd, tenor, UnitedStates(UnitedStates::SOFR), ModifiedFollowing,
                        ModifiedFollowing, DateGeneration::Backward, false);
    }

    ext::shared_ptr<OvernightIndexedSwap> build(const Case& c) {
        auto index = ext::make_shared<Sofr>(curve());
        const auto averaging = c.simple ? RateAveraging::Simple : RateAveraging::Compound;
        const Calendar calendar = c.target ? Calendar(TARGET()) : Calendar();
        if (c.make) {
            return MakeOIS(2 * Years, index, c.fixedRate)
                .withNominal(c.fixedNominals.front())
                .withEffectiveDate(kStart)
                .withTerminationDate(kEnd)
                .withOvernightLegPaymentFrequency(Semiannual)
                .withOvernightLegSpread(c.spread)
                .withPaymentLag(c.lag)
                .withPaymentAdjustment(c.adjustment)
                .withPaymentCalendar(calendar)
                .withTelescopicValueDates(c.telescopic)
                .withAveragingMethod(averaging)
                .withLookbackDays(c.lookback)
                .withLockoutDays(c.lockout)
                .withObservationShift(c.shift);
        }
        auto swap = ext::make_shared<OvernightIndexedSwap>(
            Swap::Payer, c.fixedNominals, schedule(1 * Years), c.fixedRate, Actual360(),
            c.overnightNominals, schedule(6 * Months), index, c.spread, c.lag, c.adjustment,
            calendar, c.telescopic, averaging, c.lookback, c.lockout, c.shift);
        swap->setPricingEngine(ext::make_shared<DiscountingSwapEngine>(curve(), false));
        return swap;
    }

    void emit(const Case& c) {
        auto swap = build(c);
        std::cout << ",\n  \"" << c.key << "\": {\n    \"inputs\": {\"make\": " << str(c.make)
                  << ", \"fixed_nominals\": " << str(c.fixedNominals)
                  << ", \"overnight_nominals\": " << str(c.overnightNominals)
                  << ", \"fixed_rate\": " << str(c.fixedRate) << ", \"spread\": " << str(c.spread)
                  << ", \"lag\": " << c.lag << ", \"adjustment\": " << int(c.adjustment)
                  << ", \"target\": " << str(c.target) << ", \"telescopic\": " << str(c.telescopic)
                  << ", \"simple\": " << str(c.simple) << ", \"lookback\": " << natural(c.lookback)
                  << ", \"lockout\": " << c.lockout << ", \"shift\": " << str(c.shift) << "}";

        std::cout << ",\n    \"payment_frequency\": " << int(swap->paymentFrequency())
                  << ", \"payment_lag\": " << swap->paymentLag() << ", \"payment_calendar\": "
                  << (swap->paymentCalendar().empty() ? "null" :
                                                        "\"" + swap->paymentCalendar().name() + "\"")
                  << ", \"telescopic\": " << str(swap->telescopicValueDates())
                  << ", \"simple\": " << str(swap->averagingMethod() == RateAveraging::Simple)
                  << ", \"lookback\": " << natural(swap->lookbackDays())
                  << ", \"lockout\": " << swap->lockoutDays()
                  << ", \"shift\": " << str(swap->applyObservationShift());

        std::cout << ",\n    \"fixed_rate\": " << str(swap->fixedRate())
                  << ", \"npv\": " << str(swap->NPV()) << ", \"fair_rate\": " << str(swap->fairRate())
                  << ", \"fair_spread\": " << str(swap->fairSpread())
                  << ", \"fixed_leg_bps\": " << str(swap->fixedLegBPS())
                  << ", \"fixed_leg_npv\": " << str(swap->fixedLegNPV())
                  << ", \"overnight_leg_bps\": " << str(swap->overnightLegBPS())
                  << ", \"overnight_leg_npv\": " << str(swap->overnightLegNPV());

        std::cout << ",\n    \"fixed_leg\": [";
        for (Size i = 0; i < swap->fixedLeg().size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << "[" << swap->fixedLeg()[i]->date().serialNumber()
                      << ", " << str(swap->fixedLeg()[i]->amount()) << "]";
        std::cout << "],\n    \"overnight_leg\": [";
        for (Size i = 0; i < swap->overnightLeg().size(); ++i) {
            auto coupon = ext::dynamic_pointer_cast<OvernightIndexedCoupon>(swap->overnightLeg()[i]);
            std::cout << (i == 0 ? "" : ", ") << "[" << coupon->date().serialNumber() << ", "
                      << coupon->fixingDates().size() << ", " << str(coupon->rate()) << ", "
                      << str(coupon->amount()) << "]";
        }
        std::cout << "]\n  }";
    }

    void emitConventions(const Case& base) {
        const std::string prefix = base.key;
        Case c = base;
        c.key = prefix + "default";
        emit(c);
        c = base;
        c.key = prefix + "telescopic";
        c.telescopic = true;
        emit(c);
        c = base;
        c.key = prefix + "averaged";
        c.simple = true;
        emit(c);
        c.key = prefix + "averaged_telescopic";
        c.telescopic = true;
        emit(c);
        c = base;
        c.key = prefix + "lookback";
        c.lookback = 3;
        emit(c);
        c.key = prefix + "lookback_shift";
        c.shift = true;
        emit(c);
        c = base;
        c.key = prefix + "lockout";
        c.lockout = 4;
        emit(c);
        c = base;
        c.key = prefix + "everything";
        c.spread = 0.0015;
        c.lag = 2;
        c.adjustment = ModifiedFollowing;
        c.target = true;
        c.telescopic = true;
        c.lookback = 5;
        c.lockout = 2;
        c.shift = true;
        emit(c);
    }

} // namespace

int main() {
    Settings::instance().evaluationDate() = kToday;

    std::cout << "{\n  \"fixings\": [";
    {
        Sofr index;
        Size i = 0;
        for (Date d(1, October, 2021); d < kToday; ++d)
            if (index.fixingCalendar().isBusinessDay(d)) {
                const Rate r = 0.0100 + 0.0010 * Real((5 * i) % 7);
                index.addFixing(d, r);
                std::cout << (i++ == 0 ? "" : ", ") << "[" << d.serialNumber() << ", " << str(r) << "]";
            }
    }
    std::cout << "]";

    Case base;
    emitConventions(base);

    base.key = "make_";
    base.make = true;
    base.fixedRate = Null<Real>();
    emitConventions(base);

    // Each leg amortizes on its own schedule.
    Case c;
    c.key = "own_nominals";
    c.fixedNominals = {1000.0, 500.0};
    c.overnightNominals = {1000.0, 750.0, 500.0, 250.0};
    emit(c);

    std::cout << "\n}\n";
    return 0;
}
