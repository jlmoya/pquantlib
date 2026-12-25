// migration-harness/cpp/probes/v143_cf_overnightleg/probe.cpp
//
// Pins what OvernightLeg hands on to its coupons (overnightindexedcoupon.cpp).
// Each case moves one setter off its default, so a setter that is accepted and
// dropped shows as a leg equal to "default". "everything" sets them together,
// and "last_days" combines lookback with a shortened observation window.
// v143_cf_legs covers the setters that are not about fixing conventions.
//
// Emits JSON on stdout; stored as references/v143/cf/overnightleg.json.

#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/cashflows/blackovernightindexedcouponpricer.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>

using namespace QuantLib;

namespace {

    const Date kToday(23, November, 2021);

    std::string str(Real x) {
        if (x == Null<Real>())
            return "null";
        std::ostringstream out;
        out << std::setprecision(17) << x;
        return out.str();
    }
    std::string str(bool x) { return x ? "true" : "false"; }

    ext::shared_ptr<OvernightIndex> sofr() {
        return ext::make_shared<Sofr>(Handle<YieldTermStructure>(
            ext::make_shared<FlatForward>(kToday, 0.0200, Actual360(), Continuous, Annual)));
    }

    // Quarterly, with a short first period.
    Schedule schedule() {
        return MakeSchedule()
            .from(Date(4, November, 2021))
            .to(Date(14, October, 2022))
            .withTenor(3 * Months)
            .withCalendar(UnitedStates(UnitedStates::SOFR))
            .withConvention(ModifiedFollowing)
            .backwards();
    }

    ext::shared_ptr<OvernightIndexedCouponPricer> blackPricer() {
        return ext::make_shared<BlackCompoundingOvernightIndexedCouponPricer>(
            Handle<OptionletVolatilityStructure>(ext::make_shared<ConstantOptionletVolatility>(
                kToday, NullCalendar(), Following, 0.30, Actual365Fixed(), ShiftedLognormal, 0.01)));
    }

    void emit(const std::string& key, const std::function<void(OvernightLeg&)>& set) {
        OvernightLeg builder(schedule(), sofr());
        builder.withNotionals(1000000.0).withSpreads(0.0015);
        set(builder);
        const Leg leg = builder;

        std::cout << ",\n  \"" << key << "\": [";
        for (Size i = 0; i < leg.size(); ++i) {
            auto capped = ext::dynamic_pointer_cast<CappedFlooredOvernightIndexedCoupon>(leg[i]);
            auto c = capped ? capped->underlying()
                            : ext::dynamic_pointer_cast<OvernightIndexedCoupon>(leg[i]);
            auto coupon = ext::dynamic_pointer_cast<Coupon>(leg[i]);
            std::cout << (i == 0 ? "\n    {" : ",\n    {") << "\"payment\": " << coupon->date().serialNumber()
                      << ", \"ref_start\": " << coupon->referencePeriodStart().serialNumber()
                      << ", \"ref_end\": " << coupon->referencePeriodEnd().serialNumber();
            if (c) {
                std::cout << ", \"rate_start\": " << c->rateComputationStartDate().serialNumber()
                          << ", \"rate_end\": " << c->rateComputationEndDate().serialNumber()
                          << ", \"fixing_days\": " << c->fixingDays()
                          << ", \"lockout\": " << c->lockoutDays()
                          << ", \"shift\": " << str(c->applyObservationShift())
                          << ", \"compound_spread\": " << str(c->compoundSpreadDaily())
                          << ", \"simple\": "
                          << str(c->averagingMethod() == RateAveraging::Simple)
                          << ", \"n_fixings\": " << c->fixingDates().size();
            }
            std::cout << ", \"daily_cap_floor\": "
                      << (capped ? str(capped->dailyCapFloor()) : "null")
                      << ", \"rate\": " << str(coupon->rate())
                      << ", \"amount\": " << str(coupon->amount()) << "}";
        }
        std::cout << "\n  ]";
    }

    template <class F>
    void emitError(const std::string& key, F f) {
        std::string message;
        try {
            f();
        } catch (std::exception& e) {
            message = e.what();
        }
        QL_REQUIRE(!message.empty(), "probe: " << key << " was expected to fail");
        std::cout << ",\n  \"" << key << "\": \"" << message << "\"";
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

    emit("default", [](OvernightLeg&) {});
    emit("telescopic", [](OvernightLeg& l) { l.withTelescopicValueDates(true); });
    emit("averaged", [](OvernightLeg& l) { l.withAveragingMethod(RateAveraging::Simple); });
    // A telescopic average is Takada's approximation, not only a shorter schedule.
    emit("averaged_telescopic", [](OvernightLeg& l) {
        l.withAveragingMethod(RateAveraging::Simple).withTelescopicValueDates(true);
    });
    emit("lookback", [](OvernightLeg& l) { l.withLookbackDays(3); });
    emit("lockout", [](OvernightLeg& l) { l.withLockoutDays(4); });
    emit("lookback_shift", [](OvernightLeg& l) { l.withLookbackDays(3).withObservationShift(); });
    emit("compounded_spread", [](OvernightLeg& l) { l.compoundingSpreadDaily(); });
    emit("rounding", [](OvernightLeg& l) { l.withRoundingPrecision(4); });
    emit("daily_caps", [](OvernightLeg& l) {
        l.withCaps(0.0210).withDailyCapFloor().withCouponPricer(blackPricer());
    });
    emit("period_caps", [](OvernightLeg& l) { l.withCaps(0.0210).withCouponPricer(blackPricer()); });
    emit("last_days", [](OvernightLeg& l) {
        l.withLookbackDays(2).withLastRecentPeriod(Period(1, Weeks));
    });
    emit("everything", [](OvernightLeg& l) {
        l.withPaymentLag(2)
            .withTelescopicValueDates(true)
            .withLookbackDays(3)
            .withLockoutDays(2)
            .withObservationShift()
            .compoundingSpreadDaily()
            .withRoundingPrecision(5);
    });
    // Close enough to zero to become a fixed coupon.
    emit("tiny_gearing", [](OvernightLeg& l) {
        l.withGearings(1.0e-30).withPaymentDayCounter(Actual360());
    });

    emitError("error_averaged_lookback", [] {
        Leg leg = OvernightLeg(schedule(), sofr())
                      .withNotionals(1.0)
                      .withAveragingMethod(RateAveraging::Simple)
                      .withLookbackDays(2);
    });
    // Dates marked as irregular, without the tenor they are irregular to.
    emitError("error_irregular_without_tenor", [] {
        Schedule dates({Date(4, November, 2021), Date(14, January, 2022), Date(14, April, 2022)},
                       NullCalendar(), Unadjusted, ext::nullopt, ext::nullopt, ext::nullopt,
                       ext::nullopt, {false, true});
        Leg leg = OvernightLeg(dates, sofr()).withNotionals(1.0);
    });

    std::cout << "\n}\n";
    return 0;
}
