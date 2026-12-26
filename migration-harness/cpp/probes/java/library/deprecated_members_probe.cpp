// migration-harness/cpp/probes/java/library/deprecated_members_probe.cpp
// Classes, constructors and functions that C++ v1.44.1 still has, but marks as deprecated.

#include "../common.hpp"
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/rangeaccrual.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/tonar.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/methods/finitedifferences/dplusdminus.hpp>
#include <ql/methods/finitedifferences/dzero.hpp>
#include <ql/methods/finitedifferences/impliciteuler.hpp>
#include <ql/pricingengines/blackdeltacalculator.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/forwardstructure.hpp>
#include <ql/termstructures/yield/piecewiseforwardspreadedtermstructure.hpp>
#include <ql/termstructures/yield/piecewisezerospreadedtermstructure.hpp>
#include <ql/termstructures/yield/zerospreadedtermstructure.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include <functional>

using namespace QuantLib;
using jqml_harness::json;

namespace {
    json outcome(const std::function<json()>& f) {
        try {
            return f();
        } catch (std::exception& e) {
            return e.what();
        }
    }

    json listed(const Array& a) { return std::vector<Real>(a.begin(), a.end()); }

    class Forwards : public ForwardRateStructure {
      public:
        using ForwardRateStructure::ForwardRateStructure;
        Date maxDate() const override { return Date::maxDate(); }

      protected:
        Rate forwardImpl(Time t) const override { return 0.02 + 0.01 * t - 0.001 * t * t; }
    };
}

int main() {
    jqml_harness::ReferenceWriter out("library/deprecated/members", QL_VERSION, "deprecated_members_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;

    {
        const std::vector<Real> x{0.0, 1.0, 2.0, 3.5, 5.0, 6.0}, y{1.0, 0.9, 0.88, 0.7, 0.69, 0.4};
        const std::vector<Real> at{0.0, 0.3, 0.9, 1.5, 2.7, 3.5, 4.2, 5.9, 6.0};
        const auto values = [&](Interpolation f) {
            f.update();
            json r = json::array();
            for (Real t : at)
                r.push_back({f(t), f.derivative(t), f.secondDerivative(t)});
            return r;
        };
        out.addCase("log-cubic interpolation", {{"x", x}, {"y", y}, {"at", at}},
                    {{"DefaultLogCubic", values(DefaultLogCubic().interpolate(x.begin(), x.end(), y.begin()))},
                     {"DefaultLogMixedLinearCubic", values(DefaultLogMixedLinearCubic(2).interpolate(x.begin(), x.end(), y.begin()))},
                     {"split", values(DefaultLogMixedLinearCubic(3, MixedInterpolation::SplitRanges).interpolate(x.begin(), x.end(), y.begin()))}});
    }
    {
        json expected = json::array();
        for (Option::Type type : {Option::Call, Option::Put})
            for (Real stdDev : {0.0, 0.2}) {
                const BlackDeltaCalculator c(type, DeltaVolQuote::PaSpot, 1.3, 0.98, 0.95, stdDev);
                const BlackDeltaPremiumAdjustedSolverClass solver(type, DeltaVolQuote::PaSpot, 1.3, 0.98, 0.95, stdDev, 0.25);
                const BlackDeltaPremiumAdjustedMaxStrikeClass most(type, DeltaVolQuote::PaSpot, 1.3, 0.98, 0.95, stdDev);
                for (Real k : {0.0, 1.1, 1.3 * 0.95 / 0.98, 1.4})
                    expected.push_back(outcome([&]() -> json {
                        return {c.cumD1(k), c.cumD2(k), c.nD1(k), c.nD2(k), solver(k), most(k)};
                    }));
            }
        out.addCase("Black deltas", {{"strikes", {0.0, 1.1, 1.3 * 0.95 / 0.98, 1.4}}}, expected);
    }
    {
        const Forwards fixed(today, TARGET(), Actual365Fixed()), moving(2, TARGET(), Actual360());
        const Forwards jumped(today, TARGET(), Actual365Fixed(), {Handle<Quote>(ext::make_shared<SimpleQuote>(0.99))}, {today + 200});
        json expected = json::object();
        for (const auto& [name, curve] : std::vector<std::pair<std::string, const Forwards*>>{
                 {"fixed", &fixed}, {"moving", &moving}, {"jumped", &jumped}}) {
            json r = json::array();
            for (Time t : {0.0, 0.25, 1.0, 7.3})
                r.push_back({curve->discount(t), curve->zeroRate(t, Continuous).rate(), curve->forwardRate(t, t, Continuous).rate()});
            expected[name] = {{"reference", curve->referenceDate().serialNumber()}, {"values", r}};
        }
        out.addCase("forward-rate structure", {{"times", {0.0, 0.25, 1.0, 7.3}}}, expected);
    }
    {
        const auto base = ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed());
        const Handle<YieldTermStructure> h(base);
        const auto quote = [](Real v) { return Handle<Quote>(ext::make_shared<SimpleQuote>(v)); };
        const std::vector<Handle<Quote>> spreads{quote(0.001), quote(0.004)};
        const std::vector<Date> dates{today + 100, today + 900};
        // the day counter is not that of the curve
        const std::vector<ext::shared_ptr<YieldTermStructure>> curves{
            ext::make_shared<ZeroSpreadedTermStructure>(h, quote(0.002), Compounded, Semiannual, Actual360()),
            ext::make_shared<PiecewiseZeroSpreadedTermStructure>(h, spreads, dates, Compounded, Semiannual, Actual360()),
            ext::make_shared<InterpolatedPiecewiseForwardSpreadedTermStructure<Linear>>(h, spreads, dates, Actual360())};
        json expected = json::array();
        for (const auto& c : curves)
            expected.push_back({{"day counter", c->dayCounter().name()},
                                {"discounts", {c->discount(0.2), c->discount(1.0), c->discount(today + 800)}}});
        out.addCase("spreaded curves", json::object(), expected);

        const auto rate = [&](const Date& d, const Period& p, const DayCounter& dc, Compounding c, Frequency f, bool extrapolate) {
            return outcome([&]() -> json {
                const InterestRate r = curves[2]->forwardRate(d, p, dc, c, f, extrapolate);
                return {r.rate(), r.dayCounter().name()};
            });
        };
        out.addCase("forward rate over a period", json::object(),
                    {{"month", rate(Date(30, December, 2015), 2 * Months, Actual360(), Simple, Annual, false)},
                     {"days", rate(today + 10, 45 * Days, Actual365Fixed(), Compounded, Quarterly, false)},
                     {"nothing", rate(today + 10, 0 * Days, Actual360(), Continuous, Annual, false)},
                     {"backwards", rate(today + 40, -10 * Days, Actual360(), Continuous, Annual, false)},
                     {"beyond", rate(today + 890, 1 * Months, Actual360(), Continuous, Annual, false)},
                     {"extrapolated", rate(today + 890, 1 * Months, Actual360(), Continuous, Annual, true)}});
    }
    {
        const auto index = ext::make_shared<Euribor6M>(Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed())));
        const Date start(19, September, 2016), end(20, March, 2017);
        const auto observations = ext::make_shared<Schedule>(start, end, 1 * Months, TARGET(), Following, Following, DateGeneration::Forward, false);
        const RangeAccrualFloatersCoupon coupon(end, 100.0, index, start, end, 2, Actual360(), 1.0, 0.0, Date(), Date(), observations, 0.01, 0.05);
        json dates = json::array();
        const auto schedule = coupon.observationsSchedule();
        for (const Date& d : schedule->dates())
            dates.push_back(d.serialNumber());
        // a leg without a payment day counter; its first half is null, see v143_cf_rangeaccrual
        const auto leg = [&](Real gearing) {
            return outcome([&]() -> json {
                const Leg l = RangeAccrualLeg(Schedule(start, end + 6 * Months, 6 * Months, TARGET(), Following, Following, DateGeneration::Forward, false), index)
                                  .withNotionals(100.0).withGearings(gearing).withSpreads(0.01)
                                  .withLowerTriggers(0.01).withUpperTriggers(0.05).withObservationTenor(1 * Months);
                json r = json::array();
                for (Size i = l.size() / 2; i < l.size(); ++i) {
                    const auto c = ext::dynamic_pointer_cast<Coupon>(l[i]);
                    r.push_back({c->dayCounter().name(), c->accrualPeriod()});
                }
                return r;
            });
        };
        out.addCase("range accrual", {{"start", start.serialNumber()}, {"end", end.serialNumber()}},
                    {{"observations", dates}, {"leg", leg(1.0)}, {"fixed leg", leg(0.0)}});
    }
    {
        const Tona tona;
        out.addCase("Tona", json::object(), {{"name", tona.name()}, {"calendar", tona.fixingCalendar().name()}, {"day counter", tona.dayCounter().name()}});
    }
    {
        const Size n = 6;
        const Real h = 0.25;
        const DPlusDMinus second(n, h);
        const DZero first(n, h);
        const TridiagonalOperator l = second * -0.02 + first * 0.01 + TridiagonalOperator::identity(n) * 0.03;
        ImplicitEuler<TridiagonalOperator> scheme(l, {});
        scheme.setStep(0.1);
        Array a{0.0, 0.0, 0.25, 0.5, 0.75, 1.0};
        const Array applied = second.applyTo(a);
        scheme.step(a, 1.0);
        const Array once = a;
        scheme.step(a, 0.9);
        out.addCase("old finite differences", {{"n", n}, {"h", h}}, {{"second", listed(applied)}, {"once", listed(once)}, {"twice", listed(a)}});
    }
    out.write();
    return 0;
}
