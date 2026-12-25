// migration-harness/cpp/probes/instruments/cap_floor_messages_probe.cpp
// The errors of caps, floors and collars on rates and on inflation, and the plain values next to them.

#include <ql/version.hpp>
#include <ql/cashflows/cashflows.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/inflationcouponpricer.hpp>
#include <ql/cashflows/yoyinflationcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/inflation/euhicp.hpp>
#include <ql/instruments/capfloor.hpp>
#include <ql/instruments/cpicapfloor.hpp>
#include <ql/instruments/inflationcapfloor.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <sstream>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct BareArguments : PricingEngine::arguments {
        void validate() const override {}
    };

    //! arguments of one period where every list has the wanted length
    template <class A>
    A arguments(Size n) {
        A a;
        a.startDates.resize(n);
        a.accrualTimes.resize(n);
        a.capRates.resize(n);
        a.floorRates.resize(n);
        a.gearings.resize(n);
        a.spreads.resize(n);
        a.nominals.resize(n);
        return a;
    }

    //! how often it was told of a change
    struct Listener : Observer {
        int heard = 0;
        void update() override { ++heard; }
    };

    //! a cash flow that counts its deep updates
    struct Counting : CashFlow {
        Date when;
        int deep = 0;
        explicit Counting(const Date& d) : when(d) {}
        Date date() const override { return when; }
        Real amount() const override { return 1.0; }
        void deepUpdate() override { ++deep; }
    };

}

int main() {
    ReferenceWriter out("instruments/cap_floor_messages", QL_VERSION, "cap_floor_messages_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto given = [&](const std::string& name, const std::function<json()>& f) {
        try {
            out.addCase(name, json::object(), f());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), json{{"error", e.what()}});
        }
    };
    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        given(name, [&]() -> json { f(); return "no error"; });
    };

    // caps on an Ibor rate
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto euribor = ext::make_shared<Euribor6M>(curve);
    const Schedule schedule(Date(18, September, 2015), Date(18, September, 2017), 6 * Months, TARGET(),
                            ModifiedFollowing, Following, DateGeneration::Forward, false);
    const Leg leg = IborLeg(schedule, euribor)
                        .withNotionals(100.0)
                        .withPaymentDayCounter(Actual360())
                        .withPaymentLag(3)
                        .withFixingDays(2)
                        .withSpreads(0.001)
                        .withGearings(0.5);
    const Leg fixed(1, ext::make_shared<FixedRateCoupon>(Date(18, March, 2016), 100.0, 0.02, Actual360(),
                                                         Date(17, September, 2015), Date(17, March, 2016)));

    refused("cap/no cap rates", [&] { CapFloor(CapFloor::Cap, leg, {}, {0.01}); });
    refused("cap/no floor rates", [&] { CapFloor(CapFloor::Floor, leg, {0.01}, {}); });
    refused("cap/collar without floor rates", [&] { CapFloor(CapFloor::Collar, leg, {0.01}, {}); });
    refused("cap/no strikes", [&] { CapFloor(CapFloor::Cap, leg, std::vector<Rate>()); });
    refused("cap/no strikes for a collar", [&] { CapFloor(CapFloor::Collar, leg, std::vector<Rate>()); });
    refused("cap/one list for a collar", [&] { CapFloor(CapFloor::Collar, leg, std::vector<Rate>{0.01}); });
    {
        CapFloor collar(CapFloor::Collar, leg, {0.04, 0.05}, {0.01});
        given("cap/start", [&] { return collar.startDate().serialNumber(); });
        given("cap/maturity", [&] { return collar.maturityDate().serialNumber(); });
        given("cap/optionlet", [&]() -> json {
            const auto one = collar.optionlet(2);
            return {one->startDate().serialNumber(), one->maturityDate().serialNumber(), one->capRates()[0],
                    one->floorRates()[0]};
        });
        refused("cap/optionlet 5", [&] { collar.optionlet(4); });
        refused("cap/optionlet 22", [&] { collar.optionlet(21); });
        refused("cap/argument type", [&] {
            BareArguments a;
            collar.setupArguments(&a);
        });
        given("cap/atm rate", [&] { return collar.atmRate(**curve); });
        given("cap/arguments", [&]() -> json {
            CapFloor::arguments a;
            collar.setupArguments(&a);
            return {{"capRates", a.capRates}, {"floorRates", a.floorRates}, {"gearings", a.gearings},
                    {"spreads", a.spreads},   {"forwards", a.forwards},     {"nominals", a.nominals}};
        });
        CapFloor none(CapFloor::Cap, Leg(), std::vector<Rate>{0.01});
        refused("cap/start of no leg", [&] { none.startDate(); });
        refused("cap/maturity of no leg", [&] { none.maturityDate(); });
        given("cap/no leg is expired", [&] { return none.isExpired(); });
        CapFloor other(CapFloor::Cap, fixed, std::vector<Rate>{0.01});
        refused("cap/fixed coupon", [&] {
            CapFloor::arguments a;
            other.setupArguments(&a);
        });
        given("cap/start of a fixed coupon", [&] { return other.startDate().serialNumber(); });
        given("cap/maturity of a fixed coupon", [&] { return other.maturityDate().serialNumber(); });
        given("cap/type", [&] {
            std::ostringstream s;
            s << CapFloor::Cap << " " << CapFloor::Floor << " " << CapFloor::Collar;
            return s.str();
        });
        const auto flow = ext::make_shared<Counting>(today + 100);
        CapFloor counted(CapFloor::Cap, Leg(1, flow), std::vector<Rate>{0.01});
        given("cap/deep update", [&]() -> json {
            Listener listener;
            listener.registerWith(ext::shared_ptr<Observable>(&counted, [](Observable*) {}));
            counted.alwaysForwardNotifications();
            counted.deepUpdate();
            const json result = {flow->deep, listener.heard};
            listener.unregisterWithAll();
            return result;
        });
    }
    const auto capArguments = [](Size n) {
        auto a = arguments<CapFloor::arguments>(n);
        a.endDates.resize(n);
        a.forwards.resize(n);
        a.type = CapFloor::Collar;
        return a;
    };
    refused("cap/arguments/none wrong", [&] { capArguments(2).validate(); });
    refused("cap/arguments/end dates", [&] { auto a = capArguments(2); a.endDates.resize(1); a.validate(); });
    refused("cap/arguments/accrual times", [&] { auto a = capArguments(2); a.accrualTimes.resize(3); a.validate(); });
    refused("cap/arguments/cap rates", [&] { auto a = capArguments(2); a.capRates.resize(1); a.validate(); });
    refused("cap/arguments/floor rates", [&] { auto a = capArguments(2); a.floorRates.resize(1); a.validate(); });
    refused("cap/arguments/floor without cap rates",
            [&] { auto a = capArguments(2); a.type = CapFloor::Floor; a.capRates.clear(); a.validate(); });
    refused("cap/arguments/gearings", [&] { auto a = capArguments(2); a.gearings.resize(1); a.validate(); });
    refused("cap/arguments/spreads", [&] { auto a = capArguments(2); a.spreads.resize(1); a.validate(); });
    refused("cap/arguments/nominals", [&] { auto a = capArguments(2); a.nominals.resize(1); a.validate(); });
    refused("cap/arguments/forwards", [&] { auto a = capArguments(2); a.forwards.resize(1); a.validate(); });

    // caps on a year-on-year inflation rate
    const auto yoyCurve = ext::make_shared<InterpolatedYoYInflationCurve<Linear>>(
        today, std::vector<Date>{Date(1, June, 2015), Date(1, June, 2020)}, std::vector<Rate>{0.02, 0.03}, Monthly,
        Actual365Fixed());
    const auto hicp = ext::make_shared<EUHICP>();
    const auto yoyIndex =
        ext::make_shared<YoYInflationIndex>(hicp, Handle<YoYInflationTermStructure>(yoyCurve));
    Leg yoyLeg = yoyInflationLeg(schedule, TARGET(), yoyIndex, 3 * Months, CPI::Flat)
                     .withNotionals(100.0)
                     .withPaymentDayCounter(Actual360())
                     .withPaymentAdjustment(Following)
                     .withSpreads(0.001)
                     .withGearings(0.5);
    refused("yoy/no cap rates", [&] { YoYInflationCapFloor(YoYInflationCapFloor::Cap, yoyLeg, {}, {0.01}); });
    refused("yoy/no floor rates", [&] { YoYInflationCapFloor(YoYInflationCapFloor::Floor, yoyLeg, {0.01}, {}); });
    refused("yoy/no strikes",
            [&] { YoYInflationCapFloor(YoYInflationCapFloor::Collar, yoyLeg, std::vector<Rate>()); });
    refused("yoy/one list for a collar",
            [&] { YoYInflationCapFloor(YoYInflationCapFloor::Collar, yoyLeg, std::vector<Rate>{0.01}); });
    {
        YoYInflationCapFloor collar(YoYInflationCapFloor::Collar, yoyLeg, {0.04, 0.05}, {0.01});
        given("yoy/start", [&] { return collar.startDate().serialNumber(); });
        given("yoy/maturity", [&] { return collar.maturityDate().serialNumber(); });
        given("yoy/optionlet", [&]() -> json {
            const auto one = collar.optionlet(2);
            return {one->startDate().serialNumber(), one->maturityDate().serialNumber(), one->capRates()[0],
                    one->floorRates()[0]};
        });
        given("yoy/last coupon", [&] { return collar.lastYoYInflationCoupon()->date().serialNumber(); });
        refused("yoy/optionlet 5", [&] { collar.optionlet(4); });
        refused("yoy/argument type", [&] {
            BareArguments a;
            collar.setupArguments(&a);
        });
        given("yoy/atm rate", [&] { return collar.atmRate(**curve); });
        given("yoy/arguments", [&]() -> json {
            YoYInflationCapFloor::arguments a;
            collar.setupArguments(&a);
            json fixings = json::array(), payments = json::array();
            for (Size i = 0; i < a.fixingDates.size(); ++i) {
                fixings.push_back(a.fixingDates[i].serialNumber());
                payments.push_back(a.payDates[i].serialNumber());
            }
            return {{"capRates", a.capRates}, {"floorRates", a.floorRates}, {"gearings", a.gearings},
                    {"spreads", a.spreads},   {"nominals", a.nominals},     {"accrualTimes", a.accrualTimes},
                    {"fixingDates", fixings}, {"payDates", payments}};
        });
        YoYInflationCapFloor none(YoYInflationCapFloor::Cap, Leg(), std::vector<Rate>{0.01});
        refused("yoy/start of no leg", [&] { none.startDate(); });
        refused("yoy/maturity of no leg", [&] { none.maturityDate(); });
        YoYInflationCapFloor other(YoYInflationCapFloor::Cap, fixed, std::vector<Rate>{0.01});
        refused("yoy/fixed coupon", [&] {
            YoYInflationCapFloor::arguments a;
            other.setupArguments(&a);
        });
        given("yoy/start of a fixed coupon", [&] { return other.startDate().serialNumber(); });
        given("yoy/last coupon of a fixed leg", [&] { return other.lastYoYInflationCoupon() == nullptr; });
        given("yoy/type", [&] {
            std::ostringstream s;
            s << YoYInflationCapFloor::Cap << " " << YoYInflationCapFloor::Floor << " "
              << YoYInflationCapFloor::Collar;
            return s.str();
        });
    }
    const auto yoyArguments = [](Size n) {
        auto a = arguments<YoYInflationCapFloor::arguments>(n);
        a.payDates.resize(n);
        a.type = YoYInflationCapFloor::Collar;
        return a;
    };
    refused("yoy/arguments/pay dates", [&] { auto a = yoyArguments(2); a.payDates.resize(1); a.validate(); });
    refused("yoy/arguments/accrual times", [&] { auto a = yoyArguments(2); a.accrualTimes.resize(3); a.validate(); });
    refused("yoy/arguments/cap rates", [&] { auto a = yoyArguments(2); a.capRates.resize(1); a.validate(); });
    refused("yoy/arguments/floor rates", [&] { auto a = yoyArguments(2); a.floorRates.resize(1); a.validate(); });
    refused("yoy/arguments/gearings", [&] { auto a = yoyArguments(2); a.gearings.resize(1); a.validate(); });
    refused("yoy/arguments/spreads", [&] { auto a = yoyArguments(2); a.spreads.resize(1); a.validate(); });
    refused("yoy/arguments/nominals", [&] { auto a = yoyArguments(2); a.nominals.resize(1); a.validate(); });

    // caps on a price index
    const auto cpi = [&](const ext::shared_ptr<ZeroInflationIndex>& index, const Calendar& fixing,
                         const Calendar& payment, const Period& lag, CPI::InterpolationType interpolation) {
        return CPICapFloor(Option::Call, 100.0, today, 100.0, today + 5 * Years, fixing, Following, payment,
                           Following, 0.02, index, lag, interpolation);
    };
    refused("cpi/no index", [&] { cpi(nullptr, TARGET(), TARGET(), 3 * Months, CPI::Flat); });
    refused("cpi/no fixing calendar", [&] { cpi(hicp, Calendar(), TARGET(), 3 * Months, CPI::Flat); });
    refused("cpi/no payment calendar", [&] { cpi(hicp, TARGET(), Calendar(), 3 * Months, CPI::Flat); });
    const std::vector<std::pair<std::string, Period>> lags = {
        {"0D", 0 * Days},  {"20D", 20 * Days}, {"2W", 2 * Weeks}, {"1M", 1 * Months},
        {"40D", 40 * Days}, {"3M", 3 * Months}, {"1Y", 1 * Years}};
    for (const auto& lag : lags) {
        refused("cpi/flat/" + lag.first, [&] { cpi(hicp, TARGET(), TARGET(), lag.second, CPI::Flat); });
        refused("cpi/linear/" + lag.first, [&] { cpi(hicp, TARGET(), TARGET(), lag.second, CPI::Linear); });
    }
    refused("cpi/argument type", [&] {
        BareArguments a;
        cpi(hicp, TARGET(), TARGET(), 3 * Months, CPI::Flat).setupArguments(&a);
    });
    out.write();
    return 0;
}
