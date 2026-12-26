// migration-harness/cpp/probes/java/instruments/bond_yields_probe.cpp
// Yields and prices of a bond through its own methods: the solver and its settings, days without a notional,
// and what a bond makes of its coupons.

#include <ql/version.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/instruments/bonds/amortizingfixedratebond.hpp>
#include <ql/instruments/bonds/fixedratebond.hpp>
#include <ql/instruments/bonds/zerocouponbond.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/instruments/bond/yields", QL_VERSION, "bond_yields_probe");
    Settings::instance().evaluationDate() = Date(16, September, 2015);
    const auto tried = [](const std::function<json()>& f) -> json {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    };

    const TARGET target;
    const Thirty360 thirty(Thirty360::BondBasis);
    const DayCounter isma = ActualActual(ActualActual::ISMA);
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(Date(16, September, 2015), 0.03,
                                                                         Actual365Fixed()));
    const Schedule schedule(Date(20, March, 2014), Date(7, October, 2020), 6 * Months, target, Unadjusted, Unadjusted,
                            DateGeneration::Backward, false);
    const std::vector<std::pair<std::string, ext::shared_ptr<Bond>>> bonds = {
        {"fixed", ext::make_shared<FixedRateBond>(2, 1000.0, schedule, std::vector<Rate>{0.03, 0.04}, thirty)},
        {"amortizing", ext::make_shared<AmortizingFixedRateBond>(
                           2, std::vector<Real>{100.0, 100.0, 70.0, 70.0, 30.0}, schedule, std::vector<Rate>{0.05},
                           thirty)},
        {"zero", ext::make_shared<ZeroCouponBond>(3, target, 100.0, Date(15, June, 2023), Following, 101.0,
                                                  Date(15, June, 2014))}};
    const std::vector<Compounding> compoundings = {Simple, Compounded, Continuous, SimpleThenCompounded,
                                                   CompoundedThenSimple};

    for (const auto& entry : bonds) {
        const std::string name = entry.first;
        const ext::shared_ptr<Bond> bond = entry.second;
        bond->setPricingEngine(ext::make_shared<DiscountingBondEngine>(curve));
        for (const Compounding compounding : compoundings) {
            json seen = json::object();
            for (const auto type : {Bond::Price::Clean, Bond::Price::Dirty}) {
                const Bond::Price price(95.0, type);
                const std::string kind = type == Bond::Price::Clean ? "clean" : "dirty";
                seen[kind] = tried([&] { return bond->yield(price, isma, compounding, Semiannual); });
                seen[kind + " later"] = tried(
                    [&] { return bond->yield(price, isma, compounding, Semiannual, Date(7, April, 2016)); });
                // a coarse accuracy shows the way that the solver takes
                for (const Real accuracy : {1.0e-1, 1.0e-2, 1.0e-3})
                    seen[kind + " coarse"].push_back(tried([&] {
                        return bond->yield(price, isma, compounding, Semiannual, Date(), accuracy, 100, 0.12);
                    }));
                seen[kind + " theoretical"] = tried([&] {
                    return bond->yield(isma, compounding, Semiannual, 1.0e-3, 100, 0.12, type);
                });
            }
            out.addCase("yield/" + name + "/" + std::to_string(compounding), {{"compounding", int(compounding)}},
                        seen);
        }
        const Date maturity = bond->maturityDate();
        for (const Date& settlement : {Date(), Date(7, April, 2016), maturity - 1, maturity, maturity + 1}) {
            const auto yield = [&](const Bond::Price& price, Size evaluations, Rate guess) {
                return tried([&] {
                    return bond->yield(price, isma, Compounded, Annual, settlement, 1.0e-8, evaluations, guess);
                });
            };
            const json seen = {
                {"clean", tried([&] { return bond->cleanPrice(0.05, isma, Compounded, Annual, settlement); })},
                {"dirty", tried([&] { return bond->dirtyPrice(0.05, isma, Compounded, Annual, settlement); })},
                {"accrued", tried([&] { return bond->accruedAmount(settlement); })},
                {"next rate", tried([&] { return bond->nextCouponRate(settlement); })},
                {"previous rate", tried([&] { return bond->previousCouponRate(settlement); })},
                {"yield", yield(Bond::Price(95.0, Bond::Price::Clean), 100, 0.05)},
                {"no price", yield(Bond::Price(), 100, 0.05)},
                {"negative price", yield(Bond::Price(-95.0, Bond::Price::Dirty), 100, 0.05)},
                {"few evaluations", yield(Bond::Price(95.0, Bond::Price::Clean), 3, 0.5)},
                {"negative guess", yield(Bond::Price(95.0, Bond::Price::Clean), 100, -0.9)}};
            const Date::serial_type offset = settlement == Date() ? 0 : settlement.serialNumber();
            out.addCase("settlement/" + name + "/" + std::to_string(offset), {{"settlement", offset}}, seen);
        }
    }

    // the maturity is the date of the last coupon given, whatever its order
    const auto coupon = [&](Date start, Date end, Real nominal) {
        return ext::make_shared<FixedRateCoupon>(end, nominal, 0.03, thirty, start, end);
    };
    const Date d0(20, March, 2015), d1(20, March, 2016), d2(20, March, 2017), d3(20, March, 2018);
    const auto shape = [](const Bond& bond) {
        json flows = json::array(), notionals = json::array();
        for (const auto& flow : bond.cashflows())
            flows.push_back({flow->date().serialNumber(), flow->amount()});
        for (const Real n : bond.notionals())
            notionals.push_back(n);
        return json{{"flows", flows},
                    {"notionals", notionals},
                    {"start", bond.startDate().serialNumber()},
                    {"maturity", bond.maturityDate().serialNumber()}};
    };
    out.addCase("coupons in another order", json::object(),
                shape(Bond(2, target, Date(),
                           {coupon(d1, d2, 100.0), coupon(d2, d3, 100.0), coupon(d0, d1, 100.0)})));
    // notionals that are close are the same
    for (const Integer units : {10, 40, 50, 100}) {
        const Real other = 100.0 * (1.0 + units * QL_EPSILON);
        out.addCase("close notionals/" + std::to_string(units), {{"units", units}},
                    shape(Bond(2, target, Date(), {coupon(d0, d1, 100.0), coupon(d1, d2, other)}))["notionals"].size());
    }
    out.write();
    return 0;
}
