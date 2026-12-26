// migration-harness/cpp/probes/cashflows/cash_flows_yield_probe.cpp
// The yield functions of CashFlows and BondFunctions, and the curve based ones next to them, before, on and after
// ex-coupon dates and payment dates: a flow that trades ex-coupon counts as time but not as money.

#include <ql/version.hpp>
#include <ql/cashflows/cashflows.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/simplecashflow.hpp>
#include <ql/instruments/bond.hpp>
#include <ql/pricingengines/bond/bondfunctions.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <cmath>
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    typedef std::map<std::string, std::function<Real()>> Functions;

    json read(const Functions& functions) {
        json out = json::object();
        for (const auto& [name, f] : functions) {
            try {
                const Real x = f();
                if (std::isnan(x))
                    out[name] = "nan";
                else if (std::isinf(x))
                    out[name] = x > 0.0 ? "inf" : "-inf";
                else
                    out[name] = x;
            } catch (const Error& e) {
                // the solver giving up is not the same as arguments that are refused
                const bool solver = std::string(e.what()).find("unable to bracket root") != std::string::npos;
                out[name] = solver ? "no root" : "error";
            }
        }
        return out;
    }

    struct Quoted {
        std::string name;
        InterestRate rate;
    };

    const Date start(15, March, 2024), end(15, March, 2028);

    Leg coupons(bool exCoupon) {
        const Schedule schedule(start, end, 6 * Months, TARGET(), Unadjusted, Unadjusted, DateGeneration::Backward,
                                false);
        FixedRateLeg leg(schedule);
        leg.withNotionals(100.0).withCouponRates(0.04, Actual365Fixed()).withPaymentAdjustment(Following);
        if (exCoupon)
            leg.withExCouponPeriod(7 * Days, NullCalendar(), Unadjusted, false);
        return leg;
    }

    Leg leg(const std::string& name) {
        if (name == "empty")
            return {};
        if (name == "amounts")
            return {ext::make_shared<SimpleCashFlow>(-20.0, Date(1, September, 2025)),
                    ext::make_shared<SimpleCashFlow>(60.0, Date(16, March, 2026)),
                    ext::make_shared<SimpleCashFlow>(80.0, end)};
        Leg result = coupons(name == "ex-coupon");
        if (name == "with amounts between the coupons") {
            // none of the coupons after them starts on the date of the flow before it
            result.insert(result.begin() + 5, ext::make_shared<SimpleCashFlow>(7.0, Date(20, October, 2026)));
            result.insert(result.begin() + 2, ext::make_shared<SimpleCashFlow>(-3.0, Date(2, June, 2025)));
            result.push_back(ext::make_shared<Redemption>(100.0, end + 20));
            return result;
        }
        result.push_back(ext::make_shared<Redemption>(100.0, end));
        return result;
    }

    Functions cashFlows(const Leg& l, const InterestRate& y, const ext::optional<bool>& include, const Date& s,
                        const Date& n) {
        const auto yield = [=](Real factor) {
            const Real price = factor * CashFlows::npv(l, y, include, s, n);
            return CashFlows::yield(l, price, y.dayCounter(), y.compounding(), y.frequency(), include, s, n);
        };
        return {{"npv", [=] { return CashFlows::npv(l, y, include, s, n); }},
                {"bps", [=] { return CashFlows::bps(l, y, include, s, n); }},
                {"simple duration", [=] { return CashFlows::duration(l, y, Duration::Simple, include, s, n); }},
                {"modified duration", [=] { return CashFlows::duration(l, y, Duration::Modified, include, s, n); }},
                {"macaulay duration", [=] { return CashFlows::duration(l, y, Duration::Macaulay, include, s, n); }},
                {"convexity", [=] { return CashFlows::convexity(l, y, include, s, n); }},
                {"basis point value", [=] { return CashFlows::basisPointValue(l, y, include, s, n); }},
                {"yield value of a basis point",
                 [=] { return CashFlows::yieldValueBasisPoint(l, y, include, s, n); }},
                {"yield", [=] { return yield(1.01); }},
                {"yield for a price of the wrong sign", [=] { return yield(-1.01); }}};
    }

    Functions bondFunctions(const ext::shared_ptr<Bond>& b, const InterestRate& y, const Date& s) {
        return {{"clean price", [=] { return BondFunctions::cleanPrice(*b, y, s); }},
                {"dirty price", [=] { return BondFunctions::dirtyPrice(*b, y, s); }},
                {"bps", [=] { return BondFunctions::bps(*b, y, s); }},
                {"simple duration", [=] { return BondFunctions::duration(*b, y, Duration::Simple, s); }},
                {"modified duration", [=] { return BondFunctions::duration(*b, y, Duration::Modified, s); }},
                {"macaulay duration", [=] { return BondFunctions::duration(*b, y, Duration::Macaulay, s); }},
                {"convexity", [=] { return BondFunctions::convexity(*b, y, s); }},
                {"basis point value", [=] { return BondFunctions::basisPointValue(*b, y, s); }},
                {"yield value of a basis point", [=] { return BondFunctions::yieldValueBasisPoint(*b, y, s); }},
                {"yield", [=] {
                     return BondFunctions::yield(*b, Bond::Price(97.0, Bond::Price::Clean), y.dayCounter(),
                                                 y.compounding(), y.frequency(), s);
                 }},
                {"yield for a price of the wrong sign", [=] {
                     return BondFunctions::yield(*b, Bond::Price(-97.0, Bond::Price::Dirty), y.dayCounter(),
                                                 y.compounding(), y.frequency(), s);
                 }}};
    }

    Functions curveFunctions(const Leg& l, const Date& s, const Date& n) {
        const auto curve = ext::make_shared<FlatForward>(s, 0.03, Actual365Fixed());
        return {{"npv", [=] { return CashFlows::npv(l, *curve, ext::nullopt, s, n); }},
                {"bps", [=] { return CashFlows::bps(l, *curve, ext::nullopt, s, n); }},
                {"atm rate", [=] { return CashFlows::atmRate(l, *curve, ext::nullopt, s, n); }}};
    }

    Functions engine(const ext::shared_ptr<Bond>& b, const Date& s) {
        b->setPricingEngine(ext::make_shared<DiscountingBondEngine>(
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(s, 0.03, Actual365Fixed()))));
        return {{"npv", [=] { return b->NPV(); }}, {"settlement value", [=] { return b->settlementValue(); }}};
    }

}

int main() {
    ReferenceWriter out("cashflows/cash_flows_yield", QL_VERSION, "cash_flows_yield_probe");

    const std::vector<Quoted> rates = {
        {"30/360 semiannual", InterestRate(0.05, Thirty360(Thirty360::BondBasis), Compounded, Semiannual)},
        {"30/360 US annual negative", InterestRate(-0.01, Thirty360(Thirty360::USA), Compounded, Annual)},
        {"act/act ISMA semiannual", InterestRate(0.045, ActualActual(ActualActual::ISMA), Compounded, Semiannual)},
        {"act/365 continuous", InterestRate(0.03, Actual365Fixed(), Continuous, Annual)},
        {"act/360 simple", InterestRate(0.04, Actual360(), Simple, Annual)},
        {"act/365 simple then quarterly", InterestRate(0.06, Actual365Fixed(), SimpleThenCompounded, Quarterly)},
        {"30/360 semiannual then simple",
         InterestRate(0.05, Thirty360(Thirty360::BondBasis), CompoundedThenSimple, Semiannual)}};

    // a coupon is paid on Monday 17 March 2025 and trades ex-coupon from the 10th; the last one from 8 March 2028
    const std::vector<Date> settlements = {Date(3, March, 2025),   Date(10, March, 2025), Date(14, March, 2025),
                                           Date(17, March, 2025),  Date(1, September, 2025), Date(10, March, 2028),
                                           Date(15, March, 2028), Date(16, March, 2028)};

    // include: -1 not given, 0 no, 1 yes; a serial number of 0 is no date
    const auto add = [&](const std::string& legName, const Quoted& quoted, const Date& evaluation, int include,
                         const Date& settlement, const Date& npvDate) {
        Settings::instance().evaluationDate() = evaluation;
        const ext::optional<bool> flag = include < 0 ? ext::nullopt : ext::optional<bool>(include == 1);
        const Leg l = leg(legName);
        json expected = {{"cash flows", read(cashFlows(l, quoted.rate, flag, settlement, npvDate))}};
        if (include < 0 && settlement != Date()) {
            expected["curve"] = read(curveFunctions(l, settlement, npvDate == Date() ? settlement : npvDate));
            // the maturity date is left out: it is about the notional of the bond, not about its flows
            if (npvDate == Date() && settlement != end && (legName == "ex-coupon" || legName == "plain")) {
                const auto bond = ext::make_shared<Bond>(2, TARGET(), start, coupons(legName == "ex-coupon"));
                expected["bond"] = read(bondFunctions(bond, quoted.rate, settlement));
                expected["bond engine"] = read(engine(bond, settlement));
            }
        }
        out.addCase(legName + "/" + quoted.name + "/" + std::to_string(evaluation.serialNumber()) + "/" +
                        std::to_string(settlement.serialNumber()) + "/" + std::to_string(npvDate.serialNumber()) +
                        "/" + std::to_string(include),
                    {{"leg", legName},
                     {"rate", quoted.name},
                     {"evaluation", evaluation.serialNumber()},
                     {"settlement", settlement.serialNumber()},
                     {"npv", npvDate.serialNumber()},
                     {"include", include}},
                    expected);
    };

    for (const std::string legName : {"ex-coupon", "plain", "amounts", "with amounts between the coupons"}) {
        for (const auto& rate : rates) {
            for (const auto& settlement : settlements)
                add(legName, rate, settlement - 2, -1, settlement, Date());
            for (const auto& payment : {Date(17, March, 2025), Date(1, September, 2025), Date(15, March, 2028)})
                for (const int include : {0, 1})
                    add(legName, rate, payment - 2, include, payment, Date());
            // discounted to a later date, and with the evaluation date as settlement date
            add(legName, rate, Date(10, March, 2025), -1, Date(12, March, 2025), Date(14, March, 2025));
            add(legName, rate, Date(12, March, 2025), -1, Date(), Date());
        }
    }
    for (const auto& rate : rates)
        add("empty", rate, Date(3, March, 2025), -1, Date(5, March, 2025), Date());

    out.write();
    return 0;
}
