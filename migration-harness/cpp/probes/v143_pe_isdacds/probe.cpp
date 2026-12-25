// migration-harness/cpp/probes/v143_pe_isdacds/probe.cpp
//
// Pins IsdaCdsEngine (ql/pricingengines/credit/isdacdsengine.cpp):
//
//   * every combination of the three numerical flags;
//   * every curve pair the engine accepts, and an error for every other one. The
//     engine integrates between the curve nodes assuming flat forwards and flat
//     hazard rates, so a linear, zero or density curve must be refused, not priced;
//   * nodes that end before the swap does: the protection leg stops at the last node;
//   * a seasoned swap, protection starting later, an upfront, both sides, and the
//     flow dates that fall on the evaluation date;
//   * rates close to zero, where the Taylor branch replaces the division;
//   * all the other preconditions: day counters of the curves and of the coupons,
//     reference dates, accrual settlement, payment at default, the claim.
//
// Every case prints its inputs, so the test rebuilds it from the reference.
//
// Emits JSON on stdout; stored as references/v143/pe/isdacds.json.

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/instruments/claim.hpp>
#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/forwardflatinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/pricingengines/credit/isdacdsengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/credit/interpolateddefaultdensitycurve.hpp>
#include <ql/termstructures/credit/interpolatedhazardratecurve.hpp>
#include <ql/termstructures/credit/interpolatedsurvivalprobabilitycurve.hpp>
#include <ql/termstructures/yield/discountcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/forwardcurve.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/time/schedule.hpp>

using namespace QuantLib;

namespace {

bool firstEmitted = false;
const Date kEval(17, June, 2026);

struct Inputs {
    std::string yield = "discount";
    std::string credit = "hazard";
    int numericalFix = IsdaCdsEngine::Taylor;
    int accrualBias = IsdaCdsEngine::HalfDayBias;
    int forwards = IsdaCdsEngine::Piecewise;
    int includeSettlement = -1; // -1: not given
    int side = Protection::Buyer;
    bool hasUpfront = false;
    Date start = Date(20, March, 2026);
    Date end = Date(20, June, 2031);
    Date protectionStart = kEval;
    Date upfrontDate = Date();
    std::string dayCounter = "act360";
    bool settlesAccrual = true;
    bool paysAtDefaultTime = true;
    std::string claim = "face";
    Date curveDate = kEval; // reference date of both curves
};

class HalfClaim : public Claim {
  public:
    Real amount(const Date&, Real notional, Real recovery) const override {
        return 0.5 * notional * (1.0 - recovery);
    }
};

std::vector<Date> nodes(const Date& d, bool shortGrid = false) {
    if (shortGrid)
        return {d, d + 200, d + 700, d + 1100};
    return {d, d + 60, d + 200, d + 500, d + 1100, d + 2000, d + 4000};
}

std::vector<Real> firstN(std::vector<Real> v, Size n) {
    v.resize(n);
    return v;
}

std::vector<ext::shared_ptr<RateHelper>> deposits() {
    std::vector<ext::shared_ptr<RateHelper>> helpers;
    const int years[] = {1, 2, 4, 7};
    const Real quotes[] = {0.030, 0.034, 0.036, 0.041};
    for (Size i = 0; i < 4; ++i)
        helpers.push_back(ext::make_shared<DepositRateHelper>(
            quotes[i], years[i] * Years, 0, WeekendsOnly(), Following, false, Actual365Fixed()));
    return helpers;
}

ext::shared_ptr<YieldTermStructure> yieldCurve(const std::string& name, const Date& d) {
    const DayCounter dc = Actual365Fixed();
    const std::vector<Real> dfs = {1.0, 0.996, 0.985, 0.955, 0.9, 0.81, 0.62};
    const std::vector<Real> fwds = {0.02, 0.025, 0.03, 0.028, 0.035, 0.04, 0.045};
    if (name == "flat")
        return ext::make_shared<FlatForward>(d, 0.03, dc);
    if (name == "flat_zero")
        return ext::make_shared<FlatForward>(d, 0.0, dc);
    if (name == "flat_act360")
        return ext::make_shared<FlatForward>(d, 0.03, Actual360());
    if (name == "discount")
        return ext::make_shared<InterpolatedDiscountCurve<LogLinear>>(nodes(d), dfs, dc);
    if (name == "discount_short") {
        auto c = ext::make_shared<InterpolatedDiscountCurve<LogLinear>>(nodes(d, true),
                                                                        firstN(dfs, 4), dc);
        c->enableExtrapolation();
        return c;
    }
    if (name == "discount_linear")
        return ext::make_shared<InterpolatedDiscountCurve<Linear>>(nodes(d), dfs, dc);
    if (name == "forward_backward_flat")
        return ext::make_shared<InterpolatedForwardCurve<BackwardFlat>>(nodes(d), fwds, dc);
    if (name == "forward_forward_flat")
        return ext::make_shared<InterpolatedForwardCurve<ForwardFlat>>(nodes(d), fwds, dc);
    if (name == "forward_linear")
        return ext::make_shared<InterpolatedForwardCurve<Linear>>(nodes(d), fwds, dc);
    if (name == "zero_linear")
        return ext::make_shared<InterpolatedZeroCurve<Linear>>(nodes(d), fwds, dc);
    if (name == "piecewise_discount")
        return ext::make_shared<PiecewiseYieldCurve<Discount, LogLinear>>(d, deposits(), dc);
    if (name == "piecewise_forward")
        return ext::make_shared<PiecewiseYieldCurve<ForwardRate, BackwardFlat>>(d, deposits(), dc);
    if (name == "piecewise_zero")
        return ext::make_shared<PiecewiseYieldCurve<ZeroYield, Linear>>(d, deposits(), dc);
    QL_FAIL("unknown yield curve " << name);
}

ext::shared_ptr<DefaultProbabilityTermStructure> creditCurve(const std::string& name,
                                                             const Date& d) {
    const DayCounter dc = Actual365Fixed();
    const std::vector<Real> survival = {1.0, 0.998, 0.99, 0.97, 0.92, 0.83, 0.65};
    const std::vector<Real> hazard = {0.01, 0.012, 0.015, 0.02, 0.022, 0.03, 0.035};
    if (name == "flat")
        return ext::make_shared<FlatHazardRate>(d, 0.02, dc);
    if (name == "flat_tiny")
        return ext::make_shared<FlatHazardRate>(d, 1.0e-5, dc);
    if (name == "flat_act360")
        return ext::make_shared<FlatHazardRate>(d, 0.02, Actual360());
    if (name == "survival")
        return ext::make_shared<InterpolatedSurvivalProbabilityCurve<LogLinear>>(nodes(d), survival,
                                                                                 dc);
    if (name == "survival_linear")
        return ext::make_shared<InterpolatedSurvivalProbabilityCurve<Linear>>(nodes(d), survival,
                                                                              dc);
    if (name == "hazard")
        return ext::make_shared<InterpolatedHazardRateCurve<BackwardFlat>>(nodes(d), hazard, dc);
    if (name == "hazard_short") {
        auto c = ext::make_shared<InterpolatedHazardRateCurve<BackwardFlat>>(
            nodes(d, true), firstN(hazard, 4), dc);
        c->enableExtrapolation();
        return c;
    }
    if (name == "hazard_linear")
        return ext::make_shared<InterpolatedHazardRateCurve<Linear>>(nodes(d), hazard, dc);
    if (name == "density")
        return ext::make_shared<InterpolatedDefaultDensityCurve<Linear>>(nodes(d), hazard, dc);
    QL_FAIL("unknown credit curve " << name);
}

DayCounter couponDayCounter(const std::string& name) {
    if (name == "act360")
        return Actual360();
    if (name == "act360inc")
        return Actual360(true);
    if (name == "act365")
        return Actual365Fixed();
    if (name == "thirty360")
        return Thirty360(Thirty360::BondBasis);
    QL_FAIL("unknown day counter " << name);
}

template <class F>
std::string value(F f) {
    std::ostringstream out;
    try {
        out << std::setprecision(17) << f();
    } catch (const Error&) {
        return "null";
    }
    return out.str();
}

const char* boolean(bool b) { return b ? "true" : "false"; }

long serial(const Date& d) { return d == Date() ? 0 : d.serialNumber(); }

void emit(const std::string& key, const Inputs& in) {
    if (firstEmitted)
        std::cout << ",\n";
    firstEmitted = true;
    std::cout << "  \"" << key << "\": {\n"
              << "    \"yield\": \"" << in.yield << "\", \"credit\": \"" << in.credit << "\",\n"
              << "    \"numerical_fix\": " << in.numericalFix
              << ", \"accrual_bias\": " << in.accrualBias
              << ", \"forwards_in_coupon_period\": " << in.forwards << ",\n"
              << "    \"include_settlement\": "
              << (in.includeSettlement < 0 ? "null" : boolean(in.includeSettlement == 1)) << ",\n"
              << "    \"side\": " << in.side << ", \"has_upfront\": " << boolean(in.hasUpfront)
              << ",\n"
              << "    \"start\": " << serial(in.start) << ", \"end\": " << serial(in.end)
              << ", \"protection_start\": " << serial(in.protectionStart)
              << ", \"upfront_date\": " << serial(in.upfrontDate) << ",\n"
              << "    \"day_counter\": \"" << in.dayCounter << "\", \"settles_accrual\": "
              << boolean(in.settlesAccrual)
              << ", \"pays_at_default_time\": " << boolean(in.paysAtDefaultTime)
              << ", \"claim\": \"" << in.claim << "\",\n"
              << "    \"curve_date\": " << serial(in.curveDate) << ",\n";

    const Schedule schedule(in.start, in.end, 3 * Months, WeekendsOnly(), Following, Unadjusted,
                            DateGeneration::CDS, false);
    ext::shared_ptr<Claim> claim;
    if (in.claim == "half")
        claim = ext::make_shared<HalfClaim>();
    const DayCounter dc = couponDayCounter(in.dayCounter);
    ext::shared_ptr<CreditDefaultSwap> cds;
    if (in.hasUpfront) {
        cds = ext::make_shared<CreditDefaultSwap>(
            Protection::Side(in.side), 10000000.0, 0.03, 0.01, schedule, Following, dc,
            in.settlesAccrual, in.paysAtDefaultTime, in.protectionStart, in.upfrontDate, claim, dc);
    } else {
        cds = ext::make_shared<CreditDefaultSwap>(Protection::Side(in.side), 10000000.0, 0.01,
                                                  schedule, Following, dc, in.settlesAccrual,
                                                  in.paysAtDefaultTime, in.protectionStart, claim,
                                                  dc);
    }
    ext::optional<bool> includeSettlement;
    if (in.includeSettlement >= 0)
        includeSettlement = in.includeSettlement == 1;
    cds->setPricingEngine(ext::make_shared<IsdaCdsEngine>(
        Handle<DefaultProbabilityTermStructure>(creditCurve(in.credit, in.curveDate)), 0.4,
        Handle<YieldTermStructure>(yieldCurve(in.yield, in.curveDate)), includeSettlement,
        IsdaCdsEngine::NumericalFix(in.numericalFix), IsdaCdsEngine::AccrualBias(in.accrualBias),
        IsdaCdsEngine::ForwardsInCouponPeriod(in.forwards)));
    try {
        const Real npv = cds->NPV();
        std::cout << "    \"raises\": false,\n"
                  << "    \"npv\": " << npv << ",\n"
                  << "    \"fair_spread\": " << value([&] { return cds->fairSpread(); }) << ",\n"
                  << "    \"fair_upfront\": " << value([&] { return cds->fairUpfront(); }) << ",\n"
                  << "    \"coupon_leg_bps\": " << value([&] { return cds->couponLegBPS(); }) << ",\n"
                  << "    \"coupon_leg_npv\": " << value([&] { return cds->couponLegNPV(); }) << ",\n"
                  << "    \"default_leg_npv\": " << value([&] { return cds->defaultLegNPV(); })
                  << ",\n"
                  << "    \"upfront_npv\": " << value([&] { return cds->upfrontNPV(); }) << ",\n"
                  << "    \"upfront_bps\": " << value([&] { return cds->upfrontBPS(); }) << ",\n"
                  << "    \"accrual_rebate_npv\": " << value([&] { return cds->accrualRebateNPV(); })
                  << "\n";
    } catch (const std::exception& e) {
        const std::string what = e.what();
        std::cout << "    \"raises\": true,\n"
                  << "    \"message\": \"" << what.substr(what.rfind('\n') + 1) << "\"\n";
    }
    std::cout << "  }";
}

} // namespace

int main() {
    std::cout << std::setprecision(17) << "{\n";
    Settings::instance().evaluationDate() = kEval;

    for (int fix : {0, 1}) {
        for (int bias : {0, 1}) {
            for (int fwd : {0, 1}) {
                Inputs in;
                in.numericalFix = fix;
                in.accrualBias = bias;
                in.forwards = fwd;
                emit("flags_" + std::to_string(fix) + std::to_string(bias) + std::to_string(fwd), in);
                in.yield = "flat_zero";
                in.credit = "flat_tiny";
                emit("flags_near_zero_" + std::to_string(fix) + std::to_string(bias) +
                         std::to_string(fwd),
                     in);
            }
        }
    }

    for (const std::string& y :
         {"flat", "discount", "forward_backward_flat", "forward_forward_flat", "piecewise_discount",
          "piecewise_forward", "discount_linear", "forward_linear", "zero_linear", "piecewise_zero",
          "flat_act360"}) {
        for (const std::string& c : {"flat", "survival", "hazard"}) {
            Inputs in;
            in.yield = y;
            in.credit = c;
            emit("curves_" + y + "_" + c, in);
        }
    }
    for (const std::string& c : {"survival_linear", "hazard_linear", "density", "flat_act360"}) {
        Inputs in;
        in.credit = c;
        emit("curves_discount_" + c, in);
    }
    {
        Inputs in;
        in.yield = "discount_short";
        in.credit = "hazard_short";
        emit("nodes_end_before_maturity", in);
        in.yield = "flat";
        emit("credit_nodes_end_before_maturity", in);
        in = Inputs();
        in.end = Date(20, December, 2026);
        emit("maturity_before_most_nodes", in);
    }
    {
        Inputs in;
        in.side = Protection::Seller;
        emit("seller", in);
        in.hasUpfront = true;
        emit("seller_upfront", in);
        in.side = Protection::Buyer;
        emit("buyer_upfront", in);
        in.upfrontDate = kEval;
        emit("upfront_today", in);
        in.includeSettlement = 1;
        emit("upfront_today_included", in);
        in.includeSettlement = 0;
        emit("upfront_today_excluded", in);
    }
    {
        Inputs in;
        in.protectionStart = Date(1, August, 2026);
        emit("protection_starts_later", in);
        in.start = Date(20, June, 2024);
        in.protectionStart = Date(1, July, 2024);
        emit("seasoned", in);
        in.includeSettlement = 1;
        emit("seasoned_included", in);
        // The first coupon pays on 22 June 2026 for the accrual period ending on the 21st.
        in.start = Date(20, March, 2026);
        in.protectionStart = Date(20, June, 2026);
        emit("protection_starts_at_coupon_end", in);
        in.protectionStart = Date(22, June, 2026);
        emit("protection_starts_on_payment_date", in);
        in.includeSettlement = 0;
        emit("protection_starts_on_payment_date_excluded", in);
    }
    for (const std::string& dc : {"act360inc", "act365", "thirty360"}) {
        Inputs in;
        in.dayCounter = dc;
        emit("coupon_" + dc, in);
    }
    {
        Inputs in;
        in.settlesAccrual = false;
        emit("no_accrual_settlement", in);
        in = Inputs();
        in.paysAtDefaultTime = false;
        emit("pays_at_period_end", in);
        in = Inputs();
        in.claim = "half";
        emit("other_claim", in);
        in = Inputs();
        in.curveDate = kEval + 2;
        emit("curves_start_later", in);
        in.curveDate = kEval - 1;
        in.yield = "flat";
        in.credit = "flat";
        emit("curves_start_earlier", in);
    }

    std::cout << "\n}\n";
    return 0;
}
