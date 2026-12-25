// migration-harness/cpp/probes/v143_pe_cdsengines/probe.cpp
//
// Pins MidPointCdsEngine and IntegralCdsEngine
// (ql/pricingengines/credit/{midpoint,integral}cdsengine.cpp) on the same swaps:
//
//   * accrual settled or not, protection paid at default or at the period end;
//   * both sides, an upfront, protection starting today, earlier and later;
//   * flows on the reference date of the discount curve, kept or dropped;
//   * a claim that includes accrued interest of a bond, so that the claim depends
//     on the default date;
//   * integration steps of a day, a week and a month, and one longer than a coupon
//     period. A step of zero days, weeks, months or years is refused.
//
// Every case prints its inputs, so the test rebuilds it from the reference.
//
// Emits JSON on stdout; stored as references/v143/pe/cdsengines.json.

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/instruments/claim.hpp>
#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/pricingengines/credit/integralcdsengine.hpp>
#include <ql/pricingengines/credit/midpointcdsengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/interpolatedhazardratecurve.hpp>
#include <ql/termstructures/yield/discountcurve.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>

using namespace QuantLib;

namespace {

bool firstEmitted = false;
const Date kEval(17, June, 2026);

struct Inputs {
    std::string engine = "midpoint";
    Integer stepLength = 0;
    TimeUnit stepUnit = Days;
    int includeSettlement = -1; // -1: not given
    int side = Protection::Buyer;
    bool hasUpfront = false;
    Date start = Date(20, March, 2026);
    Date protectionStart = kEval;
    Date upfrontDate = Date();
    bool settlesAccrual = true;
    bool paysAtDefaultTime = true;
    std::string claim = "face";
};

// A claim that depends on the default date.
class DecayingClaim : public Claim {
  public:
    Real amount(const Date& d, Real notional, Real recovery) const override {
        return notional * (1.0 - recovery - 0.0001 * Real(d - Date(17, June, 2026)));
    }
};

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
              << "    \"engine\": \"" << in.engine << "\", \"step_length\": " << in.stepLength
              << ", \"step_unit\": " << int(in.stepUnit) << ",\n"
              << "    \"include_settlement\": "
              << (in.includeSettlement < 0 ? "null" : boolean(in.includeSettlement == 1))
              << ", \"side\": " << in.side << ", \"has_upfront\": " << boolean(in.hasUpfront)
              << ",\n"
              << "    \"start\": " << serial(in.start)
              << ", \"protection_start\": " << serial(in.protectionStart)
              << ", \"upfront_date\": " << serial(in.upfrontDate) << ",\n"
              << "    \"settles_accrual\": " << boolean(in.settlesAccrual)
              << ", \"pays_at_default_time\": " << boolean(in.paysAtDefaultTime)
              << ", \"claim\": \"" << in.claim << "\",\n";

    const Schedule schedule(in.start, Date(20, June, 2031), 3 * Months, WeekendsOnly(), Following,
                            Unadjusted, DateGeneration::CDS, false);
    ext::shared_ptr<Claim> claim;
    if (in.claim == "decaying")
        claim = ext::make_shared<DecayingClaim>();
    const DayCounter dc = Actual360();
    ext::shared_ptr<CreditDefaultSwap> cds;
    if (in.hasUpfront) {
        cds = ext::make_shared<CreditDefaultSwap>(
            Protection::Side(in.side), 10000000.0, 0.03, 0.01, schedule, Following, dc,
            in.settlesAccrual, in.paysAtDefaultTime, in.protectionStart, in.upfrontDate, claim,
            Actual360(true));
    } else {
        cds = ext::make_shared<CreditDefaultSwap>(Protection::Side(in.side), 10000000.0, 0.01,
                                                  schedule, Following, dc, in.settlesAccrual,
                                                  in.paysAtDefaultTime, in.protectionStart, claim,
                                                  Actual360(true));
    }

    const std::vector<Date> dates = {kEval,        kEval + 60,   kEval + 200, kEval + 500,
                                     kEval + 1100, kEval + 2000, kEval + 4000};
    const std::vector<Real> dfs = {1.0, 0.996, 0.985, 0.955, 0.9, 0.81, 0.62};
    const std::vector<Real> hazard = {0.01, 0.012, 0.015, 0.02, 0.022, 0.03, 0.035};
    const Handle<YieldTermStructure> discount(
        ext::make_shared<DiscountCurve>(dates, dfs, Actual365Fixed()));
    const Handle<DefaultProbabilityTermStructure> probability(
        ext::make_shared<InterpolatedHazardRateCurve<BackwardFlat>>(dates, hazard,
                                                                    Actual365Fixed()));
    ext::optional<bool> includeSettlement;
    if (in.includeSettlement >= 0)
        includeSettlement = in.includeSettlement == 1;
    if (in.engine == "midpoint")
        cds->setPricingEngine(
            ext::make_shared<MidPointCdsEngine>(probability, 0.4, discount, includeSettlement));
    else
        cds->setPricingEngine(ext::make_shared<IntegralCdsEngine>(
            Period(in.stepLength, in.stepUnit), probability, 0.4, discount, includeSettlement));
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

    struct Engine {
        std::string key, name;
        Integer length;
        TimeUnit unit;
    };
    const std::vector<Engine> engines = {{"midpoint", "midpoint", 0, Days},
                                         {"integral_1w", "integral", 1, Weeks},
                                         {"integral_1m", "integral", 1, Months}};
    for (const Engine& e : engines) {
        Inputs base;
        base.engine = e.name;
        base.stepLength = e.length;
        base.stepUnit = e.unit;
        for (const bool accrual : {true, false}) {
            for (const bool atDefault : {true, false}) {
                Inputs in = base;
                in.settlesAccrual = accrual;
                in.paysAtDefaultTime = atDefault;
                in.claim = atDefault ? "face" : "decaying";
                emit(e.key + "_accrual_" + boolean(accrual) + "_at_default_" + boolean(atDefault),
                     in);
            }
        }
        Inputs in = base;
        in.claim = "decaying";
        emit(e.key + "_decaying_claim", in);
        in = base;
        in.side = Protection::Seller;
        in.hasUpfront = true;
        emit(e.key + "_seller_upfront", in);
        in.upfrontDate = kEval;
        emit(e.key + "_upfront_today", in);
        in.includeSettlement = 1;
        emit(e.key + "_upfront_today_included", in);
        in.includeSettlement = 0;
        emit(e.key + "_upfront_today_excluded", in);
        in = base;
        in.start = Date(20, March, 2024);
        in.protectionStart = Date(1, April, 2024);
        emit(e.key + "_seasoned", in);
        in = base;
        in.protectionStart = Date(1, August, 2026);
        emit(e.key + "_protection_starts_later", in);
    }
    {
        Inputs in;
        in.engine = "integral";
        in.stepLength = 1;
        in.stepUnit = Days;
        emit("integral_1d", in);
        in.stepUnit = Years;
        emit("integral_1y", in);
        in.stepLength = 0;
        for (const TimeUnit unit : {Days, Weeks, Months, Years}) {
            in.stepUnit = unit;
            emit("integral_zero_step_" + std::to_string(int(unit)), in);
        }
    }

    std::cout << "\n}\n";
    return 0;
}
