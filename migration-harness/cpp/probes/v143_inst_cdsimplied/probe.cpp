// migration-harness/cpp/probes/v143_inst_cdsimplied/probe.cpp
//
// Pins CreditDefaultSwap::impliedHazardRate and conventionalSpread
// (ql/instruments/creditdefaultswap.cpp).
//
//   * impliedHazardRate returns the hazard rate; conventionalSpread returns the
//     fair spread the engine reports at the solved hazard rate;
//   * both build a flat hazard curve that starts on the evaluation date, moved to
//     Monday on a weekend, and not on the reference date of the discount curve;
//   * the solver starts at spread / (1 - recovery) with a step of a tenth of it, so
//     a zero running spread cannot be solved;
//   * the ISDA model needs a discount curve starting on the evaluation date.
//
// Emits JSON on stdout; stored as references/v143/inst/cdsimplied.json.

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>

using namespace QuantLib;

namespace {

bool firstEmitted = false;

struct Inputs {
    Date eval = Date(17, June, 2026);
    Integer curveLag = 0; // days from the evaluation date to the discount curve
    Date start = Date(20, March, 2026);
    Date protectionStart = Date(17, June, 2026);
    int side = Protection::Buyer;
    Real spread = 0.01;
    Real upfront = 0.0;
    Real target = 0.0;
    Real recovery = 0.4;
    Real accuracy = 1.0e-8;
    std::string dayCounter = "act365";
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

void emit(const std::string& key, const Inputs& in) {
    Settings::instance().evaluationDate() = in.eval;
    if (firstEmitted)
        std::cout << ",\n";
    firstEmitted = true;
    const Schedule schedule(in.start, Date(20, June, 2031), 3 * Months, WeekendsOnly(), Following,
                            Unadjusted, DateGeneration::CDS, false);
    const CreditDefaultSwap cds(Protection::Side(in.side), 10000000.0, in.upfront, in.spread,
                                schedule, Following, Actual360(), true, true, in.protectionStart,
                                Date(), ext::shared_ptr<Claim>(), Actual360(true));
    const Handle<YieldTermStructure> discount(
        ext::make_shared<FlatForward>(in.eval + in.curveLag, 0.03, Actual365Fixed()));
    const DayCounter dc =
        in.dayCounter == "act365" ? DayCounter(Actual365Fixed()) : DayCounter(Actual360());
    std::cout << "  \"" << key << "\": {\n"
              << "    \"eval_date\": " << in.eval.serialNumber()
              << ", \"curve_date\": " << (in.eval + in.curveLag).serialNumber()
              << ", \"start\": " << in.start.serialNumber()
              << ", \"protection_start\": " << in.protectionStart.serialNumber() << ",\n"
              << "    \"side\": " << in.side << ", \"spread\": " << in.spread
              << ", \"upfront\": " << in.upfront << ", \"target\": " << in.target
              << ", \"recovery\": " << in.recovery << ", \"accuracy\": " << in.accuracy
              << ", \"day_counter\": \"" << in.dayCounter << "\",\n";
    const auto hazard = [&](CreditDefaultSwap::PricingModel model) {
        return value([&] {
            return cds.impliedHazardRate(in.target, discount, dc, in.recovery, in.accuracy, model);
        });
    };
    const auto spread = [&](CreditDefaultSwap::PricingModel model) {
        return value([&] { return cds.conventionalSpread(in.recovery, discount, dc, model); });
    };
    std::cout << "    \"hazard_default_arguments\": "
              << value([&] { return cds.impliedHazardRate(in.target, discount, dc); }) << ",\n"
              << "    \"hazard_midpoint\": " << hazard(CreditDefaultSwap::Midpoint) << ",\n"
              << "    \"hazard_isda\": " << hazard(CreditDefaultSwap::ISDA) << ",\n"
              << "    \"spread_default_model\": "
              << value([&] { return cds.conventionalSpread(in.recovery, discount, dc); }) << ",\n"
              << "    \"spread_midpoint\": " << spread(CreditDefaultSwap::Midpoint) << ",\n"
              << "    \"spread_isda\": " << spread(CreditDefaultSwap::ISDA) << "\n"
              << "  }";
}

} // namespace

int main() {
    std::cout << std::setprecision(17) << "{\n";

    emit("base", Inputs());
    {
        Inputs in;
        in.side = Protection::Seller;
        in.upfront = 0.03;
        emit("seller_upfront", in);
        in.side = Protection::Buyer;
        emit("buyer_upfront", in);
        in.upfront = -0.02;
        emit("buyer_negative_upfront", in);
    }
    {
        Inputs in;
        in.target = 150000.0;
        in.recovery = 0.25;
        emit("target", in);
        in.accuracy = 1.0e-12;
        emit("target_tight_accuracy", in);
        in.accuracy = 1.0e-3;
        emit("target_coarse_accuracy", in);
    }
    {
        Inputs in;
        in.curveLag = 2;
        emit("spot_discount_curve", in);
        in = Inputs();
        in.dayCounter = "act360";
        emit("hazard_curve_act360", in);
        in = Inputs();
        in.eval = Date(20, June, 2026); // a Saturday
        in.protectionStart = in.eval;
        in.start = in.eval;
        emit("weekend", in);
        in = Inputs();
        in.start = Date(20, March, 2024);
        in.protectionStart = Date(1, April, 2024);
        emit("seasoned", in);
        in = Inputs();
        in.spread = 0.0;
        in.upfront = 0.03;
        emit("no_running_spread", in);
        in = Inputs();
        in.spread = 0.25;
        emit("distressed", in);
        in = Inputs();
        in.target = 9000000.0; // more than the protection can be worth
        emit("unreachable_target", in);
    }

    std::cout << "\n}\n";
    return 0;
}
