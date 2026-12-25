// migration-harness/cpp/probes/v143_inst_cdsinit/probe.cpp
//
// Pins what CreditDefaultSwap::init derives from its constructor arguments
// (ql/instruments/creditdefaultswap.cpp).
//
// The date-generation rule of the schedule decides three things:
//   * for every rule but CDS and CDS2015 (and for a schedule without a rule)
//     protection may not start after the schedule does;
//   * an empty trade date becomes the protection start for CDS and CDS2015, and
//     the day before it otherwise;
//   * that trade date drives the accrual rebate and the cash settlement date, so
//     a wrong one moves the NPV.
//
// Every case prints its inputs too, so the test rebuilds it from the reference.
//
// Emits JSON on stdout; stored as references/v143/inst/cdsinit.json.

#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <ql/cashflows/coupon.hpp>
#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/settings.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/schedule.hpp>

using namespace QuantLib;

namespace {

bool firstEmitted = false;

const std::vector<std::pair<std::string, int>> kRules = {
    {"Backward", DateGeneration::Backward},
    {"Forward", DateGeneration::Forward},
    {"TwentiethIMM", DateGeneration::TwentiethIMM},
    {"OldCDS", DateGeneration::OldCDS},
    {"CDS", DateGeneration::CDS},
    {"CDS2015", DateGeneration::CDS2015},
    {"none", -1},
};

const Date kStart(17, June, 2026);
const Date kEnd(20, June, 2028);

// "none" strips the rule: same dates, built with the date-list constructor.
Schedule makeSchedule(int rule) {
    if (rule < 0) {
        Schedule s(kStart, kEnd, 3 * Months, WeekendsOnly(), Following, Unadjusted,
                   DateGeneration::TwentiethIMM, false);
        return Schedule(s.dates(), WeekendsOnly(), Following);
    }
    return Schedule(kStart, kEnd, 3 * Months, WeekendsOnly(), Following, Unadjusted,
                    DateGeneration::Rule(rule), false);
}

struct Inputs {
    std::string ctor = "running";
    Date protectionStart = Date();
    Date tradeDate = Date();
    Date upfrontDate = Date();
    Natural cashSettlementDays = 3;
    bool rebatesAccrual = true;
};

long serial(const Date& d) { return d == Date() ? 0 : d.serialNumber(); }

void emit(const std::string& key, const std::string& ruleName, int rule, const Inputs& in) {
    if (firstEmitted)
        std::cout << ",\n";
    firstEmitted = true;
    std::cout << "  \"" << key << "\": {\n"
              << "    \"rule\": \"" << ruleName << "\",\n"
              << "    \"ctor\": \"" << in.ctor << "\",\n"
              << "    \"in_protection_start\": " << serial(in.protectionStart) << ",\n"
              << "    \"in_trade_date\": " << serial(in.tradeDate) << ",\n"
              << "    \"in_upfront_date\": " << serial(in.upfrontDate) << ",\n"
              << "    \"in_cash_settlement_days\": " << in.cashSettlementDays << ",\n"
              << "    \"in_rebates_accrual\": " << (in.rebatesAccrual ? "true" : "false") << ",\n";
    const Schedule schedule = makeSchedule(rule);
    std::cout << "    \"schedule\": [";
    for (Size i = 0; i < schedule.size(); ++i)
        std::cout << (i > 0 ? ", " : "") << schedule[i].serialNumber();
    std::cout << "],\n";
    try {
        ext::shared_ptr<CreditDefaultSwap> cds;
        if (in.ctor == "running") {
            cds = ext::make_shared<CreditDefaultSwap>(
                Protection::Buyer, 10000000.0, 0.01, schedule, Following, Actual360(), true, true,
                in.protectionStart, ext::shared_ptr<Claim>(), Actual360(true), in.rebatesAccrual,
                in.tradeDate, in.cashSettlementDays);
        } else {
            cds = ext::make_shared<CreditDefaultSwap>(
                Protection::Buyer, 10000000.0, 0.02, 0.01, schedule, Following, Actual360(), true,
                true, in.protectionStart, in.upfrontDate, ext::shared_ptr<Claim>(),
                Actual360(true), in.rebatesAccrual, in.tradeDate, in.cashSettlementDays);
        }
        std::cout << "    \"raises\": false,\n"
                  << "    \"protection_start\": " << cds->protectionStartDate().serialNumber() << ",\n"
                  << "    \"protection_end\": " << cds->protectionEndDate().serialNumber() << ",\n"
                  << "    \"trade_date\": " << cds->tradeDate().serialNumber() << ",\n"
                  << "    \"upfront_date\": " << cds->upfrontPayment()->date().serialNumber() << ",\n"
                  << "    \"upfront_amount\": " << cds->upfrontPayment()->amount() << ",\n"
                  << "    \"rebates_accrual\": " << (cds->rebatesAccrual() ? "true" : "false") << ",\n";
        if (cds->accrualRebate() != nullptr) {
            std::cout << "    \"rebate_date\": " << cds->accrualRebate()->date().serialNumber() << ",\n"
                      << "    \"rebate_amount\": " << cds->accrualRebate()->amount() << ",\n";
        }
        std::cout << "    \"n_coupons\": " << cds->coupons().size() << ",\n"
                  << "    \"last_coupon_amount\": " << cds->coupons().back()->amount() << "\n";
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
    Settings::instance().evaluationDate() = Date(17, June, 2026);

    for (const auto& [name, rule] : kRules) {
        const Date first = makeSchedule(rule)[0];
        for (const std::string& ctor : {"running", "upfront"}) {
            Inputs in;
            in.ctor = ctor;
            const std::string base = name + "_" + ctor;

            emit(base + "_defaults", name, rule, in);
            // Mid-coupon start: allowed only after the Big Bang.
            in.protectionStart = first + 40;
            emit(base + "_late_protection", name, rule, in);
            in.protectionStart = first - 5;
            emit(base + "_early_protection", name, rule, in);
            in.protectionStart = first;
            in.cashSettlementDays = 0;
            emit(base + "_no_settlement_lag", name, rule, in);
            in.cashSettlementDays = 3;
            in.tradeDate = first + 30;
            emit(base + "_seasoned_trade", name, rule, in);
            in.rebatesAccrual = false;
            emit(base + "_no_rebate", name, rule, in);
        }
        // The explicit upfront date is the only one that counts: the date implied by
        // the trade date is before the protection start here, and must not be checked.
        Inputs in;
        in.ctor = "upfront";
        in.protectionStart = first;
        in.tradeDate = first - 30;
        in.upfrontDate = first + 2;
        emit(name + "_upfront_old_trade", name, rule, in);
        in.upfrontDate = first - 1;
        in.tradeDate = first;
        emit(name + "_upfront_too_early", name, rule, in);
    }

    std::cout << "\n}\n";
    return 0;
}
