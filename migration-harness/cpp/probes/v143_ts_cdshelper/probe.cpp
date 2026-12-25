// migration-harness/cpp/probes/v143_ts_cdshelper/probe.cpp
//
// Pins SpreadCdsHelper and UpfrontCdsHelper
// (ql/termstructures/credit/defaultprobabilityhelpers.cpp):
//
//   * "grid": both helpers with every date generation rule and both pricing models,
//     with and without an explicit start date (a Sunday), protection starting on the
//     evaluation date and three days later. The end date is a standard CDS maturity
//     for the three CDS rules, and the start date is not adjusted for two of them;
//   * "special": evaluation dates around a roll date, accrual switches, an unknown
//     pricing model, and the upfront paid today. The upfront helper prices with
//     today's cash flows included, whatever the setting says, and puts it back;
//   * "moved": the evaluation date changes after the helper was built. The dates and
//     the swap follow;
//   * "curves": curves bootstrapped on such helpers with both models.
//
// Every case prints its inputs, so the test rebuilds it from the reference.
//
// Emits JSON on stdout; stored as references/v143/ts/cdshelper.json.

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/defaultprobabilityhelpers.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/credit/piecewisedefaultcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

bool firstEmitted = true;

struct Inputs {
    std::string kind = "spread";
    int model = CreditDefaultSwap::Midpoint;
    int rule = DateGeneration::CDS2015;
    Integer settlementDays = 0;
    Period tenor = 5 * Years;
    Date start = Date();
    Date eval = Date(17, June, 2026);
    Date movedTo = Date();
    Natural upfrontSettlementDays = 3;
    bool settlesAccrual = true;
    bool paysAtDefaultTime = true;
    bool rebatesAccrual = true;
    int includeTodaysCashFlows = -1; // -1: not set
    bool lastPeriodDayCounter = false;
};

const char* boolean(bool b) { return b ? "true" : "false"; }

long serial(const Date& d) { return d == Date() ? 0 : d.serialNumber(); }

ext::shared_ptr<CdsHelper> makeHelper(const Inputs& in,
                                      Real quote,
                                      const Handle<YieldTermStructure>& discount) {
    const auto rule = DateGeneration::Rule(in.rule);
    const auto model = CreditDefaultSwap::PricingModel(in.model);
    const DayCounter last = in.lastPeriodDayCounter ? DayCounter(Actual360(true)) : DayCounter();
    if (in.kind == "spread")
        return ext::make_shared<SpreadCdsHelper>(
            quote, in.tenor, in.settlementDays, WeekendsOnly(), Quarterly, Following, rule,
            Actual360(), 0.4, discount, in.settlesAccrual, in.paysAtDefaultTime, in.start, last,
            in.rebatesAccrual, model);
    return ext::make_shared<UpfrontCdsHelper>(
        quote, 0.01, in.tenor, in.settlementDays, WeekendsOnly(), Quarterly, Following, rule,
        Actual360(), 0.4, discount, in.upfrontSettlementDays, in.settlesAccrual,
        in.paysAtDefaultTime, in.start, last, in.rebatesAccrual, model);
}

void emit(const std::string& key, const Inputs& in) {
    std::cout << (firstEmitted ? "" : ",\n");
    firstEmitted = false;
    std::cout << "  \"" << key << "\": {\n"
              << "    \"kind\": \"" << in.kind << "\", \"model\": " << in.model
              << ", \"rule\": " << in.rule << ", \"settlement_days\": " << in.settlementDays
              << ", \"tenor_months\": " << Integer(months(in.tenor)) << ",\n"
              << "    \"start\": " << serial(in.start) << ", \"eval_date\": " << serial(in.eval)
              << ", \"moved_to\": " << serial(in.movedTo)
              << ", \"upfront_settlement_days\": " << in.upfrontSettlementDays << ",\n"
              << "    \"settles_accrual\": " << boolean(in.settlesAccrual)
              << ", \"pays_at_default_time\": " << boolean(in.paysAtDefaultTime)
              << ", \"rebates_accrual\": " << boolean(in.rebatesAccrual)
              << ", \"last_period_day_counter\": " << boolean(in.lastPeriodDayCounter)
              << ", \"include_todays_cash_flows\": "
              << (in.includeTodaysCashFlows < 0 ? "null" : boolean(in.includeTodaysCashFlows == 1))
              << ",\n";

    Settings::instance().evaluationDate() = in.eval;
    if (in.includeTodaysCashFlows < 0)
        Settings::instance().includeTodaysCashFlows() = ext::nullopt;
    else
        Settings::instance().includeTodaysCashFlows() = in.includeTodaysCashFlows == 1;

    // The curves start on the date on which the helper is priced.
    const Date pricing = in.movedTo == Date() ? in.eval : in.movedTo;
    const Handle<YieldTermStructure> discount(
        ext::make_shared<FlatForward>(pricing, 0.03, Actual365Fixed()));
    FlatHazardRate probability(pricing, 0.02, Actual365Fixed());
    std::string message;
    try {
        const auto helper = makeHelper(in, 0.01, discount);
        helper->setTermStructure(&probability);
        if (in.movedTo != Date())
            Settings::instance().evaluationDate() = in.movedTo;
        const auto swap = helper->swap();
        std::cout << "    \"earliest_date\": " << serial(helper->earliestDate())
                  << ", \"latest_date\": " << serial(helper->latestDate())
                  << ", \"pillar_date\": " << serial(helper->pillarDate())
                  << ", \"maturity_date\": " << serial(helper->maturityDate())
                  << ", \"latest_relevant_date\": " << serial(helper->latestRelevantDate()) << ",\n"
                  << "    \"trade_date\": " << serial(swap->tradeDate())
                  << ", \"protection_start\": " << serial(swap->protectionStartDate())
                  << ", \"protection_end\": " << serial(swap->protectionEndDate())
                  << ", \"upfront_date\": " << serial(swap->upfrontPayment()->date())
                  << ", \"coupons\": " << swap->coupons().size()
                  << ", \"running_spread\": " << swap->runningSpread() << ",\n"
                  << "    \"coupon_dates\": [";
        for (Size i = 0; i < swap->coupons().size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << serial(swap->coupons()[i]->date());
        std::cout << "],\n";
        const Real implied = helper->impliedQuote();
        std::cout << "    \"implied_quote\": " << implied
                  << ", \"quote_error\": " << helper->quoteError() << ",\n"
                  << "    \"setting_after\": "
                  << (Settings::instance().includeTodaysCashFlows() ?
                          boolean(*Settings::instance().includeTodaysCashFlows()) :
                          "null")
                  << ",\n";
    } catch (const std::exception& e) {
        message = e.what();
        message = message.substr(message.rfind('\n') + 1);
    }
    std::cout << "    \"message\": ";
    if (message.empty())
        std::cout << "null";
    else
        std::cout << "\"" << message << "\"";
    std::cout << "\n  }";
}

template <class Traits, class Interpolator>
void emitCurve(const std::string& key, const Inputs& base, const std::vector<Real>& quotes) {
    Settings::instance().evaluationDate() = base.eval;
    Settings::instance().includeTodaysCashFlows() = ext::nullopt;
    const Handle<YieldTermStructure> discount(
        ext::make_shared<FlatForward>(base.eval, 0.03, Actual365Fixed()));
    const std::vector<Period> tenors = {6 * Months, 1 * Years, 3 * Years, 5 * Years, 10 * Years};
    std::vector<ext::shared_ptr<DefaultProbabilityHelper>> helpers;
    for (Size i = 0; i < tenors.size(); ++i) {
        Inputs in = base;
        in.tenor = tenors[i];
        helpers.push_back(makeHelper(in, quotes[i], discount));
    }
    const PiecewiseDefaultCurve<Traits, Interpolator> curve(base.eval, helpers, Actual365Fixed());
    const auto nodes = curve.nodes();
    std::cout << (firstEmitted ? "" : ",\n");
    firstEmitted = false;
    std::cout << "  \"" << key << "\": {\n"
              << "    \"kind\": \"" << base.kind << "\", \"model\": " << base.model
              << ", \"rule\": " << base.rule << ", \"settlement_days\": " << base.settlementDays
              << ", \"eval_date\": " << serial(base.eval) << ",\n"
              << "    \"quotes\": [";
    for (Size i = 0; i < quotes.size(); ++i)
        std::cout << (i == 0 ? "" : ", ") << quotes[i];
    std::cout << "],\n    \"nodes\": [";
    for (Size i = 0; i < nodes.size(); ++i)
        std::cout << (i == 0 ? "" : ", ") << "[" << serial(nodes[i].first) << ", "
                  << nodes[i].second << "]";
    std::cout << "],\n    \"survival\": [";
    for (int i = 0; i <= 20; ++i)
        std::cout << (i == 0 ? "" : ", ") << curve.survivalProbability(0.5 * i);
    std::cout << "]\n  }";
}

} // namespace

int main() {
    std::cout << std::setprecision(17) << "{\n";

    const std::string kinds[] = {"spread", "upfront"};
    const int models[] = {CreditDefaultSwap::Midpoint, CreditDefaultSwap::ISDA};
    for (const auto& kind : kinds) {
        for (const int model : models) {
            const std::string prefix =
                kind + (model == CreditDefaultSwap::ISDA ? "_isda_" : "_midpoint_");
            for (int rule = DateGeneration::Backward; rule <= DateGeneration::CDS2015; ++rule) {
                for (const Integer days : {0, 3}) {
                    for (const Date& start : {Date(), Date(23, March, 2025)}) {
                        Inputs in;
                        in.kind = kind;
                        in.model = model;
                        in.rule = rule;
                        in.settlementDays = days;
                        in.start = start;
                        emit("grid_" + prefix + std::to_string(rule) + "_" + std::to_string(days) +
                                 (start == Date() ? "" : "_start"),
                             in);
                    }
                }
            }

            Inputs in;
            in.kind = kind;
            in.model = model;
            for (const Date& eval :
                 {Date(19, June, 2026), Date(20, June, 2026), Date(21, June, 2026),
                  Date(22, June, 2026), Date(20, September, 2027), Date(20, March, 2026)}) {
                in.eval = eval;
                for (const int rule : {int(DateGeneration::OldCDS), int(DateGeneration::CDS),
                                       int(DateGeneration::CDS2015)}) {
                    in.rule = rule;
                    in.settlementDays = rule == DateGeneration::OldCDS ? 1 : 0;
                    emit("special_" + prefix + "eval_" + std::to_string(serial(eval)) + "_" +
                             std::to_string(rule),
                         in);
                }
            }
            in = Inputs();
            in.kind = kind;
            in.model = model;
            in.start = Date(1, August, 2026);
            emit("special_" + prefix + "starts_later", in);
            in.rule = DateGeneration::Forward;
            emit("special_" + prefix + "starts_later_forward", in);
            in = Inputs();
            in.kind = kind;
            in.model = model;
            in.tenor = 0 * Months;
            emit("special_" + prefix + "zero_tenor", in);
            in.tenor = 5 * Years;
            in.settlesAccrual = false;
            emit("special_" + prefix + "no_accrual", in);
            in.settlesAccrual = true;
            in.paysAtDefaultTime = false;
            emit("special_" + prefix + "pays_at_end", in);
            in.paysAtDefaultTime = true;
            in.rebatesAccrual = false;
            emit("special_" + prefix + "no_rebate", in);
            in.rebatesAccrual = true;
            in.lastPeriodDayCounter = true;
            emit("special_" + prefix + "last_period_day_counter", in);
            in.lastPeriodDayCounter = false;
            for (const int include : {-1, 0, 1}) {
                in.includeTodaysCashFlows = include;
                in.upfrontSettlementDays = 3;
                in.eval = Date(22, June, 2026); // the first coupon is paid today
                in.start = Date(20, March, 2026);
                emit("special_" + prefix + "coupon_today_" + std::to_string(include), in);
                in.eval = Date(17, June, 2026);
                in.start = Date();
                in.upfrontSettlementDays = 0;
                emit("special_" + prefix + "upfront_today_" + std::to_string(include), in);
            }

            for (const int rule : {int(DateGeneration::Backward), int(DateGeneration::TwentiethIMM),
                                   int(DateGeneration::OldCDS), int(DateGeneration::CDS),
                                   int(DateGeneration::CDS2015)}) {
                in = Inputs();
                in.kind = kind;
                in.model = model;
                in.rule = rule;
                in.settlementDays = 1;
                in.movedTo = Date(24, September, 2026);
                emit("moved_" + prefix + std::to_string(rule), in);
                in.start = Date(20, March, 2025);
                emit("moved_" + prefix + std::to_string(rule) + "_start", in);
            }
        }
        Inputs in;
        in.kind = kind;
        in.model = 2;
        emit("special_" + kind + "_unknown_model", in);
    }

    const std::vector<Real> spreads = {0.005, 0.007, 0.011, 0.014, 0.017};
    const std::vector<Real> upfronts = {-0.002, -0.001, 0.01, 0.03, 0.06};
    for (const auto& kind : kinds) {
        for (const int model : models) {
            for (const int rule : {int(DateGeneration::TwentiethIMM), int(DateGeneration::CDS),
                                   int(DateGeneration::CDS2015)}) {
                Inputs in;
                in.kind = kind;
                in.model = model;
                in.rule = rule;
                const std::string suffix =
                    kind + (model == CreditDefaultSwap::ISDA ? "_isda_" : "_midpoint_") +
                    std::to_string(rule);
                const auto& quotes = kind == "spread" ? spreads : upfronts;
                emitCurve<HazardRate, BackwardFlat>("curve_hazard_" + suffix, in, quotes);
                emitCurve<SurvivalProbability, LogLinear>("curve_survival_" + suffix, in, quotes);
            }
        }
    }

    std::cout << "\n}\n";
    return 0;
}
