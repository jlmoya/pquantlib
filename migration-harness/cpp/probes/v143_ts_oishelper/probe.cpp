// migration-harness/cpp/probes/v143_ts_oishelper/probe.cpp
//
// OISRateHelper (oisratehelper.cpp), with both constructors.
//
//   "helpers"    one helper per case, each with one argument off its default:
//                its dates, the payment dates of the swap it builds, and the
//                quote implied by a forward curve and a different discount curve
//   "pillars"    pillar choices, and the messages for a custom date out of range
//   "quotes"     the implied quote before and after the spread quote changes
//   "moved"      dates after the evaluation date moves: a helper given a tenor
//                follows it, a helper given its dates does not
//   "bootstrap"  curve nodes for several sets of helpers
//
// Fixings are stored for the swaps that started before the evaluation date.
//
// Emits JSON on stdout; stored as references/v143/ts/oishelper.json.

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/overnightindexedcouponpricer.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/sonia.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/oisratehelper.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/thirty360.hpp>

using namespace QuantLib;

namespace {

    const Date kToday(23, November, 2021);

    std::string str(Real x) {
        std::ostringstream out;
        out << std::setprecision(17) << x;
        return out.str();
    }
    std::string str(bool x) { return x ? "true" : "false"; }
    std::string natural(Natural n) { return n == Null<Natural>() ? "null" : std::to_string(n); }
    std::string str(const Date& d) {
        return d == Date() ? "null" : std::to_string(d.serialNumber());
    }
    std::string str(const Period& p) {
        return "[" + std::to_string(p.length()) + ", " + std::to_string(int(p.units())) + "]";
    }
    std::string str(const Calendar& c) { return c.empty() ? "null" : "\"" + c.name() + "\""; }

    Handle<YieldTermStructure> flat(Rate r) {
        return Handle<YieldTermStructure>(
            ext::make_shared<FlatForward>(kToday, r, Actual360(), Continuous, Annual));
    }

    struct Case {
        std::string key;
        std::string index = "Sofr";
        Natural settlementDays = 2;
        Period tenor = 2 * Years;
        Date start, end; // the second constructor, if given
        Rate rate = 0.0200;
        bool discount = false; // exogenous discount curve
        bool telescopic = false;
        Integer lag = 0;
        BusinessDayConvention paymentConvention = Following;
        Frequency frequency = Annual;
        Calendar paymentCalendar;
        Period forwardStart = 0 * Days;
        Spread spread = 0.0;
        Pillar::Choice pillar = Pillar::LastRelevantDate;
        Date customPillar;
        bool simple = false;
        ext::optional<bool> endOfMonth;
        ext::optional<Frequency> fixedFrequency;
        Calendar fixedCalendar;
        Natural lookback = Null<Natural>();
        Natural lockout = 0;
        bool shift = false;
        std::string pricer; // empty: none
        DateGeneration::Rule rule = DateGeneration::Backward;
        Calendar overnightCalendar;
        BusinessDayConvention convention = ModifiedFollowing;
        DayCounter fixedDayCount;
    };

    ext::shared_ptr<FloatingRateCouponPricer> makePricer(const std::string& name) {
        if (name == "takada")
            return ext::make_shared<ArithmeticAveragedOvernightIndexedCouponPricer>(0.02, 0.15, true);
        if (name == "convexity")
            return ext::make_shared<ArithmeticAveragedOvernightIndexedCouponPricer>(0.02, 0.15, false);
        if (name == "compounding")
            return ext::make_shared<CompoundingOvernightIndexedCouponPricer>();
        if (name == "ibor")
            return ext::make_shared<BlackIborCouponPricer>();
        return {};
    }

    ext::shared_ptr<OISRateHelper> build(const Case& c) {
        ext::shared_ptr<OvernightIndex> index;
        if (c.index == "Sonia")
            index = ext::make_shared<Sonia>();
        else
            index = ext::make_shared<Sofr>();
        const auto discount = c.discount ? flat(0.0350) : Handle<YieldTermStructure>();
        const auto averaging = c.simple ? RateAveraging::Simple : RateAveraging::Compound;
        if (c.start != Date())
            return ext::make_shared<OISRateHelper>(
                c.start, c.end, c.rate, index, discount, c.telescopic, c.lag, c.paymentConvention,
                c.frequency, c.paymentCalendar, c.spread, c.pillar, c.customPillar, averaging,
                c.endOfMonth, c.fixedFrequency, c.fixedCalendar, c.lookback, c.lockout, c.shift,
                makePricer(c.pricer), c.rule, c.overnightCalendar, c.convention, c.fixedDayCount);
        return ext::make_shared<OISRateHelper>(
            c.settlementDays, c.tenor, c.rate, index, discount, c.telescopic, c.lag,
            c.paymentConvention, c.frequency, c.paymentCalendar, c.forwardStart, c.spread, c.pillar,
            c.customPillar, averaging, c.endOfMonth, c.fixedFrequency, c.fixedCalendar, c.lookback,
            c.lockout, c.shift, makePricer(c.pricer), c.rule, c.overnightCalendar, c.convention,
            c.fixedDayCount);
    }

    void printInputs(const Case& c) {
        std::cout << "\"inputs\": {\"index\": \"" << c.index
                  << "\", \"settlement_days\": " << natural(c.settlementDays)
                  << ", \"tenor\": " << str(c.tenor) << ", \"start\": " << str(c.start)
                  << ", \"end\": " << str(c.end) << ", \"rate\": " << str(c.rate)
                  << ", \"discount\": " << str(c.discount)
                  << ", \"telescopic\": " << str(c.telescopic) << ", \"lag\": " << c.lag
                  << ", \"payment_convention\": " << int(c.paymentConvention)
                  << ", \"frequency\": " << int(c.frequency)
                  << ", \"payment_calendar\": " << str(c.paymentCalendar)
                  << ", \"forward_start\": " << str(c.forwardStart)
                  << ", \"spread\": " << str(c.spread) << ", \"pillar\": " << int(c.pillar)
                  << ", \"custom_pillar\": " << str(c.customPillar)
                  << ", \"simple\": " << str(c.simple)
                  << ", \"end_of_month\": " << (c.endOfMonth ? str(*c.endOfMonth) : "null")
                  << ", \"fixed_frequency\": "
                  << (c.fixedFrequency ? std::to_string(int(*c.fixedFrequency)) : "null")
                  << ", \"fixed_calendar\": " << str(c.fixedCalendar)
                  << ", \"lookback\": " << natural(c.lookback) << ", \"lockout\": " << c.lockout
                  << ", \"shift\": " << str(c.shift) << ", \"pricer\": "
                  << (c.pricer.empty() ? "null" : "\"" + c.pricer + "\"")
                  << ", \"rule\": " << int(c.rule)
                  << ", \"overnight_calendar\": " << str(c.overnightCalendar)
                  << ", \"convention\": " << int(c.convention) << ", \"fixed_day_count\": "
                  << (c.fixedDayCount.empty() ? "null" : "\"" + c.fixedDayCount.name() + "\"") << "}";
    }

    void printDates(const OISRateHelper& helper) {
        std::cout << "\"dates\": [" << str(helper.earliestDate()) << ", " << str(helper.maturityDate())
                  << ", " << str(helper.latestRelevantDate()) << ", " << str(helper.latestDate()) << ", "
                  << str(helper.pillarDate()) << "]";
    }

    void printPayments(const std::string& key, const Leg& leg) {
        std::cout << "\"" << key << "\": [";
        for (Size i = 0; i < leg.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << str(leg[i]->date());
        std::cout << "]";
    }

    bool firstInBlock = true;

    void open(const Case& c) {
        std::cout << (firstInBlock ? "\n    \"" : ",\n    \"") << c.key << "\": {";
        firstInBlock = false;
        printInputs(c);
        std::cout << ",\n      ";
    }

    void emit(const Case& c) {
        auto helper = build(c);
        const auto forward = flat(0.0200);
        helper->setTermStructure(forward.currentLink().get());
        open(c);
        printDates(*helper);
        std::cout << ", ";
        printPayments("fixed_payments", helper->swap()->fixedLeg());
        std::cout << ", ";
        printPayments("overnight_payments", helper->swap()->overnightLeg());
        std::cout << ", \"implied\": " << str(helper->impliedQuote()) << "}";
    }

    void emitError(const Case& c) {
        std::string message;
        try {
            build(c)->impliedQuote();
        } catch (std::exception& e) {
            message = e.what();
        }
        QL_REQUIRE(!message.empty(), "probe: " << c.key << " was expected to fail");
        open(c);
        std::cout << "\"error\": \"" << message << "\"}";
    }

    void emitConventions(const Case& base) {
        auto with = [&base](const std::string& key) {
            Case c = base;
            c.key = base.key + key;
            return c;
        };
        Case c = with("default");
        emit(c);
        c = with("exogenous_discount"), c.discount = true;
        emit(c);
        c = with("telescopic"), c.telescopic = true;
        emit(c);
        c = with("payment_lag"), c.lag = 2;
        emit(c);
        c = with("payment_calendar"), c.lag = 2, c.paymentCalendar = UnitedKingdom();
        emit(c);
        // The last accrual ends on a weekend.
        c = with("convention"), c.convention = Unadjusted;
        emit(c);
        c = with("payment_convention"), c.convention = Unadjusted, c.paymentConvention = Unadjusted;
        emit(c);
        c = with("payment_frequency"), c.frequency = Semiannual;
        emit(c);
        c = with("paid_once"), c.frequency = Once;
        emit(c);
        c = with("fixed_payment_frequency"), c.fixedFrequency = Quarterly;
        emit(c);
        c = with("spread"), c.spread = 0.0025;
        emit(c);
        c = with("averaged"), c.simple = true;
        emit(c);
        c = with("averaged_telescopic"), c.simple = true, c.telescopic = true;
        emit(c);
        c = with("averaged_takada"), c.simple = true, c.pricer = "takada";
        emit(c);
        c = with("averaged_convexity"), c.simple = true, c.pricer = "convexity";
        emit(c);
        c = with("compounding_pricer"), c.pricer = "compounding";
        emit(c);
        c = with("lookback"), c.lookback = 5;
        emit(c);
        c = with("lookback_shift"), c.lookback = 5, c.shift = true;
        emit(c);
        c = with("lockout"), c.lockout = 3;
        emit(c);
        c = with("fixed_day_count"), c.fixedDayCount = Thirty360(Thirty360::BondBasis);
        emit(c);
        c = with("everything");
        c.discount = true;
        c.telescopic = true;
        c.lag = 2;
        c.paymentConvention = ModifiedFollowing;
        c.frequency = Semiannual;
        c.paymentCalendar = TARGET();
        c.spread = 0.0010;
        c.fixedFrequency = Quarterly;
        c.fixedCalendar = TARGET();
        c.lookback = 5;
        c.lockout = 2;
        c.shift = true;
        c.rule = DateGeneration::Forward;
        c.overnightCalendar = UnitedKingdom();
        c.convention = Following;
        emit(c);
    }

    void emitHelpers() {
        std::cout << ",\n  \"helpers\": {";
        firstInBlock = true;
        emitConventions(Case());

        Case c;
        c.key = "settlement_today", c.settlementDays = 0;
        emit(c);
        c = Case(), c.key = "settlement_days", c.settlementDays = 5;
        emit(c);
        c = Case(), c.key = "settlement_from_index", c.settlementDays = Null<Natural>();
        emit(c);
        // The helper clones the index, and a clone is no longer a Sonia.
        c.key = "settlement_from_sonia", c.index = "Sonia";
        emit(c);
        c = Case(), c.key = "forward_start", c.forwardStart = 3 * Months;
        emit(c);
        c.key = "forward_start_back", c.forwardStart = -1 * Weeks;
        emit(c);
        c = Case(), c.key = "short", c.tenor = 1 * Weeks;
        emit(c);
        c = Case(), c.key = "stub_at_start", c.tenor = 18 * Months;
        emit(c);
        c.key = "stub_at_end", c.rule = DateGeneration::Forward;
        emit(c);
        // Starts on the last day of November and ends in a shorter month.
        c = Case(), c.key = "end_of_month_default", c.settlementDays = 4, c.tenor = 27 * Months;
        c.frequency = Quarterly;
        emit(c);
        c.key = "end_of_month", c.endOfMonth = true;
        emit(c);
        c.key = "no_end_of_month", c.endOfMonth = false;
        emit(c);
        // The two legs, and the payments, roll on calendars of their own:
        // 14 April 2028 is Good Friday, 17 April Easter Monday.
        c = Case(), c.key = "fixed_calendar", c.start = Date(14, April, 2022);
        c.end = Date(14, April, 2028), c.fixedCalendar = TARGET();
        emit(c);
        c = Case(), c.key = "overnight_calendar", c.start = Date(14, April, 2022);
        c.end = Date(14, April, 2028), c.overnightCalendar = TARGET();
        emit(c);
        c.key = "following", c.convention = Following;
        emit(c);
        // Thanksgiving falls between the last accrual and its payment.
        c = Case(), c.key = "holiday_before_payment", c.start = Date(22, November, 2021);
        c.end = Date(22, November, 2023), c.lag = 2;
        emit(c);
        c.key = "holiday_elsewhere", c.paymentCalendar = UnitedKingdom();
        emit(c);

        c = Case();
        c.key = "dated_";
        c.start = Date(4, November, 2021);
        c.end = Date(4, November, 2023);
        emitConventions(c);
        std::cout << "\n  }";
    }

    void emitPillars() {
        std::cout << ",\n  \"pillars\": {";
        firstInBlock = true;
        Case c;
        c.lag = 2; // so that the maturity is not the latest relevant date
        c.key = "maturity", c.pillar = Pillar::MaturityDate;
        emit(c);
        c.key = "last_relevant", c.pillar = Pillar::LastRelevantDate;
        emit(c);
        c.pillar = Pillar::CustomDate;
        c.key = "custom", c.customPillar = Date(1, September, 2023);
        emit(c);
        c.key = "custom_first", c.customPillar = Date(26, November, 2021);
        emit(c);
        c.key = "custom_last", c.customPillar = Date(29, November, 2023);
        emit(c);
        c.key = "custom_too_early", c.customPillar = Date(25, November, 2021);
        emitError(c);
        c.key = "custom_too_late", c.customPillar = Date(30, November, 2023);
        emitError(c);
        c = Case(), c.key = "no_term_structure";
        emitError(c);
        c.key = "ibor_pricer", c.pricer = "ibor";
        emitError(c);
        c.key = "compounding_pricer_for_average", c.pricer = "compounding", c.simple = true;
        emitError(c);
        c = Case(), c.key = "averaged_lookback", c.simple = true, c.lookback = 2;
        emitError(c);
        c = Case(), c.key = "telescopic_lookback", c.telescopic = true, c.lookback = 2;
        emitError(c);
        std::cout << "\n  }";
    }

    void emitQuotes() {
        auto spread = ext::make_shared<SimpleQuote>(0.0);
        OISRateHelper helper(2, 2 * Years, 0.0200, ext::make_shared<Sofr>(), {}, false, 0, Following,
                             Annual, Calendar(), 0 * Days, Handle<Quote>(spread));
        const auto forward = flat(0.0200);
        helper.setTermStructure(forward.currentLink().get());
        std::cout << ",\n  \"quotes\": [" << str(helper.impliedQuote());
        spread->setValue(0.0025);
        std::cout << ", " << str(helper.impliedQuote()) << "]";
    }

    void emitMoved() {
        Case c;
        auto relative = build(c);
        c.start = Date(26, November, 2021);
        c.end = Date(26, November, 2023);
        auto dated = build(c);
        const Date later(14, December, 2021);
        Settings::instance().evaluationDate() = later;
        std::cout << ",\n  \"moved\": {\"today\": " << str(later) << ",\n    \"relative\": {";
        printDates(*relative);
        std::cout << "},\n    \"dated\": {";
        printDates(*dated);
        std::cout << "}}";
        Settings::instance().evaluationDate() = kToday;
    }

    void emitBootstrap() {
        const std::vector<std::pair<Period, Rate>> quotes = {
            {1 * Weeks, 0.0110}, {1 * Months, 0.0115}, {3 * Months, 0.0123}, {6 * Months, 0.0140},
            {1 * Years, 0.0171}, {2 * Years, 0.0212},  {5 * Years, 0.0243}};
        std::vector<Case> cases;
        Case c;
        c.lag = 2;
        c.key = "compounded";
        cases.push_back(c);
        c.key = "compounded_telescopic", c.telescopic = true;
        cases.push_back(c);
        c.key = "averaged_telescopic", c.simple = true;
        cases.push_back(c);
        c.key = "averaged", c.telescopic = false;
        cases.push_back(c);
        c.key = "averaged_takada", c.pricer = "takada";
        cases.push_back(c);
        c = Case(), c.key = "lookback_shift_lockout", c.lag = 2, c.lookback = 2, c.shift = true;
        c.lockout = 2;
        cases.push_back(c);
        c = Case(), c.key = "exogenous", c.lag = 2, c.discount = true, c.spread = 0.0010;
        c.frequency = Semiannual;
        cases.push_back(c);
        c = Case(), c.key = "dated", c.lag = 2, c.start = Date(4, November, 2021);
        cases.push_back(c);

        std::cout << ",\n  \"bootstrap\": {";
        firstInBlock = true;
        for (auto& config : cases) {
            std::vector<ext::shared_ptr<RateHelper>> helpers;
            const bool dated = config.start != Date();
            open(config);
            std::cout << "\"quotes\": [";
            for (Size i = 0; i < quotes.size(); ++i) {
                config.tenor = quotes[i].first;
                config.rate = quotes[i].second;
                if (dated) // the first swap has to end after the evaluation date
                    config.end = config.start + quotes[i].first + 1 * Months;
                helpers.push_back(build(config));
                std::cout << (i == 0 ? "" : ", ") << "[" << str(config.tenor) << ", " << str(config.end)
                          << ", " << str(config.rate) << "]";
            }
            PiecewiseYieldCurve<Discount, LogLinear> curve(kToday, helpers, Actual360());
            std::cout << "],\n      \"nodes\": [";
            const auto nodes = curve.nodes();
            for (Size i = 0; i < nodes.size(); ++i)
                std::cout << (i == 0 ? "" : ", ") << "[" << str(nodes[i].first) << ", "
                          << str(nodes[i].second) << "]";
            std::cout << "]}";
        }
        std::cout << "\n  }";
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
                std::cout << (i++ == 0 ? "" : ", ") << "[" << str(d) << ", " << str(r) << "]";
            }
    }
    std::cout << "]";

    emitHelpers();
    emitPillars();
    emitQuotes();
    emitMoved();
    emitBootstrap();

    std::cout << "\n}\n";
    return 0;
}
