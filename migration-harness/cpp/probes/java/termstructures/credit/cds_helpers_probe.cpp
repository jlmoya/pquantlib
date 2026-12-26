// migration-harness/cpp/probes/termstructures/credit/cds_helpers_probe.cpp
// Reference values for SpreadCdsHelper and UpfrontCdsHelper: schedules and pillars by date-generation rule, implied
// quotes with both pricing models before and after the evaluation date moves, and the curves bootstrapped on them. Also
// whether the swap of a helper hears of its two curves.

#include <ql/version.hpp>
#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/defaultprobabilityhelpers.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/credit/piecewisedefaultcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <optional>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct Terms {
        bool upfront = false;
        DateGeneration::Rule rule = DateGeneration::CDS2015;
        Period tenor = 5 * Years;
        Integer settlementDays = 0;
        bool target = false;
        Frequency frequency = Quarterly;
        BusinessDayConvention convention = Following;
        Date start = Date();
        bool settlesAccrual = true;
        bool paysAtDefaultTime = true;
        bool rebatesAccrual = true;
        bool lastDayIncluded = false;
        bool isda = false;
        Natural upfrontSettlementDays = 3;
        Date trade = Date();
    };

    std::string ruleName(DateGeneration::Rule rule) {
        switch (rule) {
          case DateGeneration::Backward:
            return "Backward";
          case DateGeneration::Forward:
            return "Forward";
          case DateGeneration::Zero:
            return "Zero";
          case DateGeneration::Twentieth:
            return "Twentieth";
          case DateGeneration::TwentiethIMM:
            return "TwentiethIMM";
          case DateGeneration::OldCDS:
            return "OldCDS";
          case DateGeneration::CDS:
            return "CDS";
          case DateGeneration::CDS2015:
            return "CDS2015";
          default:
            QL_FAIL("rule not used here");
        }
    }

    std::string conventionName(BusinessDayConvention convention) {
        switch (convention) {
          case Following:
            return "Following";
          case ModifiedFollowing:
            return "ModifiedFollowing";
          case Unadjusted:
            return "Unadjusted";
          default:
            QL_FAIL("convention not used here");
        }
    }

    json describe(const Terms& t) {
        return json{{"upfront", t.upfront},
                    {"rule", ruleName(t.rule)},
                    {"tenor_length", t.tenor.length()},
                    {"tenor_in_months", t.tenor.units() == Months},
                    {"settlement_days", t.settlementDays},
                    {"target", t.target},
                    {"coupons_per_year", Integer(t.frequency)},
                    {"convention", conventionName(t.convention)},
                    {"start", t.start == Date() ? json(nullptr) : json(t.start.serialNumber())},
                    {"settles_accrual", t.settlesAccrual},
                    {"pays_at_default_time", t.paysAtDefaultTime},
                    {"rebates_accrual", t.rebatesAccrual},
                    {"last_day_included", t.lastDayIncluded},
                    {"isda", t.isda},
                    {"upfront_settlement_days", t.upfrontSettlementDays},
                    {"trade", t.trade == Date() ? json(nullptr) : json(t.trade.serialNumber())}};
    }

    ext::shared_ptr<CdsHelper>
    makeHelper(const Terms& t, Real quote, Rate running, const Handle<YieldTermStructure>& discount) {
        const Calendar calendar = t.target ? Calendar(TARGET()) : Calendar(WeekendsOnly());
        const DayCounter dayCounter = Actual360();
        const DayCounter lastPeriod = t.lastDayIncluded ? DayCounter(Actual360(true)) : DayCounter();
        const auto model = t.isda ? CreditDefaultSwap::ISDA : CreditDefaultSwap::Midpoint;
        if (t.upfront)
            return ext::make_shared<UpfrontCdsHelper>(quote, running, t.tenor, t.settlementDays, calendar, t.frequency,
                                                      t.convention, t.rule, dayCounter, 0.4, discount,
                                                      t.upfrontSettlementDays, t.settlesAccrual, t.paysAtDefaultTime,
                                                      t.start, lastPeriod, t.rebatesAccrual, model, t.trade);
        return ext::make_shared<SpreadCdsHelper>(quote, t.tenor, t.settlementDays, calendar, t.frequency, t.convention,
                                                 t.rule, dayCounter, 0.4, discount, t.settlesAccrual,
                                                 t.paysAtDefaultTime, t.start, lastPeriod, t.rebatesAccrual, model, t.trade);
    }

    json serials(const std::vector<Date>& dates) {
        json a = json::array();
        for (const Date& d : dates)
            a.push_back(d.serialNumber());
        return a;
    }

    json pillars(const CdsHelper& helper) {
        return json{{"earliest", helper.earliestDate().serialNumber()},
                    {"maturity", helper.maturityDate().serialNumber()},
                    {"latest_relevant", helper.latestRelevantDate().serialNumber()},
                    {"pillar", helper.pillarDate().serialNumber()},
                    {"latest", helper.latestDate().serialNumber()}};
    }

    // earliest and latest date of the helper on many evaluation dates; null where C++ fails
    void addDates(ReferenceWriter& out, const std::string& name, const std::vector<Terms>& terms) {
        const std::vector<Date> days = {
            {18, March, 2009},     {19, March, 2009},    {20, March, 2009},    {21, March, 2009},
            {20, September, 2009}, {21, September, 2009}, {31, December, 2010}, {19, June, 2015},
            {20, June, 2015},      {22, June, 2015},     {18, December, 2015}, {20, December, 2015},
            {21, December, 2015},  {29, February, 2024}, {19, March, 2024},    {20, March, 2024},
            {20, June, 2024},      {21, June, 2024},     {31, August, 2024},   {19, September, 2024},
            {20, December, 2024},  {21, December, 2024}, {28, February, 2026}};
        const Handle<YieldTermStructure> discount;
        for (const Terms& t : terms) {
            json rows = json::array();
            for (const Date& today : days) {
                Settings::instance().evaluationDate() = today;
                try {
                    const auto helper = makeHelper(t, 0.01, 0.01, discount);
                    rows.push_back({helper->earliestDate().serialNumber(), helper->latestDate().serialNumber()});
                } catch (Error&) {
                    rows.push_back(nullptr);
                }
            }
            std::string id = "dates/" + name + "/" + std::to_string(t.tenor.length()) +
                             (t.tenor.units() == Months ? "M" : "Y") + "/" + std::to_string(t.settlementDays) + "d" +
                             (t.isda ? "/isda" : "/midpoint") + (t.start == Date() ? "" : "/start");
            out.addCase(id, json{{"terms", describe(t)}, {"days", serials(days)}}, rows);
        }
    }

    struct Flag : public Observer {
        bool up = false;
        void update() override { up = true; }
    };

    // the swap of the helper when the curve under construction moves, and then the discount curve
    void addNotifications(ReferenceWriter& out, const std::string& name, const Terms& t) {
        Settings::instance().evaluationDate() = Date(12, February, 2026);
        Settings::instance().includeTodaysCashFlows() = ext::nullopt;
        const auto hazardRate = ext::make_shared<SimpleQuote>(0.025), yield = ext::make_shared<SimpleQuote>(0.03);
        FlatHazardRate hazard(0, NullCalendar(), Handle<Quote>(hazardRate), Actual365Fixed());
        const auto helper = makeHelper(t, 0.01, 0.01,
                                       Handle<YieldTermStructure>(ext::make_shared<FlatForward>(
                                           0, NullCalendar(), Handle<Quote>(yield), Actual365Fixed())));
        helper->setTermStructure(&hazard);
        const auto swap = helper->swap();
        Flag flag;
        flag.registerWith(swap);
        json result;
        helper->impliedQuote();
        result["npv"] = swap->NPV();
        flag.up = false;
        hazardRate->setValue(0.026);
        result["curve_moves"] = flag.up;
        result["npv_when_the_curve_has_moved"] = swap->NPV();
        helper->impliedQuote();
        result["npv_after_implied_quote"] = swap->NPV();
        flag.up = false;
        yield->setValue(0.031);
        result["discount_moves"] = flag.up;
        result["npv_when_the_discount_curve_has_moved"] = swap->NPV();
        out.addCase("swap/" + name, json{{"terms", describe(t)}}, result);
    }

    struct Market {
        Date today = Date(12, February, 2026);
        Date next = Date(23, March, 2026);
        Real quote = 0.01;
        Rate running = 0.01;
        std::optional<bool> includeTodaysCashFlows = std::nullopt;
        // first date of the discount curve; the evaluation date if missing
        Date discountStart = Date();
    };

    // implied quote and swap for flat curves that move with the evaluation date
    void addQuotes(ReferenceWriter& out, const std::string& name, const Terms& t, const Market& m = Market()) {
        Settings::instance().evaluationDate() = m.today;
        if (m.includeTodaysCashFlows)
            Settings::instance().includeTodaysCashFlows() = *m.includeTodaysCashFlows;
        else
            Settings::instance().includeTodaysCashFlows() = ext::nullopt;

        const auto yields = m.discountStart == Date() ?
                                ext::make_shared<FlatForward>(0, NullCalendar(), 0.03, Actual365Fixed()) :
                                ext::make_shared<FlatForward>(m.discountStart, 0.03, Actual365Fixed());
        FlatHazardRate hazard(0, NullCalendar(), 0.025, Actual365Fixed());

        json steps = json::array();
        const auto helper = makeHelper(t, m.quote, m.running, Handle<YieldTermStructure>(yields));
        helper->setTermStructure(&hazard);
        for (const Date& today : {m.today, m.next}) {
            Settings::instance().evaluationDate() = today;
            json step = pillars(*helper);
            try {
                step["implied"] = helper->impliedQuote();
                step["quote_error"] = helper->quoteError();
            } catch (Error& e) {
                step["error"] = e.what();
            }
            const auto flag = Settings::instance().includeTodaysCashFlows();
            step["include_todays_cash_flows"] = flag ? json(bool(*flag)) : json(nullptr);
            const auto swap = helper->swap();
            step["protection_start"] = swap->protectionStartDate().serialNumber();
            step["protection_end"] = swap->protectionEndDate().serialNumber();
            step["trade_date"] = swap->tradeDate().serialNumber();
            step["upfront_date"] = swap->upfrontPayment()->date().serialNumber();
            const Leg& coupons = swap->coupons();
            step["coupons"] = coupons.size();
            step["first_payment"] = coupons.front()->date().serialNumber();
            step["last_payment"] = coupons.back()->date().serialNumber();
            Real total = 0.0;
            for (const auto& c : coupons)
                total += c->amount();
            step["total_coupons"] = total;
            steps.push_back(step);
        }
        out.addCase("quotes/" + name,
                    json{{"terms", describe(t)},
                         {"today", m.today.serialNumber()},
                         {"next", m.next.serialNumber()},
                         {"quote", m.quote},
                         {"running", m.running},
                         {"include_todays_cash_flows",
                          m.includeTodaysCashFlows ? json(*m.includeTodaysCashFlows) : json(nullptr)},
                         {"discount_start",
                          m.discountStart == Date() ? json(nullptr) : json(m.discountStart.serialNumber())}},
                    steps);
        Settings::instance().includeTodaysCashFlows() = ext::nullopt;
    }

    // a curve bootstrapped on five helpers, then another one on the same helpers after the evaluation date moved
    template <class Traits, class Interpolator>
    void addCurve(ReferenceWriter& out, const std::string& name, const Terms& t, const std::vector<Real>& quotes,
                  const Date& next = Date(23, March, 2026)) {
        const Date today(12, February, 2026);
        const std::vector<Integer> years = {1, 3, 5, 7, 10};
        Settings::instance().evaluationDate() = today;
        const Handle<YieldTermStructure> discount(
            ext::make_shared<FlatForward>(0, NullCalendar(), 0.03, Actual365Fixed()));
        std::vector<ext::shared_ptr<DefaultProbabilityHelper>> helpers;
        for (Size i = 0; i < years.size(); ++i) {
            Terms terms = t;
            terms.tenor = years[i] * Years;
            helpers.push_back(makeHelper(terms, quotes[i], 0.01, discount));
        }
        json steps = json::array();
        for (const Date& d : {today, next}) {
            Settings::instance().evaluationDate() = d;
            const PiecewiseDefaultCurve<Traits, Interpolator> curve(d, helpers, Actual365Fixed());
            json survival = json::array();
            for (const Date& date : curve.dates())
                survival.push_back(curve.survivalProbability(date));
            steps.push_back(json{{"dates", serials(curve.dates())}, {"data", curve.data()}, {"survival", survival}});
        }
        out.addCase("curves/" + name,
                    json{{"terms", describe(t)},
                         {"today", today.serialNumber()},
                         {"next", next.serialNumber()},
                         {"years", years},
                         {"quotes", quotes},
                         {"running", 0.01}},
                    steps);
    }
}

int main() {
    ReferenceWriter out("termstructures/credit/cds_helpers", QL_VERSION, "cds_helpers_probe");

    const auto terms = [](DateGeneration::Rule rule, const Period& tenor, Integer settlementDays, bool isda) {
        Terms t;
        t.rule = rule;
        t.tenor = tenor;
        t.settlementDays = settlementDays;
        t.isda = isda;
        return t;
    };

    for (const auto rule : {DateGeneration::CDS2015, DateGeneration::CDS, DateGeneration::OldCDS,
                            DateGeneration::TwentiethIMM, DateGeneration::Twentieth, DateGeneration::Forward,
                            DateGeneration::Backward, DateGeneration::Zero}) {
        std::vector<Terms> all;
        for (const Period& tenor : {0 * Months, 3 * Months, 6 * Months, 7 * Months, 5 * Years})
            all.push_back(terms(rule, tenor, 0, false));
        all.push_back(terms(rule, 1 * Years, 1, false));
        all.push_back(terms(rule, 5 * Years, 1, true));
        all.push_back(terms(rule, 6 * Months, 0, true));
        Terms t = terms(rule, 3 * Years, 1, false);
        // a Saturday
        t.start = Date(20, September, 2008);
        all.push_back(t);
        t.isda = true;
        t.start = Date(18, March, 2026);
        all.push_back(t);
        addDates(out, ruleName(rule), all);

        t = terms(rule, 5 * Years, 1, true);
        t.target = true;
        t.convention = ModifiedFollowing;
        addDates(out, ruleName(rule) + "/target_modified", {t});
    }

    for (const bool upfront : {false, true}) {
        const std::string kind = upfront ? "upfront/" : "spread/";
        for (const bool isda : {false, true}) {
            const std::string model = kind + (isda ? "isda/" : "midpoint/");
            Terms t;
            t.upfront = upfront;
            t.isda = isda;
            for (const auto rule : {DateGeneration::CDS2015, DateGeneration::CDS, DateGeneration::OldCDS,
                                    DateGeneration::TwentiethIMM, DateGeneration::Forward}) {
                t.rule = rule;
                for (const Integer settlementDays : {0, 1}) {
                    t.settlementDays = settlementDays;
                    addQuotes(out, model + ruleName(rule) + "/" + std::to_string(settlementDays) + "d", t);
                }
            }
            t.rule = DateGeneration::CDS2015;
            t.settlementDays = 1;
            t.lastDayIncluded = true;
            addQuotes(out, model + "last_day_included", t);
            t.rebatesAccrual = false;
            addQuotes(out, model + "no_rebate", t);
            t.target = true;
            t.convention = ModifiedFollowing;
            t.frequency = Semiannual;
            t.tenor = 6 * Months;
            addQuotes(out, model + "short_target", t);

            t = Terms();
            t.upfront = upfront;
            t.isda = isda;
            t.start = Date(20, September, 2025);
            addQuotes(out, model + "off_the_run", t);
            t.start = Date();
            t.settlesAccrual = false;
            addQuotes(out, model + "no_accrual_at_default", t);
            t.settlesAccrual = true;
            t.paysAtDefaultTime = false;
            addQuotes(out, model + "pays_at_period_end", t);
            t.paysAtDefaultTime = true;

            // the upfront is paid on the evaluation date
            t.upfrontSettlementDays = 0;
            addQuotes(out, model + "paid_today", t);
            for (const bool include : {false, true}) {
                Market m;
                m.includeTodaysCashFlows = include;
                addQuotes(out, model + "paid_today/include_" + (include ? "true" : "false"), t, m);
            }
            // both days are the twentieth, a payment date
            Market twentieth;
            twentieth.today = Date(20, March, 2026);
            twentieth.next = Date(22, June, 2026);
            addQuotes(out, model + "payment_date", t, twentieth);

            // the discount curve starts on the payment date of the upfront
            t.upfrontSettlementDays = 3;
            Market late;
            late.discountStart = Date(17, February, 2026);
            addQuotes(out, model + "late_discount_curve", t, late);

            // the trade date is given: it stays when the evaluation date moves
            Market soon;
            soon.next = Date(13, February, 2026);
            for (const auto rule : {DateGeneration::CDS2015, DateGeneration::OldCDS}) {
                t.rule = rule;
                for (const Integer settlementDays : {0, 1}) {
                    t.settlementDays = settlementDays;
                    for (const Date& trade : {Date(11, February, 2026), Date(12, February, 2026), Date(2, March, 2026)}) {
                        t.trade = trade;
                        addQuotes(out, model + "trade_date/" + ruleName(rule) + "/" + std::to_string(settlementDays) +
                                           "d/" + std::to_string(trade.serialNumber()), t, soon);
                    }
                }
            }
        }
    }

    const std::vector<Real> spreads = {0.0060, 0.0085, 0.0110, 0.0125, 0.0135};
    const std::vector<Real> upfronts = {-0.0030, -0.0020, 0.0060, 0.0150, 0.0260};
    for (const bool upfront : {false, true}) {
        for (const bool isda : {false, true}) {
            Terms t;
            t.upfront = upfront;
            t.isda = isda;
            t.settlementDays = 1;
            t.lastDayIncluded = true;
            for (const auto rule : {DateGeneration::CDS2015, DateGeneration::TwentiethIMM}) {
                t.rule = rule;
                const std::string name = std::string(upfront ? "upfront/" : "spread/") +
                                         (isda ? "isda/" : "midpoint/") + ruleName(rule);
                addCurve<HazardRate, BackwardFlat>(out, name + "/hazard_rate", t, upfront ? upfronts : spreads);
                addCurve<SurvivalProbability, LogLinear>(out, name + "/survival", t, upfront ? upfronts : spreads);
            }
            t.rule = DateGeneration::CDS2015;
            t.trade = Date(12, February, 2026);
            addCurve<HazardRate, BackwardFlat>(out,
                                               std::string(upfront ? "upfront/" : "spread/") +
                                                   (isda ? "isda/" : "midpoint/") + "trade_date/hazard_rate",
                                               t, upfront ? upfronts : spreads, Date(13, February, 2026));
        }
    }

    {
        // the swap would be settled before the protection starts
        Settings::instance().evaluationDate() = Date(12, February, 2026);
        FlatHazardRate hazard(0, NullCalendar(), 0.025, Actual365Fixed());
        Terms t;
        t.trade = Date(6, February, 2026);
        std::string message = "none";
        try {
            makeHelper(t, 0.01, 0.01, Handle<YieldTermStructure>(ext::make_shared<FlatForward>(
                                          0, NullCalendar(), 0.03, Actual365Fixed())))
                ->setTermStructure(&hazard);
        } catch (const Error& e) {
            message = e.what();
        }
        out.addCase("refused/trade_date", json{{"terms", describe(t)}, {"today", 46065}}, json{{"message", message}});
    }

    for (bool upfront : {false, true}) {
        for (bool isda : {false, true}) {
            Terms t;
            t.upfront = upfront;
            t.isda = isda;
            addNotifications(out, std::string(upfront ? "upfront" : "spread") + (isda ? "/isda" : "/midpoint"), t);
        }
    }
    out.write();
    return 0;
}
