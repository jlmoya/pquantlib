// migration-harness/cpp/probes/java/experimental/termstructures/overnight_indexed_funding_rate_helper_probe.cpp
// Reference values for OvernightIndexedFundingRateHelper.
//
//   "options/..."    each argument off its default, with both constructors: the dates, the coupons, the exchanges and
//                    the implied margin
//   "moving/..."     dates for the evaluation dates of a year
//   "bootstrap/..."  curve nodes for two sets of quotes
//   "error/..."      what the helper refuses

#include <ql/version.hpp>
#include <ql/cashflows/coupon.hpp>
#include <ql/experimental/termstructures/overnightindexedfundingratehelper.hpp>
#include <ql/indexes/ibor/aonia.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/australia.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <sstream>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(30, September, 2025);

    struct Config {
        std::string name;
        bool aonia = false;
        Period tenor = 2 * Years;
        Date start, end; // the second constructor, if given
        Natural settlementDays = 2;
        BusinessDayConvention convention = ModifiedFollowing;
        bool endOfMonth = false;
        Period paymentTenor = 3 * Months;
        std::string dayCounter = "Actual/360"; // empty: that of the index
        Integer lag = 0;
        bool telescopic = false;
        DateGeneration::Rule rule = DateGeneration::Backward;
        Pillar::Choice pillar = Pillar::LastRelevantDate;
        Date customPillar;
        std::string index; // "null" or "no_curve"
    };

    json serial(const Date& d) { return d == Date() ? json(nullptr) : json(d.serialNumber()); }
    json period(const Period& p) { return json::array({p.length(), int(p.units())}); }

    json inputs(const Config& c) {
        return json{{"aonia", c.aonia},
                    {"tenor", period(c.tenor)},
                    {"start", serial(c.start)},
                    {"end", serial(c.end)},
                    {"settlement_days", c.settlementDays},
                    {"convention", int(c.convention)},
                    {"end_of_month", c.endOfMonth},
                    {"payment_tenor", period(c.paymentTenor)},
                    {"day_counter", c.dayCounter},
                    {"payment_lag", c.lag},
                    {"telescopic", c.telescopic},
                    {"rule", int(c.rule)},
                    {"pillar", int(c.pillar)},
                    {"custom_pillar", serial(c.customPillar)},
                    {"index", c.index}};
    }

    ext::shared_ptr<OvernightIndexedFundingRateHelper>
    build(const Config& c, Spread margin, const Handle<YieldTermStructure>& projection) {
        const Handle<YieldTermStructure> curve = c.index == "no_curve" ? Handle<YieldTermStructure>() : projection;
        ext::shared_ptr<OvernightIndex> index;
        Calendar calendar;
        if (c.aonia) {
            index = ext::make_shared<Aonia>(curve);
            calendar = Australia();
        } else {
            index = ext::make_shared<Sofr>(curve);
            calendar = UnitedStates(UnitedStates::Settlement);
        }
        if (c.index == "null")
            index.reset();
        DayCounter dayCounter;
        if (c.dayCounter == "Actual/360")
            dayCounter = Actual360();
        else if (!c.dayCounter.empty())
            dayCounter = Actual365Fixed();
        if (c.start != Date())
            return ext::make_shared<OvernightIndexedFundingRateHelper>(
                margin, c.start, c.end, calendar, c.convention, c.endOfMonth, index, c.paymentTenor, dayCounter, c.lag,
                c.telescopic, c.rule, c.pillar, c.customPillar);
        return ext::make_shared<OvernightIndexedFundingRateHelper>(
            margin, c.tenor, c.settlementDays, calendar, c.convention, c.endOfMonth, index, c.paymentTenor, dayCounter,
            c.lag, c.telescopic, c.rule, c.pillar, c.customPillar);
    }

    std::string dates(const RateHelper& helper) {
        std::ostringstream row;
        row << helper.earliestDate().serialNumber() << ' ' << helper.maturityDate().serialNumber() << ' '
            << helper.latestRelevantDate().serialNumber() << ' ' << helper.pillarDate().serialNumber() << ' '
            << helper.latestDate().serialNumber();
        return row.str();
    }

    json coupons(const Leg& leg) {
        json rows = json::array();
        for (const auto& cf : leg) {
            const auto coupon = ext::dynamic_pointer_cast<Coupon>(cf);
            std::ostringstream row;
            row << coupon->accrualStartDate().serialNumber() << ' ' << coupon->accrualEndDate().serialNumber() << ' '
                << coupon->date().serialNumber();
            rows.push_back(row.str());
        }
        return rows;
    }

    std::vector<Config> options() {
        std::vector<Config> all;
        for (bool dated : {false, true}) {
            const auto add = [&](const std::string& name, auto change) {
                Config c;
                c.name = (dated ? "dated/" : "tenor/") + name;
                if (dated)
                    c.start = Date(2, October, 2025), c.end = Date(2, October, 2027);
                change(c);
                all.push_back(c);
            };
            add("default", [](Config&) {});
            add("payment_lag", [](Config& c) { c.lag = 2; });
            add("telescopic", [](Config& c) { c.telescopic = true; });
            add("telescopic/payment_lag", [](Config& c) { c.telescopic = true, c.lag = 2; });
            add("payment_tenor", [](Config& c) { c.paymentTenor = 1 * Years; });
            add("payment_tenor/stub", [](Config& c) { c.paymentTenor = 9 * Months; });
            add("payment_tenor/stub/forward",
                [](Config& c) { c.paymentTenor = 9 * Months, c.rule = DateGeneration::Forward; });
            add("following", [](Config& c) { c.convention = Following; });
            add("unadjusted", [](Config& c) { c.convention = Unadjusted, c.lag = 1; });
            add("day_counter", [](Config& c) { c.dayCounter = "Actual/365 (Fixed)"; });
            add("day_counter_of_the_index", [](Config& c) { c.dayCounter = ""; });
            add("pillar/maturity", [](Config& c) { c.pillar = Pillar::MaturityDate, c.lag = 2; });
            add("pillar/first", [](Config& c) {
                c.pillar = Pillar::CustomDate, c.customPillar = Date(2, October, 2025), c.lag = 2;
            });
            add("pillar/custom", [](Config& c) {
                c.pillar = Pillar::CustomDate, c.customPillar = Date(1, June, 2027), c.lag = 2;
            });
            add("pillar/last", [](Config& c) {
                c.pillar = Pillar::CustomDate, c.customPillar = Date(6, October, 2027), c.lag = 2;
            });
            // a custom date is ignored without that choice
            add("pillar/ignored", [](Config& c) { c.customPillar = Date(1, June, 2020); });
        }
        Config c;
        c.name = "tenor/today", c.settlementDays = 0;
        all.push_back(c);
        c = Config(), c.name = "tenor/end_of_month", c.settlementDays = 0, c.endOfMonth = true;
        all.push_back(c);
        c = Config(), c.name = "tenor/one_day", c.aonia = true, c.tenor = 1 * Days, c.settlementDays = 0;
        c.paymentTenor = 12 * Months, c.convention = Following, c.telescopic = true;
        all.push_back(c);
        // starts on a holiday, and has started before the evaluation date
        c = Config(), c.name = "dated/holiday", c.start = Date(4, October, 2025), c.end = Date(4, October, 2026);
        all.push_back(c);
        c = Config(), c.name = "dated/started", c.start = Date(1, August, 2025), c.end = Date(1, August, 2026);
        all.push_back(c);
        c.name = "dated/started/telescopic", c.telescopic = true, c.lag = 2;
        all.push_back(c);
        return all;
    }

    std::vector<Config> moving() {
        std::vector<Config> all;
        for (Integer lag : {0, 2})
            for (bool endOfMonth : {false, true})
                for (auto convention : {ModifiedFollowing, Following})
                    for (const auto& tenor : {3 * Months, 1 * Years}) {
                        Config c;
                        std::ostringstream name;
                        name << tenor << (convention == Following ? "/following" : "")
                             << (endOfMonth ? "/end_of_month" : "") << (lag == 0 ? "" : "/payment_lag");
                        c.name = name.str();
                        c.lag = lag;
                        c.endOfMonth = endOfMonth;
                        c.convention = convention;
                        c.tenor = tenor;
                        c.telescopic = true;
                        all.push_back(c);
                    }
        return all;
    }

    std::vector<Config> errors() {
        std::vector<Config> all;
        const auto add = [&](const std::string& name, auto change) {
            Config c;
            c.name = name;
            change(c);
            all.push_back(c);
        };
        add("null_index", [](Config& c) { c.index = "null"; });
        add("index_without_curve", [](Config& c) { c.index = "no_curve"; });
        add("payment_tenor/zero", [](Config& c) { c.paymentTenor = 0 * Months; });
        add("payment_tenor/negative", [](Config& c) { c.paymentTenor = -3 * Months; });
        add("payment_lag", [](Config& c) { c.lag = -1; });
        add("tenor/zero", [](Config& c) { c.tenor = 0 * Days; });
        add("tenor/negative", [](Config& c) { c.tenor = -1 * Years; });
        add("dates/equal", [](Config& c) { c.start = c.end = Date(2, October, 2025); });
        add("dates/reversed", [](Config& c) { c.start = Date(2, October, 2026), c.end = Date(2, October, 2025); });
        add("pillar/missing", [](Config& c) { c.pillar = Pillar::CustomDate; });
        add("pillar/early", [](Config& c) {
            c.pillar = Pillar::CustomDate, c.customPillar = Date(1, October, 2025);
        });
        add("pillar/late", [](Config& c) {
            c.pillar = Pillar::CustomDate, c.customPillar = Date(5, October, 2027);
        });
        add("no_term_structure", [](Config&) {});
        return all;
    }

}

int main() {
    ReferenceWriter out("experimental/termstructures/overnight_indexed_funding_rate_helper", QL_VERSION,
                        "overnight_indexed_funding_rate_helper_probe");
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const auto curve = [&](Rate r1, Rate r2, Rate r3) {
        return ext::make_shared<ZeroCurve>(std::vector<Date>{today, today + 1 * Years, today + 40 * Years},
                                           std::vector<Rate>{r1, r2, r3}, dc);
    };
    const Handle<YieldTermStructure> projection(curve(0.040, 0.036, 0.042));
    const auto discount = curve(0.045, 0.043, 0.051);

    json fixings = json::array();
    Sofr sofr;
    for (Date d(30, July, 2025); d < today; ++d)
        if (sofr.isValidFixingDate(d)) {
            const Rate fixing = 0.043 + 1.0e-5 * (d.serialNumber() % 50);
            sofr.addFixing(d, fixing);
            fixings.push_back(json::array({d.serialNumber(), fixing}));
        }
    out.addCase("fixings", json::object(), json{{"fixings", fixings}});

    for (const auto& c : options()) {
        const auto helper = build(c, 0.003, projection);
        const std::string before = dates(*helper);
        helper->setTermStructure(discount.get());
        QL_REQUIRE(before == dates(*helper), "the dates changed with the curve");
        json exchanges = json::array();
        for (const auto& cf : helper->swap()->leg(1))
            exchanges.push_back(json::array({cf->date().serialNumber(), cf->amount()}));
        out.addCase("options/" + c.name, inputs(c),
                    json{{"dates", dates(*helper)},
                         {"coupons", coupons(helper->swap()->leg(0))},
                         {"exchanges", exchanges},
                         {"npv", helper->swap()->NPV()},
                         {"implied_quote", helper->impliedQuote()},
                         {"quote_error", helper->quoteError()}});
    }

    for (const auto& c : errors()) {
        std::string message;
        try {
            build(c, 0.003, projection)->impliedQuote();
        } catch (const std::exception& e) {
            message = e.what();
        }
        QL_REQUIRE(!message.empty(), c.name << " was expected to fail");
        out.addCase("error/" + c.name, inputs(c), json{{"message", message}});
    }

    for (const Integer lag : {0, 2}) {
        Config c;
        c.lag = lag;
        c.telescopic = true;
        std::vector<ext::shared_ptr<RateHelper>> helpers;
        const std::vector<std::pair<Period, Spread>> quotes = {
            {3 * Months, 0.0009}, {6 * Months, 0.0020}, {1 * Years, 0.0032}, {2 * Years, 0.0054}, {5 * Years, 0.0084},
            {10 * Years, 0.0084}, {30 * Years, 0.0090}};
        json rows = json::array();
        for (const auto& [tenor, margin] : quotes) {
            c.tenor = tenor;
            helpers.push_back(build(c, margin, projection));
            rows.push_back(json{{"tenor", period(tenor)}, {"margin", margin}});
        }
        const PiecewiseYieldCurve<Discount, LogLinear> bootstrapped(today, helpers, dc);
        json nodes = json::array();
        for (const auto& [d, value] : bootstrapped.nodes())
            nodes.push_back(json::array({d.serialNumber(), value}));
        json in = inputs(c);
        in["quotes"] = rows;
        out.addCase("bootstrap/payment_lag_" + std::to_string(lag), in, json{{"nodes", nodes}});
    }

    for (const auto& c : moving()) {
        json rows = json::array();
        for (Date d(1, January, 2026); d <= Date(31, December, 2026); d += 1) {
            Settings::instance().evaluationDate() = d;
            const Handle<YieldTermStructure> flat(ext::make_shared<FlatForward>(d, 0.04, dc));
            rows.push_back(std::to_string(d.serialNumber()) + " " + dates(*build(c, 0.003, flat)));
        }
        out.addCase("moving/" + c.name, inputs(c), json{{"rows", rows}});
    }
    out.write();
    return 0;
}
