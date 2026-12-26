// migration-harness/cpp/probes/experimental/termstructures/basis_swap_rate_helpers_probe.cpp
// Reference values for the three basis-swap rate helpers.
//
//   "dates/..."    the dates for evaluation dates over two years
//   "quote/..."    the quote implied by a given curve, with par and with indexed coupons
//   "options/..."  each argument off its default: dates, the coupons of both legs and the implied quote
//   "moving/..."   dates over a year for several rules, payment lags and frequencies
//   "error/..."    what the helpers refuse, and what they say without a curve

#include <ql/version.hpp>
#include <ql/cashflows/coupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/stubiborcoupon.hpp>
#include <ql/experimental/termstructures/basisswapratehelpers.hpp>
#include <ql/indexes/ibor/fedfunds.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <sstream>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct Config {
        std::string name;
        std::string kind;
        bool bootstrapBase = false;
        bool external = true;
        Integer months = 60;
        bool endOfMonth = false;
        Integer lag = 0;
        std::optional<Frequency> frequency; // of an overnight leg
        std::optional<bool> indexed;
        DateGeneration::Rule rule = DateGeneration::Backward;
        bool baseSimple = false;
        bool otherSimple = false;
        bool telescopic = false;
        bool onIborLeg = false;
        std::string stub;    // of the leg with a curve of its own
        std::string badStub; // of the other
        std::string null;    // "base" or "other"
    };

    json inputs(const Config& c) {
        json j{{"kind", c.kind},
               {"bootstrap_base", c.bootstrapBase},
               {"external_discount", c.external},
               {"months", c.months},
               {"end_of_month", c.endOfMonth},
               {"payment_lag", c.lag},
               {"rule", int(c.rule)},
               {"base_simple", c.baseSimple},
               {"other_simple", c.otherSimple},
               {"telescopic", c.telescopic},
               {"on_ibor_leg", c.onIborLeg},
               {"stub", c.stub},
               {"bad_stub", c.badStub},
               {"null", c.null}};
        j["frequency"] = c.frequency ? json(int(*c.frequency)) : json(nullptr);
        j["indexed"] = c.indexed ? json(*c.indexed) : json(nullptr);
        return j;
    }

    StubIndexSelection selection(const std::string& convention, const Handle<YieldTermStructure>& curve) {
        if (convention.empty())
            return {};
        return {convention == "closest" ? StubIndexSelection::ClosestIndex : StubIndexSelection::Interpolated,
                {ext::make_shared<USDLibor>(1 * Months, curve), ext::make_shared<USDLibor>(3 * Months, curve),
                 ext::make_shared<USDLibor>(6 * Months, curve)}};
    }

    struct Built {
        ext::shared_ptr<RateHelper> helper;
        ext::shared_ptr<Swap> swap;
    };

    Built build(const Config& c,
                const Handle<Quote>& basis,
                const Calendar& calendar,
                const Handle<YieldTermStructure>& known,
                const Handle<YieldTermStructure>& discount) {
        const Handle<YieldTermStructure> none;
        const auto& baseCurve = c.bootstrapBase ? none : known;
        const auto& otherCurve = c.bootstrapBase ? known : none;
        const auto& discounting = c.external ? discount : none;
        const Period tenor = c.months * Months;
        const auto averaging = [](bool simple) { return simple ? RateAveraging::Simple : RateAveraging::Compound; };
        const auto stub = selection(c.stub, known), badStub = selection(c.badStub, known);
        if (c.kind == "ibor_ibor") {
            ext::shared_ptr<IborIndex> base = ext::make_shared<USDLibor>(3 * Months, baseCurve);
            ext::shared_ptr<IborIndex> other = ext::make_shared<USDLibor>(6 * Months, otherCurve);
            if (c.null == "base")
                base.reset();
            if (c.null == "other")
                other.reset();
            const auto h = ext::make_shared<IborIborBasisSwapRateHelper>(
                basis, tenor, 2, calendar, ModifiedFollowing, c.endOfMonth, base, other, discounting, c.bootstrapBase,
                c.indexed, c.rule, c.lag, c.bootstrapBase ? badStub : stub, c.bootstrapBase ? stub : badStub);
            return {h, h->swap()};
        }
        if (c.kind == "overnight_ibor") {
            ext::shared_ptr<OvernightIndex> base = ext::make_shared<Sofr>(baseCurve);
            ext::shared_ptr<IborIndex> other = ext::make_shared<USDLibor>(6 * Months, otherCurve);
            if (c.null == "base")
                base.reset();
            if (c.null == "other")
                other.reset();
            const auto h = ext::make_shared<OvernightIborBasisSwapRateHelper>(
                basis, tenor, 2, calendar, ModifiedFollowing, c.endOfMonth, base, other, discounting, c.bootstrapBase,
                c.lag, c.frequency, c.indexed, c.rule, averaging(c.baseSimple), c.telescopic, c.onIborLeg,
                c.bootstrapBase ? stub : badStub);
            return {h, h->swap()};
        }
        ext::shared_ptr<OvernightIndex> base = ext::make_shared<FedFunds>(baseCurve);
        ext::shared_ptr<OvernightIndex> other = ext::make_shared<Sofr>(otherCurve);
        if (c.null == "base")
            base.reset();
        if (c.null == "other")
            other.reset();
        const auto h = ext::make_shared<OvernightOvernightBasisSwapRateHelper>(
            basis, tenor, 2, calendar, ModifiedFollowing, c.endOfMonth, base, other, discounting, c.bootstrapBase,
            c.lag, c.frequency ? *c.frequency : Annual, averaging(c.baseSimple), averaging(c.otherSimple),
            c.telescopic, c.rule);
        return {h, h->swap()};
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
        for (const std::string kind : {"ibor_ibor", "overnight_ibor", "overnight_overnight"})
            for (bool bootstrapBase : {false, true}) {
                const auto add = [&](const std::string& name, auto change) {
                    Config c;
                    c.kind = kind;
                    c.bootstrapBase = bootstrapBase;
                    change(c);
                    c.name = kind + (bootstrapBase ? "/base/" : "/other/") + name;
                    all.push_back(c);
                };
                const bool ibor = kind != "overnight_overnight", overnight = kind != "ibor_ibor";
                add("default", [](Config&) {});
                add("20M", [](Config& c) { c.months = 20; });
                add("20M/forward", [](Config& c) { c.months = 20, c.rule = DateGeneration::Forward; });
                add("20M/eom", [](Config& c) { c.months = 20, c.endOfMonth = true; });
                add("payment_lag", [](Config& c) { c.lag = 2; });
                if (ibor) {
                    add("indexed", [](Config& c) { c.indexed = true; });
                    add("par", [](Config& c) { c.indexed = false; });
                }
                if (overnight) {
                    add("no_discount_curve", [](Config& c) { c.external = false; });
                    add("no_discount_curve/payment_lag", [](Config& c) { c.external = false, c.lag = 2; });
                    add("annual", [](Config& c) { c.frequency = Annual; });
                    add("quarterly", [](Config& c) { c.frequency = Quarterly; });
                    add("no_frequency", [](Config& c) { c.frequency = NoFrequency; });
                    add("simple", [](Config& c) { c.baseSimple = true; });
                    add("telescopic", [](Config& c) { c.telescopic = true; });
                    add("simple/telescopic", [](Config& c) { c.baseSimple = true, c.telescopic = true; });
                }
                if (kind == "overnight_ibor")
                    add("on_ibor_leg", [](Config& c) { c.onIborLeg = true; });
                if (kind == "overnight_overnight")
                    add("other_simple", [](Config& c) { c.otherSimple = true; });
                if (kind == "ibor_ibor" || (kind == "overnight_ibor" && bootstrapBase))
                    for (const std::string stub : {"closest", "interpolated"})
                        add("stub/" + stub, [&](Config& c) {
                            // the leg with a curve pays every three or every six months
                            c.months = kind == "ibor_ibor" && !bootstrapBase ? 14 : 8;
                            c.indexed = true;
                            c.stub = stub;
                        });
            }
        return all;
    }

    std::vector<Config> moving() {
        std::vector<Config> all;
        for (const std::string kind : {"ibor_ibor", "overnight_ibor", "overnight_overnight"})
            for (auto rule : {DateGeneration::Backward, DateGeneration::Forward})
                for (Integer lag : {0, 2})
                    for (auto frequency : {Annual, NoFrequency}) {
                        if (kind == "ibor_ibor" && frequency != Annual)
                            continue;
                        Config c;
                        c.kind = kind;
                        c.rule = rule;
                        c.lag = lag;
                        c.frequency = frequency;
                        c.months = 20;
                        c.telescopic = true;
                        c.name = kind + (rule == DateGeneration::Backward ? "/backward" : "/forward") +
                                 (lag == 0 ? "" : "/payment_lag") + (frequency == Annual ? "" : "/no_frequency");
                        all.push_back(c);
                    }
        return all;
    }

    std::vector<Config> errors() {
        std::vector<Config> all;
        const auto add = [&](const std::string& name, const std::string& kind, auto change) {
            Config c;
            c.kind = kind;
            c.name = kind + "/" + name;
            change(c);
            all.push_back(c);
        };
        for (const std::string kind : {"ibor_ibor", "overnight_ibor", "overnight_overnight"}) {
            add("null_base", kind, [](Config& c) { c.null = "base"; });
            add("null_other", kind, [](Config& c) { c.null = "other"; });
            add("no_curve", kind, [](Config&) {});
            add("no_curve/base", kind, [](Config& c) { c.bootstrapBase = true; });
            add("no_curve/no_discount_curve", kind, [](Config& c) { c.external = false; });
        }
        for (const std::string kind : {"ibor_ibor", "overnight_ibor"})
            add("stub_on_bootstrapped_leg", kind, [](Config& c) { c.indexed = true, c.badStub = "closest"; });
        add("stub_on_bootstrapped_leg/base", "ibor_ibor", [](Config& c) {
            c.bootstrapBase = true, c.indexed = true, c.badStub = "closest";
        });
        add("stub_of_par_coupons", "ibor_ibor",
            [](Config& c) { c.months = 14, c.indexed = false, c.stub = "closest"; });
        return all;
    }

}

int main() {
    ReferenceWriter out("experimental/termstructures/basis_swap_rate_helpers", QL_VERSION,
                        "basis_swap_rate_helpers_probe");
    const Calendar calendar = UnitedStates(UnitedStates::GovernmentBond);
    const DayCounter dc = Actual365Fixed();
    const Handle<Quote> basis(ext::make_shared<SimpleQuote>(0.0010));

    const auto make = [&](const std::string& kind, const Period& tenor, bool endOfMonth,
                          const Handle<YieldTermStructure>& known,
                          const Handle<YieldTermStructure>& discount) -> ext::shared_ptr<RateHelper> {
        if (kind == "overnight_ibor")
            return ext::make_shared<OvernightIborBasisSwapRateHelper>(
                basis, tenor, 2, calendar, ModifiedFollowing, endOfMonth, ext::make_shared<Sofr>(known),
                ext::make_shared<USDLibor>(6 * Months), discount);
        const bool bootstrapBase = kind == "ibor_ibor_base";
        return ext::make_shared<IborIborBasisSwapRateHelper>(
            basis, tenor, 2, calendar, ModifiedFollowing, endOfMonth,
            ext::make_shared<USDLibor>(3 * Months, bootstrapBase ? Handle<YieldTermStructure>() : known),
            ext::make_shared<USDLibor>(6 * Months, bootstrapBase ? known : Handle<YieldTermStructure>()), discount,
            bootstrapBase);
    };

    // dates, as serial numbers
    for (const std::string kind : {"ibor_ibor_base", "overnight_ibor"})
        for (int months : {18, 120})
            for (bool endOfMonth : {false, true}) {
                json rows = json::array();
                for (Date d(1, January, 2026); d <= Date(31, December, 2027); d += 3) {
                    Settings::instance().evaluationDate() = d;
                    const Handle<YieldTermStructure> flat(ext::make_shared<FlatForward>(d, 0.02, dc));
                    const auto helper = make(kind, months * Months, endOfMonth, flat, flat);
                    std::ostringstream row;
                    row << d.serialNumber() << ' ' << helper->earliestDate().serialNumber() << ' '
                        << helper->maturityDate().serialNumber() << ' '
                        << helper->latestRelevantDate().serialNumber() << ' ' << helper->pillarDate().serialNumber()
                        << ' ' << helper->latestDate().serialNumber();
                    rows.push_back(row.str());
                }
                out.addCase("dates/" + kind + "/" + std::to_string(months) + "M" + (endOfMonth ? "/eom" : ""),
                            json{{"kind", kind},
                                 {"months", months},
                                 {"end_of_month", endOfMonth},
                                 {"columns",
                                  "evaluationDate earliestDate maturityDate latestRelevantDate pillarDate latestDate"}},
                            json{{"rows", rows}});
            }

    // implied quotes; the swaps start on the last business day of January, so the end-of-month flag matters
    const Date today(28, January, 2026);
    Settings::instance().evaluationDate() = today;
    const auto curve = [&](Rate r1, Rate r2, Rate r3) {
        return ext::make_shared<ZeroCurve>(std::vector<Date>{today, today + 3 * Years, today + 40 * Years},
                                           std::vector<Rate>{r1, r2, r3}, dc);
    };
    const Handle<YieldTermStructure> known(curve(0.010, 0.025, 0.040));
    const Handle<YieldTermStructure> discount(curve(0.050, 0.060, 0.070));
    const auto solved = curve(0.012, 0.030, 0.043);
    for (const std::string kind : {"ibor_ibor_base", "ibor_ibor_other", "overnight_ibor"})
        for (int months : {12, 60, 240})
            for (bool endOfMonth : {false, true})
                for (bool external : {true, false})
                  for (bool par : {true, false}) {
                    if (!external && kind != "overnight_ibor")
                        continue; // the Ibor-Ibor helper needs a discount curve
                    if (par)
                        IborCoupon::Settings::instance().createAtParCoupons();
                    else
                        IborCoupon::Settings::instance().createIndexedCoupons();
                    const auto helper = make(kind, months * Months, endOfMonth, known,
                                             external ? discount : Handle<YieldTermStructure>());
                    helper->setTermStructure(solved.get());
                    out.addCase("quote/" + kind + "/" + std::to_string(months) + "M" + (endOfMonth ? "/eom" : "") +
                                    (external ? "" : "/no_discount_curve") + (par ? "" : "/indexed"),
                                json{{"kind", kind},
                                     {"months", months},
                                     {"end_of_month", endOfMonth},
                                     {"external_discount", external},
                                     {"par", par}},
                                json{{"implied_quote", helper->impliedQuote()}});
                }

    IborCoupon::Settings::instance().createAtParCoupons();
    for (const auto& c : options()) {
        const auto built = build(c, basis, calendar, known, discount);
        built.helper->setTermStructure(solved.get());
        out.addCase("options/" + c.name, inputs(c),
                    json{{"dates", dates(*built.helper)},
                         {"base_leg", coupons(built.swap->leg(0))},
                         {"other_leg", coupons(built.swap->leg(1))},
                         {"implied_quote", built.helper->impliedQuote()}});
    }

    for (const auto& c : errors()) {
        std::string message;
        try {
            build(c, basis, calendar, known, discount).helper->impliedQuote();
        } catch (const std::exception& e) {
            message = e.what();
        }
        QL_REQUIRE(!message.empty(), c.name << " was expected to fail");
        out.addCase("error/" + c.name, inputs(c), json{{"message", message}});
    }

    for (const auto& c : moving()) {
        json rows = json::array();
        for (Date d(1, January, 2026); d <= Date(31, December, 2026); d += 2) {
            Settings::instance().evaluationDate() = d;
            const Handle<YieldTermStructure> flat(ext::make_shared<FlatForward>(d, 0.02, dc));
            rows.push_back(std::to_string(d.serialNumber()) + " " + dates(*build(c, basis, calendar, flat, flat).helper));
        }
        out.addCase("moving/" + c.name, inputs(c), json{{"rows", rows}});
    }
    out.write();
    return 0;
}
