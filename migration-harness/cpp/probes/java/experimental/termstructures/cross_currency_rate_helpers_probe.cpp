// migration-harness/cpp/probes/experimental/termstructures/cross_currency_rate_helpers_probe.cpp
// Reference values for the three cross-currency rate helpers (constant-notional basis, mark-to-market basis, fixed
// against floating): their dates over two years of evaluation dates, the quotes they imply from given curves, curves
// bootstrapped on them, and the inputs they reject.

#include <ql/version.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/experimental/termstructures/crosscurrencyratehelpers.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <sstream>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    struct Terms {
        std::string kind;                                   // const_basis, mtm_basis or fixed_float
        bool overnight = false;                             // overnight instead of 3M Ibor indexes
        ext::optional<Frequency> frequency = ext::nullopt;  // base leg, floating leg for fixed_float
        ext::optional<Frequency> quoteFrequency = ext::nullopt;
        Integer lag = 0;
        Integer months = 63;
        bool endOfMonth = false;
        bool collateralOnBase = false; // on the fixed leg for fixed_float
        bool basisOnBase = true;
        bool baseResettable = false;
        bool par = true; // irrelevant to overnight legs, so those are priced with indexed Ibor coupons
    };

    std::string text(ext::optional<Frequency> f) {
        return f ? std::to_string(Integer(*f)) : "unset";
    }

    json inputs(const Terms& t) {
        return json{{"kind", t.kind},
                    {"overnight", t.overnight},
                    {"frequency", text(t.frequency)},
                    {"quote_frequency", text(t.quoteFrequency)},
                    {"lag", t.lag},
                    {"months", t.months},
                    {"end_of_month", t.endOfMonth},
                    {"collateral_on_base", t.collateralOnBase},
                    {"basis_on_base", t.basisOnBase},
                    {"base_resettable", t.baseResettable},
                    {"par", t.par}};
    }

    std::string name(const Terms& t) {
        std::ostringstream s;
        s << t.kind << (t.overnight ? "/overnight" : "/ibor") << '/' << t.months << 'M';
        if (t.kind != "fixed_float")
            s << "/freq_" << text(t.frequency) << '_' << text(t.quoteFrequency);
        s << "/lag" << t.lag;
        if (t.endOfMonth)
            s << "/eom";
        s << (t.collateralOnBase ? "/collateral_base" : "/collateral_quote");
        if (t.kind != "fixed_float")
            s << (t.basisOnBase ? "/basis_base" : "/basis_quote");
        if (t.kind == "mtm_basis")
            s << (t.baseResettable ? "/reset_base" : "/reset_quote");
        if (!t.par)
            s << "/indexed";
        return s.str();
    }

    ext::shared_ptr<RateHelper> make(const Terms& t,
                                     Real quote,
                                     const Handle<YieldTermStructure>& baseForecast,
                                     const Handle<YieldTermStructure>& quoteForecast,
                                     const Handle<YieldTermStructure>& collateral) {
        const Handle<Quote> q(ext::make_shared<SimpleQuote>(quote));
        const Calendar calendar = UnitedStates(UnitedStates::GovernmentBond);
        const Period tenor = t.months * Months;
        ext::shared_ptr<IborIndex> base, quoteIndex;
        if (t.overnight) {
            base = ext::make_shared<Eonia>(baseForecast);
            quoteIndex = ext::make_shared<Sofr>(quoteForecast);
        } else {
            base = ext::make_shared<Euribor3M>(baseForecast);
            quoteIndex = ext::make_shared<USDLibor>(3 * Months, quoteForecast);
        }
        if (t.kind == "const_basis")
            return ext::make_shared<ConstNotionalCrossCurrencyBasisSwapRateHelper>(
                q, tenor, 2, calendar, ModifiedFollowing, t.endOfMonth, base, quoteIndex, collateral,
                t.collateralOnBase, t.basisOnBase, t.frequency, t.lag, t.quoteFrequency);
        if (t.kind == "mtm_basis")
            return ext::make_shared<MtMCrossCurrencyBasisSwapRateHelper>(
                q, tenor, 2, calendar, ModifiedFollowing, t.endOfMonth, base, quoteIndex, collateral,
                t.collateralOnBase, t.basisOnBase, t.baseResettable, t.frequency, t.lag, t.quoteFrequency);
        return ext::make_shared<ConstNotionalCrossCurrencySwapRateHelper>(
            q, tenor, 2, calendar, Following, t.endOfMonth, Semiannual, Thirty360(Thirty360::BondBasis), base,
            collateral, t.collateralOnBase, t.lag, ext::nullopt, t.frequency);
    }

    std::string dates(const ext::shared_ptr<RateHelper>& helper) {
        std::ostringstream row;
        row << helper->earliestDate().serialNumber() << ' ' << helper->maturityDate().serialNumber() << ' '
            << helper->latestRelevantDate().serialNumber() << ' ' << helper->pillarDate().serialNumber() << ' '
            << helper->latestDate().serialNumber();
        return row.str();
    }

    std::vector<Terms> dateTerms() {
        std::vector<Terms> all;
        for (const std::string kind : {"const_basis", "mtm_basis", "fixed_float"})
            for (bool overnight : {false, true})
                for (Integer lag : {0, 2})
                    for (bool endOfMonth : {false, true}) {
                        if (endOfMonth && (overnight || lag != 0))
                            continue;
                        Terms t;
                        t.kind = kind;
                        t.overnight = overnight;
                        t.lag = lag;
                        t.endOfMonth = endOfMonth;
                        t.months = kind == "fixed_float" && overnight ? 6 : 18;
                        if (overnight)
                            t.frequency = Quarterly;
                        all.push_back(t);
                    }
        return all;
    }

    std::vector<Terms> quoteTerms() {
        std::vector<Terms> all;
        // every combination of sides and lags, on both kinds of index
        for (const std::string kind : {"const_basis", "mtm_basis"})
            for (bool overnight : {false, true})
                for (Integer lag : {0, 2})
                    for (bool collateralOnBase : {false, true})
                        for (bool basisOnBase : {false, true})
                            for (bool baseResettable : {false, true}) {
                                if (kind == "const_basis" && baseResettable)
                                    continue;
                                Terms t;
                                t.kind = kind;
                                t.overnight = overnight;
                                t.lag = lag;
                                t.collateralOnBase = collateralOnBase;
                                t.basisOnBase = basisOnBase;
                                t.baseResettable = baseResettable;
                                if (overnight) {
                                    t.frequency = Quarterly;
                                    t.par = false;
                                }
                                all.push_back(t);
                            }
        // payment frequencies, end of month, indexed coupons
        for (const std::string kind : {"const_basis", "mtm_basis"}) {
            Terms t;
            t.kind = kind;
            t.lag = 5;
            t.frequency = Semiannual;
            all.push_back(t);
            t.quoteFrequency = Quarterly;
            all.push_back(t);
            t.quoteFrequency = NoFrequency;
            all.push_back(t);
            t.frequency = NoFrequency;
            all.push_back(t);
            t.frequency = ext::nullopt;
            t.quoteFrequency = Semiannual;
            all.push_back(t);
            t.overnight = true;
            t.frequency = Annual;
            t.quoteFrequency = Quarterly;
            t.par = false;
            all.push_back(t);
            t = Terms();
            t.kind = kind;
            t.lag = 2;
            t.endOfMonth = true;
            all.push_back(t);
            t.par = false;
            all.push_back(t);
        }
        for (Integer lag : {0, 5})
            for (bool collateralOnFixed : {false, true})
                for (bool endOfMonth : {false, true})
                    for (bool par : {false, true}) {
                        Terms t;
                        t.kind = "fixed_float";
                        t.lag = lag;
                        t.collateralOnBase = collateralOnFixed;
                        t.endOfMonth = endOfMonth;
                        t.par = par;
                        all.push_back(t);
                    }
        for (Integer lag : {0, 2}) {
            Terms t;
            t.kind = "fixed_float";
            t.overnight = true;
            t.frequency = Quarterly;
            t.lag = lag;
            t.months = 6;
            t.par = false;
            all.push_back(t);
        }
        return all;
    }

    struct Flag : Observer {
        bool up = false;
        void update() override { up = true; }
    };

} // namespace

int main() {
    ReferenceWriter out("experimental/termstructures/cross_currency_rate_helpers", QL_VERSION,
                        "cross_currency_rate_helpers_probe");
    const DayCounter dc = Actual365Fixed();

    // dates, as serial numbers
    for (const Terms& t : dateTerms()) {
        json rows = json::array();
        for (Date d(1, January, 2026); d <= Date(31, December, 2027); d += 11) {
            Settings::instance().evaluationDate() = d;
            const Handle<YieldTermStructure> flat(ext::make_shared<FlatForward>(d, 0.02, dc));
            rows.push_back(std::to_string(d.serialNumber()) + ' ' + dates(make(t, 0.0, flat, flat, flat)));
        }
        out.addCase("dates/" + name(t), inputs(t), json{{"rows", rows}});
    }

    // implied quotes; the swaps end on April 30th, so the end-of-month flag matters
    const Date today(28, January, 2026);
    Settings::instance().evaluationDate() = today;
    const auto curve = [&](Rate r1, Rate r2, Rate r3) {
        return ext::make_shared<ZeroCurve>(std::vector<Date>{today, today + 3 * Years, today + 40 * Years},
                                           std::vector<Rate>{r1, r2, r3}, dc);
    };
    const Handle<YieldTermStructure> baseForecast(curve(0.010, 0.025, 0.040));
    const Handle<YieldTermStructure> quoteForecast(curve(0.030, 0.035, 0.045));
    const Handle<YieldTermStructure> collateral(curve(0.028, 0.033, 0.042));
    const auto solved = curve(0.012, 0.030, 0.043);
    for (const Terms& t : quoteTerms()) {
        if (t.par)
            IborCoupon::Settings::instance().createAtParCoupons();
        else
            IborCoupon::Settings::instance().createIndexedCoupons();
        const auto helper = make(t, 0.0, baseForecast, quoteForecast, collateral);
        helper->setTermStructure(solved.get());
        out.addCase("quote/" + name(t), inputs(t), json{{"implied_quote", helper->impliedQuote()}});
    }
    IborCoupon::Settings::instance().createAtParCoupons();

    // curves bootstrapped on helpers of increasing tenor
    for (const std::string kind : {"const_basis", "mtm_basis", "fixed_float"})
        for (bool overnight : {false, true}) {
            if (kind == "fixed_float" && overnight)
                continue; // same code, but one coupon per day
            Terms t;
            t.kind = kind;
            t.overnight = overnight;
            t.lag = 2;
            t.collateralOnBase = kind == "fixed_float";
            if (overnight) {
                t.frequency = Quarterly;
                t.par = false;
            }
            if (t.par)
                IborCoupon::Settings::instance().createAtParCoupons();
            else
                IborCoupon::Settings::instance().createIndexedCoupons();
            std::vector<ext::shared_ptr<RateHelper>> helpers;
            Real quote = kind == "fixed_float" ? 0.025 : -0.00145;
            for (Integer months : {12, 24, 60, 120, 240}) {
                t.months = months;
                helpers.push_back(make(t, quote, baseForecast, quoteForecast, collateral));
                quote += kind == "fixed_float" ? 0.002 : -0.0003;
            }
            const auto bootstrapped =
                ext::make_shared<PiecewiseYieldCurve<Discount, LogLinear>>(today, helpers, dc);
            json points = json::array();
            for (const auto& helper : helpers)
                points.push_back(json{{"date", helper->pillarDate().serialNumber()},
                                      {"discount", bootstrapped->discount(helper->pillarDate())},
                                      {"maturity_discount", bootstrapped->discount(helper->maturityDate())}});
            out.addCase("curve/" + name(t), inputs(t), json{{"points", points}});
        }
    IborCoupon::Settings::instance().createAtParCoupons();

    // the helper observes its collateral handle and the evaluation date
    for (const std::string kind : {"const_basis", "mtm_basis", "fixed_float"}) {
        Terms t;
        t.kind = kind;
        RelinkableHandle<YieldTermStructure> relinkable;
        const auto helper = make(t, 0.0, baseForecast, quoteForecast, relinkable);
        Flag flag;
        flag.registerWith(helper);
        const std::string before = dates(helper);
        relinkable.linkTo(*collateral);
        const bool linked = flag.up;
        helper->setTermStructure(solved.get());
        const Real first = helper->impliedQuote();
        flag.up = false;
        relinkable.linkTo(*baseForecast);
        const bool relinked = flag.up;
        const Real second = helper->impliedQuote();
        Settings::instance().evaluationDate() = today + 40;
        const std::string after = dates(helper);
        Settings::instance().evaluationDate() = today;
        out.addCase("observed/" + name(t), inputs(t),
                    json{{"dates", before},
                         {"notified_when_linked", linked},
                         {"notified_when_relinked", relinked},
                         {"first_quote", first},
                         {"second_quote", second},
                         {"dates_40_days_later", after}});
    }

    // rejected inputs
    const auto message = [&](const Terms& t, bool withCurve, bool withCollateral) -> std::string {
        try {
            const auto helper = make(t, 0.0, baseForecast, quoteForecast,
                                     withCollateral ? collateral : Handle<YieldTermStructure>());
            if (withCurve)
                helper->setTermStructure(solved.get());
            helper->impliedQuote();
        } catch (std::exception& e) {
            return e.what();
        }
        return "";
    };
    for (const std::string kind : {"const_basis", "mtm_basis", "fixed_float"}) {
        Terms t;
        t.kind = kind;
        out.addCase("error/no_curve/" + name(t), inputs(t),
                    json{{"with_curve", false}, {"with_collateral", true}, {"message", message(t, false, true)}});
        out.addCase("error/no_collateral/" + name(t), inputs(t),
                    json{{"with_curve", true}, {"with_collateral", false}, {"message", message(t, true, false)}});
        t.months = 1;
        out.addCase("error/tenor/" + name(t), inputs(t),
                    json{{"with_curve", true}, {"with_collateral", true}, {"message", message(t, true, true)}});
        t.months = 63;
        t.overnight = true;
        out.addCase("error/overnight/" + name(t), inputs(t),
                    json{{"with_curve", true}, {"with_collateral", true}, {"message", message(t, true, true)}});
        if (kind == "fixed_float")
            continue;
        t.quoteFrequency = Quarterly;
        out.addCase("error/overnight/" + name(t), inputs(t),
                    json{{"with_curve", true}, {"with_collateral", true}, {"message", message(t, true, true)}});
    }
    out.write();
    return 0;
}
