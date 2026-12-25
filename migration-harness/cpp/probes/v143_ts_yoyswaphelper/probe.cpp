// migration-harness/cpp/probes/v143_ts_yoyswaphelper/probe.cpp
//
// Pins YearOnYearInflationSwapHelper: its dates, the swap it builds, the
// implied quote, and the curves that are bootstrapped from it.
//
// The implied quote is the fair rate of a real YearOnYearInflationSwap that
// is discounted on the nominal curve (inflationhelpers.cpp). It is an average
// of the year-on-year rates of all coupons, weighted with their discount
// factors, and not the rate of the curve at the last fixing; the two agree
// only on a flat curve. So
//   * "helpers" prices helpers on a given year-on-year curve that is not flat,
//     with ratio and quoted indexes, the interpolations, every pillar choice,
//     stubs, start dates in the past and in the future, and nominal curves
//     that change nothing but the weights;
//   * "evaluation_date" moves the evaluation date below a helper that starts
//     on it and one that has a start date of its own;
//   * "errors" are the calls that throw;
//   * "curves" are bootstrapped from the quotes of testYYTermStructure in
//     test-suite/inflation.cpp.
//
// The helper works on a clone of the index: the index that is passed in never
// gets to know the curve.
//
// Dates are serial numbers. Emits JSON on stdout; stored as
// references/v143/ts/yoyswaphelper.json.

#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/cashflows/yoyinflationcoupon.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/instruments/yearonyearinflationswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/inflation/inflationhelpers.hpp>
#include <ql/termstructures/inflation/interpolatedyoyinflationcurve.hpp>
#include <ql/termstructures/inflation/piecewiseyoyinflationcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <ql/time/daycounters/thirty360.hpp>

using namespace QuantLib;

namespace {

const Date kToday(13, August, 2007);
const Date kBase(1, July, 2007);

struct Setup {
    std::string key;
    Date maturity;
    ext::shared_ptr<YoYInflationIndex> index;
    CPI::InterpolationType interpolation;
    Handle<YieldTermStructure> nominal;
    Date start = Date();
    DayCounter dayCounter = Thirty360(Thirty360::BondBasis);
    Pillar::Choice pillar = Pillar::LastRelevantDate;
    Date customPillar = Date();
    Period lag = 2 * Months;
};

ext::shared_ptr<YearOnYearInflationSwapHelper> make(const Setup& s, Rate quote = 0.03) {
    const Handle<Quote> q(ext::make_shared<SimpleQuote>(quote));
    if (s.start == Date())
        return ext::make_shared<YearOnYearInflationSwapHelper>(
            q, s.lag, s.maturity, UnitedKingdom(), ModifiedFollowing, s.dayCounter, s.index,
            s.interpolation, s.nominal, s.pillar, s.customPillar);
    return ext::make_shared<YearOnYearInflationSwapHelper>(
        q, s.lag, s.start, s.maturity, UnitedKingdom(), ModifiedFollowing, s.dayCounter, s.index,
        s.interpolation, s.nominal, s.pillar, s.customPillar);
}

void field(const std::string& name, const Date& d) {
    std::cout << "\"" << name << "\": " << d.serialNumber() << ", ";
}

void field(const std::string& name, Real x) {
    std::cout << "\"" << name << "\": " << x << ", ";
}

void emitHelper(const ext::shared_ptr<YearOnYearInflationSwapHelper>& h) {
    field("earliest_date", h->earliestDate());
    field("latest_date", h->latestDate());
    field("latest_relevant_date", h->latestRelevantDate());
    field("maturity_date", h->maturityDate());
    field("pillar_date", h->pillarDate());
    std::cout << "\n     ";
    field("implied_quote", h->impliedQuote());
    const auto swap = h->swap();
    field("swap_npv", swap->NPV());
    field("fixed_leg_bps", swap->legBPS(0));
    field("yoy_leg_bps", swap->legBPS(1));
    field("yoy_leg_npv", swap->yoyLegNPV());
    std::cout << "\n     \"fixed_leg\": [";
    for (Size i = 0; i < swap->fixedLeg().size(); ++i) {
        const auto c = ext::dynamic_pointer_cast<Coupon>(swap->fixedLeg()[i]);
        std::cout << (i ? ", [" : "[") << c->date().serialNumber() << ", "
                  << c->accrualStartDate().serialNumber() << ", "
                  << c->accrualEndDate().serialNumber() << ", " << c->accrualPeriod() << "]";
    }
    std::cout << "],\n     \"yoy_leg\": [";
    for (Size i = 0; i < swap->yoyLeg().size(); ++i) {
        const auto c = ext::dynamic_pointer_cast<YoYInflationCoupon>(swap->yoyLeg()[i]);
        std::cout << (i ? ", [" : "[") << c->date().serialNumber() << ", "
                  << c->accrualStartDate().serialNumber() << ", "
                  << c->accrualEndDate().serialNumber() << ", " << c->accrualPeriod() << ", "
                  << c->fixingDate().serialNumber() << ", " << c->rate() << "]";
    }
    std::cout << "]";
}

std::string failure(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return "\"" + std::string(e.what()) + "\"";
    }
    return "null";
}

template <class T, class F>
void list(const std::string& key, const std::vector<T>& values, const F& f) {
    std::cout << "\"" << key << "\": [";
    for (Size i = 0; i < values.size(); ++i)
        std::cout << (i ? ", " : "") << f(values[i]);
    std::cout << "]";
}

} // namespace

int main() {
    Settings::instance().evaluationDate() = kToday;
    const auto serial = [](const Date& d) { return d.serialNumber(); };
    const auto number = [](Real x) { return x; };
    std::cout << std::setprecision(17) << "{\n";

    // January 2005 to July 2007, from test-suite/inflation.cpp
    const std::vector<Real> levels = {
        189.9, 189.9, 189.6, 190.5, 191.6, 192.0, 192.2, 192.2, 192.6, 193.1, 193.3,
        193.6, 194.1, 193.4, 194.2, 195.0, 196.5, 197.7, 198.5, 198.5, 199.2, 200.1,
        200.4, 201.1, 202.7, 201.6, 203.1, 204.4, 205.4, 206.2, 207.3};
    auto rpi = ext::make_shared<UKRPI>();
    auto quoted = ext::make_shared<YYUKRPI>();
    std::vector<Real> rates;
    for (Size i = 0; i < levels.size(); ++i) {
        const Date d = Date(1, January, 2005) + Period(Integer(i), Months);
        rates.push_back(0.03 + 0.0004 * Real(i % 7));
        rpi->addFixing(d, levels[i]);
        quoted->addFixing(d, rates.back());
    }
    auto ratio = ext::make_shared<YoYInflationIndex>(rpi);
    std::cout << "  ";
    list("fixing_levels", levels, number);
    std::cout << ",\n  ";
    list("fixing_rates", rates, number);

    const std::vector<Date> nominalDates = {kToday, Date(13, August, 2008), Date(13, August, 2012),
                                            Date(13, August, 2017), Date(13, August, 2047)};
    const std::vector<Rate> nominalRates = {0.0575, 0.0615, 0.0568, 0.0541, 0.0455};
    Handle<YieldTermStructure> nominal(
        ext::make_shared<ZeroCurve>(nominalDates, nominalRates, Actual365Fixed()));
    std::cout << ",\n  ";
    list("nominal_dates", nominalDates, serial);
    std::cout << ",\n  ";
    list("nominal_rates", nominalRates, number);
    auto flat = [](Rate r) {
        return Handle<YieldTermStructure>(
            ext::make_shared<FlatForward>(kToday, r, Actual365Fixed()));
    };

    const std::vector<Date> curveDates = {kBase, Date(1, July, 2008), Date(1, July, 2010),
                                          Date(1, July, 2017), Date(1, January, 2040)};
    const std::vector<Rate> curveRates = {0.045, 0.032, 0.024, 0.029, 0.034};
    auto curve = ext::make_shared<InterpolatedYoYInflationCurve<Linear>>(
        kToday, curveDates, curveRates, Monthly, Thirty360(Thirty360::BondBasis));
    std::cout << ",\n  ";
    list("curve_dates", curveDates, serial);
    std::cout << ",\n  ";
    list("curve_rates", curveRates, number);

    const Date y5(13, August, 2012), y10(13, August, 2017);
    std::vector<Setup> setups = {
        {"ratio_1y", Date(13, August, 2008), ratio, CPI::Flat, nominal},
        {"ratio_5y", y5, ratio, CPI::Flat, nominal},
        {"ratio_9y_saturday", Date(13, August, 2016), ratio, CPI::Flat, nominal},
        {"ratio_5y_linear", y5, ratio, CPI::Linear, nominal},
        {"quoted_5y", y5, quoted, CPI::Flat, nominal},
        {"quoted_30y_linear", Date(13, August, 2037), quoted, CPI::Linear, nominal},
        {"nominal_0", y10, ratio, CPI::Flat, flat(0.0)},
        {"nominal_10", y10, ratio, CPI::Flat, flat(0.10)},
        {"stub", Date(13, February, 2011), ratio, CPI::Flat, nominal},
        {"stub_isma", Date(13, February, 2011), ratio, CPI::Flat, nominal, Date(),
         ActualActual(ActualActual::ISMA)},
        {"forward_start", Date(13, November, 2012), ratio, CPI::Flat, nominal,
         Date(13, November, 2007)},
        {"past_start", Date(1, September, 2009), ratio, CPI::Flat, nominal,
         Date(1, September, 2006)},
        {"past_start_quoted_linear", Date(20, August, 2009), quoted, CPI::Linear, nominal,
         Date(20, August, 2006)}};
    QL_DEPRECATED_DISABLE_WARNING
    setups.push_back({"as_index", y5, ratio, CPI::AsIndex, nominal});
    QL_DEPRECATED_ENABLE_WARNING
    const DayCounter dc = Thirty360(Thirty360::BondBasis);
    // the 13th is in the first half of the month and the 25th in the second
    const Date late(25, August, 2012);
    setups.push_back({"linear_late", late, ratio, CPI::Linear, nominal});
    setups.push_back({"linear_late_start_early", late, ratio, CPI::Linear, nominal,
                      Date(13, August, 2007)});
    setups.push_back({"linear_early_start_late", y5, ratio, CPI::Linear, nominal,
                      Date(25, August, 2007)});
    setups.push_back({"linear_maturity_pillar", y5, ratio, CPI::Linear, nominal, Date(), dc,
                      Pillar::MaturityDate});
    setups.push_back({"linear_custom_pillar", y5, ratio, CPI::Linear, nominal, Date(), dc,
                      Pillar::CustomDate, Date(20, June, 2012)});
    setups.push_back({"flat_custom_pillar_ignored", y5, ratio, CPI::Flat, nominal, Date(), dc,
                      Pillar::CustomDate, Date(20, June, 2002)});

    std::cout << ",\n  \"helpers\": {";
    for (Size i = 0; i < setups.size(); ++i) {
        const auto h = make(setups[i]);
        h->setTermStructure(curve.get());
        std::cout << (i ? "," : "") << "\n    \"" << setups[i].key << "\": {";
        emitHelper(h);
        std::cout << "}";
    }
    std::cout << "\n  }";

    std::cout << ",\n  \"evaluation_date\": {";
    {
        const auto relative = make({"", y5, ratio, CPI::Flat, nominal});
        const auto fixed =
            make({"", y5, ratio, CPI::Flat, nominal, Date(13, August, 2007)});
        relative->setTermStructure(curve.get());
        fixed->setTermStructure(curve.get());
        bool first = true;
        for (const Date& today : {kToday, Date(17, September, 2007)}) {
            Settings::instance().evaluationDate() = today;
            for (const auto& h : {relative, fixed}) {
                std::cout << (first ? "" : ",") << "\n    \""
                          << (h == relative ? "relative" : "fixed") << "_" << today.serialNumber()
                          << "\": {";
                emitHelper(h);
                std::cout << "}";
                first = false;
            }
        }
        Settings::instance().evaluationDate() = kToday;
    }
    std::cout << "\n  }";

    std::cout << ",\n  \"errors\": {";
    std::cout << "\n    \"custom_pillar_too_early\": " << failure([&] {
        make({"", y5, ratio, CPI::Linear, nominal, Date(), dc, Pillar::CustomDate,
              Date(31, May, 2012)});
    });
    std::cout << ",\n    \"custom_pillar_too_late\": " << failure([&] {
        make({"", y5, ratio, CPI::Linear, nominal, Date(), dc, Pillar::CustomDate,
              Date(2, July, 2012)});
    });
    std::cout << ",\n    \"lag_too_short\": " << failure([&] {
        make({"", y5, ratio, CPI::Linear, nominal, Date(), dc, Pillar::LastRelevantDate, Date(),
              1 * Months});
    });
    std::cout << ",\n    \"lag_short_but_flat\": " << failure([&] {
        make({"", y5, ratio, CPI::Flat, nominal, Date(), dc, Pillar::LastRelevantDate, Date(),
              1 * Months});
    });
    std::cout << ",\n    \"no_curve\": "
              << failure([&] { make({"", y5, ratio, CPI::Flat, nominal})->impliedQuote(); });
    std::cout << ",\n    \"null_curve\": " << failure([&] {
        make({"", y5, ratio, CPI::Flat, nominal})->setTermStructure(nullptr);
    });
    std::cout << ",\n    \"evaluation_date_after_maturity\": " << failure([&] {
        const auto h = make({"", y5, ratio, CPI::Flat, nominal});
        Settings::instance().evaluationDate() = Date(14, August, 2012);
    });
    Settings::instance().evaluationDate() = kToday;
    std::cout << "\n  }";

    const std::vector<std::pair<Date, Rate>> data = {
        {Date(13, August, 2008), 2.95},  {Date(13, August, 2009), 2.95},
        {Date(13, August, 2010), 2.93},  {Date(15, August, 2011), 2.955},
        {Date(13, August, 2012), 2.945}, {Date(13, August, 2013), 2.985},
        {Date(13, August, 2014), 3.01},  {Date(13, August, 2015), 3.035},
        {Date(13, August, 2016), 3.055}, {Date(13, August, 2017), 3.075},
        {Date(13, August, 2019), 3.105}, {Date(15, August, 2022), 3.135},
        {Date(13, August, 2027), 3.155}, {Date(13, August, 2032), 3.145},
        {Date(13, August, 2037), 3.145}};
    std::vector<Date> maturities;
    std::vector<Rate> quotes;
    for (const auto& d : data) {
        maturities.push_back(d.first);
        quotes.push_back(d.second / 100.0);
    }
    std::cout << ",\n  ";
    list("maturities", maturities, serial);
    std::cout << ",\n  ";
    list("quotes", quotes, number);
    const std::vector<Date> readDates = {Date(1, July, 2007), Date(20, March, 2008),
                                         Date(5, December, 2010), Date(1, June, 2018),
                                         Date(30, May, 2036)};
    std::cout << ",\n  ";
    list("read_dates", readDates, serial);

    std::cout << ",\n  \"curves\": {";
    const std::vector<Setup> bootstraps = {{"ratio_flat", Date(), ratio, CPI::Flat, nominal},
                                           {"ratio_linear", Date(), ratio, CPI::Linear, nominal},
                                           {"quoted_flat", Date(), quoted, CPI::Flat, nominal},
                                           {"nominal_0", Date(), ratio, CPI::Flat, flat(0.0)},
                                           {"nominal_10", Date(), ratio, CPI::Flat, flat(0.10)}};
    for (Size k = 0; k < bootstraps.size(); ++k) {
        std::vector<ext::shared_ptr<BootstrapHelper<YoYInflationTermStructure>>> helpers;
        for (Size i = 0; i < maturities.size(); ++i) {
            Setup s = bootstraps[k];
            s.maturity = maturities[i];
            helpers.push_back(make(s, quotes[i]));
        }
        PiecewiseYoYInflationCurve<Linear> c(kToday, kBase, quotes[0], Monthly, dc, helpers);
        std::cout << (k ? "," : "") << "\n    \"" << bootstraps[k].key << "\": {";
        list("dates", c.dates(), serial);
        std::cout << ",\n     ";
        list("data", c.data(), number);
        std::cout << ",\n     ";
        list("yoy_rates", readDates, [&](const Date& d) { return c.yoyRate(d); });
        std::cout << ",\n     ";
        list("implied_quotes", helpers, [](const auto& h) { return h->impliedQuote(); });
        std::cout << ", \"max_date\": " << c.maxDate().serialNumber() << "}";
    }
    std::cout << "\n  }\n}\n";
    return 0;
}
