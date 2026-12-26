// migration-harness/cpp/probes/java/termstructures/moving_structures_probe.cpp
// Term structures that start a number of settlement days after the evaluation date, and structures that ask
// another one for their reference date, settlement days and conventions.

#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/inflation/seasonality.hpp>
#include <ql/termstructures/volatility/equityfx/localconstantvol.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/volatility/optionlet/spreadedoptionletvol.hpp>
#include <ql/termstructures/yield/zeroyieldstructure.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include <cmath>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const Date first(17, September, 2015);  // a Thursday
    const Date second(25, September, 2015);

    template <class F>
    json at(const Date& today, const F& f) {
        Settings::instance().evaluationDate() = today;
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    template <class T>
    json place(const T& ts) {
        json result = {{"reference date", ts.referenceDate().serialNumber()}, {"calendar", ts.calendar().empty() ? "" : ts.calendar().name()},
                       {"day counter", ts.dayCounter().name()}, {"max time", ts.maxTime()}};
        try {
            result["settlement days"] = ts.settlementDays();
        } catch (const std::exception& e) {
            result["settlement days"] = e.what();
        }
        return result;
    }

    //! rates that rise with the time
    class RisingZeroYield : public ZeroYieldStructure {
      public:
        RisingZeroYield(Natural days, const std::vector<Handle<Quote>>& jumps, const std::vector<Date>& dates)
        : ZeroYieldStructure(days, TARGET(), Actual360(), jumps, dates) {}
        Date maxDate() const override { return Date(17, September, 2025); }
      protected:
        Rate zeroYieldImpl(Time t) const override { return 0.02 + 0.001 * t; }
    };

    //! a local volatility that depends on the time and the level
    class SlopingLocalVol : public LocalVolTermStructure {
      public:
        explicit SlopingLocalVol(Natural days) : LocalVolTermStructure(days, TARGET(), ModifiedFollowing, Actual365Fixed()) {}
        Date maxDate() const override { return Date(17, September, 2025); }
        Real minStrike() const override { return 0.0; }
        Real maxStrike() const override { return 1000.0; }
      protected:
        Volatility localVolImpl(Time t, Real level) const override { return 0.2 + 0.01 * t - 0.0001 * level; }
    };
}

int main() {
    ReferenceWriter out("termstructures/moving_structures", QL_VERSION, "moving_structures_probe");
    const Date day(20, March, 2018);

    Settings::instance().evaluationDate() = first;
    const auto vol = ext::make_shared<SimpleQuote>(0.25);
    const LocalConstantVol constantRate(2, TARGET(), 0.2, Actual365Fixed());
    const LocalConstantVol constantQuote(3, TARGET(), Handle<Quote>(vol), Actual360());
    const LocalConstantVol fixedDate(first, 0.2, Actual360());
    const SlopingLocalVol sloping(2);
    const RisingZeroYield rising(2, {}, {});
    const RisingZeroYield jumping(2, {Handle<Quote>(ext::make_shared<SimpleQuote>(0.99))}, {Date(31, December, 2015)});
    const FlatHazardRate hazard(2, TARGET(), 0.02, Actual365Fixed());
    for (const Date& today : {first, second}) {
        const json inputs = {{"today", today.serialNumber()}, {"day", day.serialNumber()}};
        for (const auto* v : {&constantRate, &constantQuote, &fixedDate})
            out.addCase(v == &constantRate ? "LocalConstantVol, rate" : v == &constantQuote ? "LocalConstantVol, quote" : "LocalConstantVol, date",
                        inputs, at(today, [&] {
                            json result = place(*v);
                            result["value"] = v->localVol(day, 100.0);
                            return result;
                        }));
        out.addCase("LocalVolTermStructure", inputs, at(today, [&] {
                        json result = place(sloping);
                        result["value"] = sloping.localVol(day, 100.0);
                        result["option date"] = sloping.optionDateFromTenor(1 * Months).serialNumber();
                        return result;
                    }));
        out.addCase("ZeroYieldStructure", inputs, at(today, [&] {
                        json result = place(rising);
                        result["value"] = rising.discount(day);
                        result["zero rate"] = rising.zeroRate(day, Actual360(), Continuous).rate();
                        return result;
                    }));
        out.addCase("ZeroYieldStructure with a jump", inputs, at(today, [&] {
                        json result = place(jumping);
                        result["value"] = jumping.discount(day);
                        return result;
                    }));
        out.addCase("FlatHazardRate", inputs, at(today, [&] {
                        json result = place(hazard);
                        result["value"] = hazard.survivalProbability(day);
                        return result;
                    }));
    }

    Settings::instance().evaluationDate() = first;
    const Handle<Quote> spread(ext::make_shared<SimpleQuote>(0.01));
    const auto spreaded = [&](const ext::shared_ptr<OptionletVolatilityStructure>& base) {
        const SpreadedOptionletVolatility v(Handle<OptionletVolatilityStructure>(base), spread);
        json result = place(v);
        result["convention"] = int(v.businessDayConvention());
        result["value"] = v.volatility(day, 0.03);
        return result;
    };
    out.addCase("SpreadedOptionletVolatility", {{"settlement days", 2}},
                spreaded(ext::make_shared<ConstantOptionletVolatility>(2, TARGET(), ModifiedFollowing, 0.2, Actual360())));
    out.addCase("SpreadedOptionletVolatility", {{"settlement days", nullptr}},
                spreaded(ext::make_shared<ConstantOptionletVolatility>(first, TARGET(), Preceding, 0.2, Actual365Fixed())));

    const Date base(31, January, 2010);
    std::vector<Rate> monthly(12);
    for (Size i = 0; i < monthly.size(); ++i)
        monthly[i] = 1.0 + 0.01 * std::sin(1.0 + i);
    const auto factors = [](const MultiplicativePriceSeasonality& s) {
        json result = {{"base date", s.seasonalityBaseDate().serialNumber()}, {"frequency", int(s.frequency())},
                       {"factors", s.seasonalityFactors()}};
        for (const Date& d : {Date(15, April, 2010), Date(1, December, 2012), Date(20, June, 2008)})
            result["at"].push_back(s.seasonalityFactor(d));
        return result;
    };
    MultiplicativePriceSeasonality seasonality;
    seasonality.set(base, Monthly, monthly);
    out.addCase("seasonality, monthly", {{"base date", base.serialNumber()}, {"frequency", int(Monthly)}, {"factors", monthly}},
                factors(seasonality));
    const std::vector<Rate> quarterly = {1.01, 0.98, 1.02, 0.99};
    seasonality.set(Date(1, June, 2011), Quarterly, quarterly);
    out.addCase("seasonality, set again",
                {{"base date", Date(1, June, 2011).serialNumber()}, {"frequency", int(Quarterly)}, {"factors", quarterly}},
                factors(seasonality));
    try {
        seasonality.set(base, Monthly, quarterly);
        out.addCase("seasonality, wrong number", json::object(), "no error");
    } catch (const std::exception& e) {
        out.addCase("seasonality, wrong number", {{"base date", base.serialNumber()}, {"frequency", int(Monthly)}, {"factors", quarterly}}, e.what());
    }
    out.write();
    return 0;
}
