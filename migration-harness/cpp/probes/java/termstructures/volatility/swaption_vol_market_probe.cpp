// migration-harness/cpp/probes/termstructures/volatility/swaption_vol_market_probe.cpp
// Swaption volatilities that follow their quotes and the evaluation date, and what they refuse.

#include <ql/version.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/interpolatedsmilesection.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/termstructures/volatility/swaption/interpolatedswaptionvolatilitycube.hpp>
#include <ql/termstructures/volatility/swaption/swaptionvolmatrix.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    typedef std::vector<std::vector<Handle<Quote>>> Quotes;

    struct Flag : Observer {
        void update() override { up = true; }
        bool up = false;
    };

    struct Smile : SmileSection {
        Smile(Real atm, VolatilityType type, Real shift)
        : SmileSection(2.0, Actual365Fixed(), type, shift), atm_(atm) {}
        Real minStrike() const override { return -1.0; }
        Real maxStrike() const override { return 1.0; }
        Real atmLevel() const override { return atm_; }
        Volatility volatilityImpl(Rate k) const override {
            QL_REQUIRE(k > -shift(), "no volatility here");
            return volatilityType() == Normal ? 0.006 + 0.05 * k * k : 0.2 + k * k;
        }
        Real atm_;
    };
}

int main() {
    ReferenceWriter out("termstructures/volatility/swaption_vol_market", QL_VERSION, "swaption_vol_market_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;
    const std::vector<Period> options = {1 * Years, 3 * Years, 5 * Years}, swaps = {1 * Years, 5 * Years, 10 * Years};
    std::vector<ext::shared_ptr<SimpleQuote>> all;
    const auto quotes = [&](Size rows, Size columns, Real level, Real step) {
        Quotes q(rows);
        for (Size i = 0; i < rows; ++i)
            for (Size j = 0; j < columns; ++j) {
                all.push_back(ext::make_shared<SimpleQuote>(level + step * i * i - 0.01 * j));
                q[i].emplace_back(all.back());
            }
        return q;
    };
    const auto numbers = [](Size rows, Size columns, Real level) {
        Matrix m(rows, columns);
        for (Size i = 0; i < rows; ++i)
            for (Size j = 0; j < columns; ++j)
                m[i][j] = level + 0.01 * i * i - 0.004 * j;
        return m;
    };
    const auto look = [&](const std::string& name, const SwaptionVolatilityStructure& v) {
        json e = json::object();
        e["max_date"] = v.maxDate().serialNumber();
        json vols = json::array();
        for (const Time t : {0.7, 1.4, 4.2, 6.0})
            for (const Time l : {0.5, 3.0, 12.0})
                vols.push_back({v.volatility(t, l, 0.03, true), v.shift(t, l, true)});
        e["vols"] = vols;
        out.addCase("look: " + name, json::object(), e);
    };
    const auto matrix = [&](const std::string& name, const SwaptionVolatilityMatrix& v) {
        look(name, v);
        json e = json::object();
        for (const Date& d : v.optionDates())
            e["dates"].push_back(d.serialNumber());
        e["times"] = v.optionTimes();
        for (const Time t : {0.0, 0.9, 1.7, 4.99, 7.0}) {
            try {
                e["date from time"].push_back(v.optionDateFromTime(t).serialNumber());
            } catch (const Error& error) {
                e["date from time"].push_back(error.what());
            }
        }
        for (const auto& p : {v.locate(1.4, 6.0), v.locate(0.2, 0.5), v.locate(9.0, 20.0), v.locate(today + 4 * Years, 7 * Years)})
            e["locate"].push_back({p.first, p.second});
        const auto smile = v.smileSection(2.2, 3.0);
        e["smile"] = {smile->volatility(0.02), smile->shift(), smile->exerciseTime()};
        out.addCase("matrix: " + name, json::object(), e);
    };

    {
        const std::vector<std::vector<Real>> shifts(3, std::vector<Real>{0.01, 0.02, 0.04});
        const SwaptionVolatilityMatrix fixed(today, TARGET(), Following, options, swaps, quotes(3, 3, 0.3, 0.02), dc);
        const Size first = all.size();
        const SwaptionVolatilityMatrix moving(TARGET(), Following, options, swaps, quotes(3, 3, 0.25, 0.015), dc, false,
                                              ShiftedLognormal, shifts);
        const SwaptionVolatilityMatrix flat(TARGET(), Following, options, swaps, quotes(3, 3, 0.25, 0.015), dc, true,
                                            ShiftedLognormal, shifts);
        const SwaptionVolatilityMatrix normal(TARGET(), Following, options, swaps, numbers(3, 3, 0.01), dc, false,
                                              Normal);
        const SwaptionVolatilityMatrix dates(today, TARGET(), Following,
                                             std::vector<Date>{today + 200, today + 700, today + 2000}, swaps,
                                             numbers(3, 3, 0.2), dc);
        matrix("fixed", fixed);
        matrix("moving", moving);
        matrix("flat", flat);
        matrix("normal", normal);
        matrix("dates", dates);
        all[4]->setValue(0.5);
        all[first + 4]->setValue(0.4);
        matrix("fixed with another quote", fixed);
        matrix("moving with another quote", moving);
        Settings::instance().evaluationDate() = Date(4, January, 2016);
        matrix("fixed later", fixed);
        matrix("moving later", moving);
        matrix("flat later", flat);
        Settings::instance().evaluationDate() = today;
    }

    // a cube of moving pillars
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, dc));
    const auto longIndex = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve),
               shortIndex = ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, curve);
    const std::vector<Spread> spreads = {-0.01, 0.0, 0.01};
    const auto surface = [&] {
        return Handle<SwaptionVolatilityStructure>(ext::make_shared<SwaptionVolatilityMatrix>(
            TARGET(), Following, options, swaps, numbers(3, 3, 0.2), dc, false, ShiftedLognormal, numbers(3, 3, 0.03)));
    };
    {
        const Size first = all.size();
        const InterpolatedSwaptionVolatilityCube cube(surface(), options, swaps, spreads, quotes(9, 3, 0.03, 0.0005),
                                                      longIndex, shortIndex, false);
        const auto show = [&](const std::string& name) {
            look(name, cube);
            json e = json::array();
            for (const Date& d : {Date(5, April, 2017), Date(17, June, 2019)})
                for (const Period& p : {18 * Months, 7 * Years}) {
                    const auto s = cube.smileSection(d, p);
                    e.push_back({s->atmLevel(), s->exerciseTime(), s->minStrike(), s->maxStrike(), s->shift(),
                                 s->volatility(0.015), s->volatility(0.034), s->volatility(0.06)});
                }
            out.addCase("smiles: " + name, json::object(), e);
        };
        show("cube");
        all[first + 7]->setValue(0.2);
        show("cube with another quote");
        Settings::instance().evaluationDate() = Date(4, January, 2016);
        show("cube later");
        Settings::instance().evaluationDate() = today;
    }

    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        std::string message = "none";
        try {
            f();
        } catch (const Error& e) {
            message = e.what();
        }
        out.addCase("refused: " + name, json::object(), message);
    };
    const auto build = [&](const std::vector<Period>& o, const std::vector<Period>& s, const Matrix& v,
                           const Matrix& sh = Matrix()) {
        SwaptionVolatilityMatrix(today, TARGET(), Following, o, s, v, dc, false, ShiftedLognormal, sh);
    };
    const std::vector<Period> two = {1 * Years, 2 * Years};
    refused("option tenor of no length", [&] { build({0 * Days, 1 * Years}, two, numbers(2, 2, 0.2)); });
    refused("option tenors that decrease", [&] { build({2 * Years, 1 * Years}, two, numbers(2, 2, 0.2)); });
    refused("swap tenor below zero", [&] { build(two, {-1 * Years, 1 * Years}, numbers(2, 2, 0.2)); });
    refused("swap tenors that do not increase", [&] { build(two, {1 * Years, 12 * Months}, numbers(2, 2, 0.2)); });
    refused("swap tenor in weeks", [&] { build(two, {6 * Weeks, 1 * Years}, numbers(2, 2, 0.2)); });
    refused("rows of the volatilities", [&] { build(two, two, numbers(3, 2, 0.2)); });
    refused("columns of the volatilities", [&] { build(two, two, numbers(2, 3, 0.2)); });
    refused("rows of the shifts", [&] { build(two, two, numbers(2, 2, 0.2), numbers(3, 2, 0.2)); });
    refused("columns of the shifts", [&] { build(two, two, numbers(2, 2, 0.2), numbers(2, 1, 0.2)); });
    refused("one option tenor", [&] { build({1 * Years}, two, numbers(1, 2, 0.2)); });
    refused("one swap tenor", [&] { build(two, {1 * Years}, numbers(2, 1, 0.2)); });
    const auto dated = [&](const std::vector<Date>& d) {
        SwaptionVolatilityMatrix(today, TARGET(), Following, d, two, numbers(2, 2, 0.2), dc);
    };
    refused("option date at the reference date", [&] { dated({today, today + 100}); });
    refused("option dates that decrease", [&] { dated({today + 100, today + 90}); });
    refused("option dates", [&] { dated({today + 100, today + 190}); });

    // smile sections
    const auto section = [](const std::vector<Rate>& strikes, const std::vector<Real>& deviations) {
        return InterpolatedSmileSection<Linear>(2.0, strikes, deviations, 0.03);
    };
    refused("strikes that decrease", [&] { section({0.02, 0.01}, {0.2, 0.3}); });
    refused("equal strikes", [&] { section({0.01, 0.02, 0.02}, {0.2, 0.3, 0.4}); });
    refused("one strike", [&] { section({0.01}, {0.2}); });
    {
        const auto s = section({0.01, 0.02, 0.02, 0.03}, {0.2, 0.3, 0.4, 0.5});
        json e = json::array();
        for (const Rate k : {0.005, 0.015, 0.02, 0.025, 0.04})
            e.push_back(s.volatility(k));
        out.addCase("equal strikes", json::object(), e);
    }
    refused("volatility of another type without level",
            [] { FlatSmileSection(2.0, 0.2, Actual365Fixed()).volatility(0.03, Normal, 0.0); });
    refused("option without level", [] { FlatSmileSection(2.0, 0.2, Actual365Fixed()).optionPrice(0.03); });
    refused("vega without level", [] { FlatSmileSection(2.0, 0.2, Actual365Fixed()).vega(0.03); });
    refused("vega of a normal smile", [] { Smile(0.03, Normal, 0.0).vega(0.03); });
    refused("smile in the past", [&] { FlatSmileSection(today - 1, 0.2, dc, today); });
    refused("smile at a time in the past", [&] { FlatSmileSection(-0.5, 0.2, dc); });
    {
        // a smile without a reference date follows the evaluation date, but does not tell its observers
        const auto moving = ext::make_shared<FlatSmileSection>(today + 365, 0.2, dc);
        const auto quote = ext::make_shared<SimpleQuote>(0.2);
        const auto quoted = ext::make_shared<InterpolatedSmileSection<Linear>>(
            today + 365, std::vector<Rate>{0.01, 0.02}, std::vector<Handle<Quote>>{Handle<Quote>(quote), Handle<Quote>(quote)},
            Handle<Quote>(quote));
        Flag flag, other;
        flag.registerWith(moving);
        other.registerWith(quoted);
        Settings::instance().evaluationDate() = Date(4, January, 2016);
        out.addCase("floating smile", json::object(),
                    {{"time", moving->exerciseTime()}, {"told", flag.up}, {"told by quoted", other.up}});
        Settings::instance().evaluationDate() = today;
    }
    for (const auto& [name, type, shift] :
         {std::make_tuple("lognormal", ShiftedLognormal, 0.0), std::make_tuple("shifted", ShiftedLognormal, 0.02),
          std::make_tuple("normal", Normal, 0.0)}) {
        const Smile s(0.03, type, shift);
        json e = json::object();
        for (const Rate k : {0.01, 0.028, 0.03, 0.05}) {
            json row = json::array();
            row.push_back(s.volatility(k, ShiftedLognormal, 0.0));
            row.push_back(s.volatility(k, ShiftedLognormal, 0.03));
            row.push_back(s.volatility(k, Normal, 0.0));
            row.push_back(s.volatility(k, Normal, 0.01));
            e["converted"].push_back(row);
        }
        e["at the shift"] = type == Normal ? 0.0 : s.optionPrice(-shift);
        out.addCase(std::string("smile: ") + name, json::object(), e);
    }
    out.write();
    return 0;
}
