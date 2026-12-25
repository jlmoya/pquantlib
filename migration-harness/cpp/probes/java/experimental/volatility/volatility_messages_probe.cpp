// migration-harness/cpp/probes/java/experimental/volatility/volatility_messages_probe.cpp
// What the volatility curves, surfaces and smile sections refuse, and results at the border of what they accept.

#include <ql/version.hpp>
#include <ql/experimental/math/gaussiannoncentralchisquaredpolynomial.hpp>
#include <ql/experimental/mcbasket/pathpayoff.hpp>
#include <ql/experimental/shortrate/generalizedhullwhite.hpp>
#include <ql/experimental/volatility/abcdatmvolcurve.hpp>
#include <ql/experimental/volatility/equityfxvolsurface.hpp>
#include <ql/experimental/volatility/extendedblackvariancesurface.hpp>
#include <ql/experimental/volatility/noarbsabrsmilesection.hpp>
#include <ql/experimental/volatility/sabrvolsurface.hpp>
#include <ql/experimental/volatility/svismilesection.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json outcome(const std::function<json()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    const Date today(16, September, 2015);
    const DayCounter act365 = Actual365Fixed();

    std::vector<Handle<Quote>> quotes(Size n, Real value = 0.2) {
        std::vector<Handle<Quote>> q;
        for (Size i = 0; i < n; ++i)
            q.emplace_back(ext::make_shared<SimpleQuote>(value));
        return q;
    }

    class AtmCurve : public BlackAtmVolCurve {
      public:
        AtmCurve() : BlackAtmVolCurve(today, TARGET(), Following, act365) {}
        Date maxDate() const override { return Date::maxDate(); }
        Real minStrike() const override { return 0.0; }
        Real maxStrike() const override { return 1.0; }

      protected:
        Real atmVarianceImpl(Time t) const override { return 0.04 * t; }
        Volatility atmVolImpl(Time) const override { return 0.2; }
    };

    template <class Base>
    class Surface : public Base {
      public:
        Surface() : Base(today, TARGET(), Following, act365) {}
        Date maxDate() const override { return Date::maxDate(); }
        Real minStrike() const override { return 0.0; }
        Real maxStrike() const override { return 1.0; }

      protected:
        ext::shared_ptr<SmileSection> smileSectionImpl(Time t) const override {
            return ext::make_shared<FlatSmileSection>(t, 0.2, act365, 0.03);
        }
    };

    class NoPayoff : public PathPayoff {
      public:
        std::string name() const override { return "none"; }
        std::string description() const override { return "none"; }
        void value(const Matrix&, const std::vector<Handle<YieldTermStructure>>&, Array&, Array&, std::vector<Array>&) const override {}
        Size basisSystemDimension() const override { return 0; }
    };

    class NoVisitor : public AcyclicVisitor {};

    ext::shared_ptr<AbcdAtmVolCurve> abcd(const std::vector<Period>& tenors, Size n, const std::vector<bool>& flags = std::vector<bool>(1, true)) {
        return ext::make_shared<AbcdAtmVolCurve>(0, TARGET(), tenors, quotes(n), flags);
    }

    ext::shared_ptr<SabrVolSurface> sabr(const std::vector<Spread>& spreads, const std::vector<Size>& columns) {
        std::vector<std::vector<Handle<Quote>>> rows;
        for (Size n : columns)
            rows.push_back(quotes(n, 0.01));
        return ext::make_shared<SabrVolSurface>(ext::make_shared<Euribor6M>(), Handle<BlackAtmVolCurve>(ext::make_shared<AtmCurve>()),
                                                std::vector<Period>{1 * Years, 2 * Years}, spreads, rows);
    }

    json vols(const SmileSection& s) {
        json v = json::array();
        for (Rate k : {-0.01, 0.0, 0.01, 0.03, 0.05})
            v.push_back(outcome([&]() -> json { return s.volatility(k); }));
        return v;
    }
}

int main() {
    Settings::instance().evaluationDate() = today;
    ReferenceWriter out("experimental/volatility", QL_VERSION, "volatility_messages_probe");

    const auto noArb = [](Rate forward, const std::vector<Real>& p, Real shift = 0.0) {
        return outcome([&]() -> json { return vols(NoArbSabrSmileSection(1.0, forward, p, shift)); });
    };
    out.addCase("no-arbitrage SABR section", json::object(),
                {{"no parameter", noArb(0.03, {})},
                 {"three parameters", noArb(0.03, {0.025, 0.5, 0.3})},
                 {"three parameters and a negative forward", noArb(-0.03, {0.025, 0.5, 0.3})},
                 {"four parameters", noArb(0.03, {0.025, 0.5, 0.3, 0.1})},
                 {"five parameters", noArb(0.03, {0.025, 0.5, 0.3, 0.1, 7.0})},
                 {"a negative forward", noArb(-0.03, {0.025, 0.5, 0.3, 0.1})},
                 {"a shift", noArb(0.03, {0.025, 0.5, 0.3, 0.1}, 0.01)}});

    // for strikes where the price has no lognormal volatility, that of the closed formula
    const auto closed = [](VolatilityType type) {
        const NoArbSabrSmileSection s(1.0, 0.03, {0.01, 0.5, 0.3, 0.1}, 0.0, type);
        json v = json::array();
        for (Rate k : {0.0, 1.0e-12, 1.0e-6, 1.0e-4, 0.02, 0.03, 0.05, 0.1, 0.3, 3.0})
            v.push_back(s.volatility(k));
        return v;
    };
    out.addCase("no-arbitrage SABR section at far strikes", json::object(),
                {{"lognormal", closed(ShiftedLognormal)}, {"normal", closed(Normal)}});

    const auto svi = [](Time t, Rate forward, const std::vector<Real>& p) {
        return outcome([&]() -> json { return vols(SviSmileSection(t, forward, p)); });
    };
    out.addCase("SVI section", json::object(),
                {{"four parameters", svi(1.0, 0.03, {0.04, 0.1, 0.1, -0.2})},
                 {"six parameters", svi(1.0, 0.03, {0.04, 0.1, 0.1, -0.2, 0.0, 1.0})},
                 {"no time and four parameters", svi(0.0, 0.03, {0.04, 0.1, 0.1, -0.2})},
                 {"five parameters", svi(1.0, 0.03, {0.04, 0.1, 0.1, -0.2, 0.0})},
                 {"a negative forward", svi(1.0, -0.03, {0.04, 0.1, 0.1, -0.2, 0.0})},
                 {"a forward of zero", svi(1.0, 0.0, {0.04, 0.1, 0.1, -0.2, 0.0})}});

    const auto curve = [](const std::vector<Period>& tenors, Size n, const std::vector<bool>& flags = std::vector<bool>(1, true)) {
        return outcome([&]() -> json {
            const auto c = abcd(tenors, n, flags);
            return {c->minStrike(), c->maxStrike()};
        });
    };
    out.addCase("abcd curve", json::object(),
                {{"no tenor", curve({}, 0)},
                 {"one volatility too few", curve({1 * Years, 2 * Years}, 1)},
                 {"a first tenor of zero", curve({0 * Months, 2 * Years}, 2)},
                 {"a negative first tenor", curve({-3 * Months, 2 * Years}, 2)},
                 {"the second tenor before the first", curve({2 * Years, 18 * Months, 3 * Years}, 3)},
                 {"the third tenor before the second", curve({1 * Years, 2 * Years, 2 * Years}, 3)},
                 {"one flag too few", curve({1 * Years, 2 * Years, 3 * Years}, 3, {true, false})},
                 {"six tenors", curve({1 * Years, 2 * Years, 3 * Years, 4 * Years, 5 * Years, 6 * Years}, 6)}});

    const auto surface = [](const std::vector<Spread>& spreads, const std::vector<Size>& columns) {
        return outcome([&]() -> json {
            const auto s = sabr(spreads, columns);
            return {s->minStrike(), s->maxStrike()};
        });
    };
    out.addCase("SABR surface", json::object(),
                {{"one strike", surface({0.0}, {1, 1})},
                 {"the second spread before the first", surface({0.01, 0.0, 0.02}, {3, 3})},
                 {"the third spread before the second", surface({-0.01, 0.0, -0.005}, {3, 3})},
                 {"a short first row", surface({-0.01, 0.0, 0.01}, {2, 3})},
                 {"a long second row", surface({-0.01, 0.0, 0.01}, {3, 4})},
                 {"as it should be", surface({-0.01, 0.0, 0.01}, {3, 3})}});

    const auto variances = [](const std::vector<Date>& dates, Size n) {
        return outcome([&]() -> json {
            const auto q = quotes(n);
            ExtendedBlackVarianceSurface s(today, TARGET(), dates, {90.0, 100.0}, q, act365);
            return s.blackVol(1.0, 95.0);
        });
    };
    out.addCase("extended variance surface", json::object(),
                {{"one volatility too few", variances({today + 1 * Years, today + 2 * Years}, 3)},
                 {"too few and an early date", variances({today, today + 2 * Years}, 3)},
                 {"an early date", variances({today, today + 2 * Years}, 4)}});

    NoVisitor visitor;
    const auto visited = [&](const std::function<void(AcyclicVisitor&)>& accept) {
        return outcome([&]() -> json {
            accept(visitor);
            return "visited";
        });
    };
    AtmCurve atm;
    Surface<BlackVolSurface> smile;
    Surface<EquityFXVolSurface> equity;
    NoPayoff payoff;
    const auto abcdCurve = abcd({1 * Years, 2 * Years, 3 * Years, 4 * Years, 5 * Years, 6 * Years}, 6);
    const auto sabrSurface = sabr({-0.01, 0.0, 0.01}, {3, 3});
    out.addCase("visitors", json::object(),
                {{"curve", visited([&](AcyclicVisitor& v) { atm.accept(v); })},
                 {"abcd", visited([&](AcyclicVisitor& v) { abcdCurve->accept(v); })},
                 {"surface", visited([&](AcyclicVisitor& v) { smile.accept(v); })},
                 {"SABR", visited([&](AcyclicVisitor& v) { sabrSurface->accept(v); })},
                 {"equity", visited([&](AcyclicVisitor& v) { equity.accept(v); })},
                 {"payoff", visited([&](AcyclicVisitor& v) { payoff.accept(v); })}});

    const auto recurrence = [](Real nu, Real lambda) {
        const GaussNonCentralChiSquaredPolynomial p(nu, lambda);
        json values = json::array();
        for (Size i = 0; i < 4; ++i)
            values.push_back({p.alpha(i), p.beta(i)});
        return values;
    };
    const GaussNonCentralChiSquaredPolynomial polynomial(4.0, 1.0);
    out.addCase("moments", json::object(),
                {{"moment 27", polynomial.moment(27)},
                 {"moment 28", outcome([&]() -> json { return polynomial.moment(28); })},
                 {"moment 30", outcome([&]() -> json { return polynomial.moment(30); })},
                 {"large", GaussNonCentralChiSquaredPolynomial(4.0, 1.0e12).moment(27)},
                 {"recurrence", recurrence(4.0, 1.0)},
                 {"recurrence of a point", recurrence(0.0, 0.0)}});

    const Handle<YieldTermStructure> rates(ext::make_shared<FlatForward>(today, 0.03, act365));
    out.addCase("generalized Hull-White", json::object(),
                {{"dynamics", outcome([&]() -> json {
                      GeneralizedHullWhite(rates, {today}, {today}, {0.1}, {0.01}).dynamics();
                      return "created";
                  })},
                 {"speeds", outcome([&]() -> json {
                      GeneralizedHullWhite(rates, {today}, {today}, {0.1, 0.2}, {0.01});
                      return "created";
                  })},
                 {"volatilities", outcome([&]() -> json {
                      GeneralizedHullWhite(rates, {today}, {today}, {0.1}, {0.01, 0.02});
                      return "created";
                  })}});

    out.write();
    return 0;
}
