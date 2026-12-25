// migration-harness/cpp/probes/v143_ts_creditquadrature/probe.cpp
//
// The survival probabilities that HazardRateStructure and DefaultDensityStructure
// (ql/termstructures/credit/) work out themselves, with 48 points of the
// Gauss-Chebyshev quadrature. They differ from the exact integral by up to about
// 1e-3, so a more exact quadrature gives other prices than C++.
//
// The curves of the first two groups implement only h(t) or p(t); those of the
// third are the spreaded curves of ql/experimental/credit over an interpolated
// hazard-rate curve.
//
// Emits JSON on stdout; redirect to references/v143/ts/creditquadrature.json.

#include <ql/experimental/credit/factorspreadedhazardratecurve.hpp>
#include <ql/experimental/credit/spreadedhazardratecurve.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/credit/defaultdensitystructure.hpp>
#include <ql/termstructures/credit/hazardratestructure.hpp>
#include <ql/termstructures/credit/interpolatedhazardratecurve.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace QuantLib;

namespace {

    const Date today(15, May, 2026);
    bool first = true;

    class Hazard : public HazardRateStructure {
      public:
        explicit Hazard(std::function<Real(Time)> f)
        : HazardRateStructure(today, Calendar(), Actual365Fixed()), f_(std::move(f)) {}
        Date maxDate() const override { return Date::maxDate(); }

      protected:
        Real hazardRateImpl(Time t) const override { return f_(t); }

      private:
        std::function<Real(Time)> f_;
    };

    class Density : public DefaultDensityStructure {
      public:
        explicit Density(std::function<Real(Time)> f)
        : DefaultDensityStructure(today, Calendar(), Actual365Fixed()), f_(std::move(f)) {}
        Date maxDate() const override { return Date::maxDate(); }

      protected:
        Real defaultDensityImpl(Time t) const override { return f_(t); }

      private:
        std::function<Real(Time)> f_;
    };

    void emit(const std::string& kind, const std::string& name, const DefaultProbabilityTermStructure& curve) {
        std::cout << (first ? "" : ",") << "\n    {\"kind\": \"" << kind << "\", \"name\": \"" << name
                  << "\", \"points\": [";
        first = false;
        const std::vector<Time> times = {0.0, 0.01, 0.25, 1.0, 2.5, 5.0, 10.0, 30.0};
        for (Size i = 0; i < times.size(); ++i)
            std::cout << (i == 0 ? "" : ",") << "\n      [" << times[i] << ", "
                      << curve.survivalProbability(times[i], true) << ", " << curve.defaultDensity(times[i], true)
                      << ", " << curve.hazardRate(times[i], true) << "]";
        std::cout << "]}";
    }
}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"reference_date\": " << today.serialNumber()
              << ",\n  \"columns\": [\"t\", \"survival\", \"density\", \"hazard\"],\n  \"cases\": [";

    emit("hazard", "flat", Hazard([](Time) { return 0.03; }));
    emit("hazard", "linear", Hazard([](Time t) { return 0.01 + 0.004 * t; }));
    emit("hazard", "decaying", Hazard([](Time t) { return 0.02 + 0.08 * std::exp(-t); }));
    emit("hazard", "step", Hazard([](Time t) { return t < 2.0 ? 0.01 : 0.05; }));
    emit("hazard", "zero", Hazard([](Time) { return 0.0; }));

    emit("density", "flat", Density([](Time) { return 0.03; }));
    emit("density", "decaying", Density([](Time t) { return 0.05 * std::exp(-0.05 * t); }));
    emit("density", "used up", Density([](Time) { return 0.15; }));

    const std::vector<Date> dates = {today, today + 1 * Years, today + 5 * Years, today + 10 * Years};
    const Handle<DefaultProbabilityTermStructure> base(ext::make_shared<InterpolatedHazardRateCurve<Linear>>(
        dates, std::vector<Rate>{0.01, 0.015, 0.03, 0.02}, Actual365Fixed()));
    emit("spreaded", "spread", SpreadedHazardRateCurve(base, Handle<Quote>(ext::make_shared<SimpleQuote>(0.01))));
    emit("spreaded", "factor", FactorSpreadedHazardRateCurve(base, Handle<Quote>(ext::make_shared<SimpleQuote>(0.5))));

    std::cout << "\n  ]\n}\n";
    return 0;
}
