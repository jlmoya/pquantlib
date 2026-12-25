// migration-harness/cpp/probes/v143_credit_piecewise/probe.cpp
//
// PiecewiseDefaultCurve while its market changes: quotes, the discount curve, jumps and the evaluation
// date, for curves with a fixed reference date and for curves that move, and a quote without solution.
//
// Emits JSON on stdout; stored as references/v143/credit/piecewise.json.

#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/defaultprobabilityhelpers.hpp>
#include <ql/termstructures/credit/piecewisedefaultcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/weekendsonly.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using namespace QuantLib;
using json = nlohmann::ordered_json;

namespace {

const Date today(12, February, 2026), later(23, March, 2026);

class Flag : public Observer {
  public:
    void update() override { up = true; }
    bool up = false;
};

struct Market {
    std::vector<ext::shared_ptr<SimpleQuote>> quotes;
    ext::shared_ptr<SimpleQuote> rate = ext::make_shared<SimpleQuote>(0.03);
    ext::shared_ptr<SimpleQuote> jump = ext::make_shared<SimpleQuote>(0.998);
    std::vector<ext::shared_ptr<DefaultProbabilityHelper>> helpers;

    Market() {
        const std::vector<Integer> years{1, 3, 5, 7, 10};
        const std::vector<Real> spreads{0.0060, 0.0085, 0.0110, 0.0125, 0.0135};
        const Handle<YieldTermStructure> discount(
            ext::make_shared<FlatForward>(0, NullCalendar(), Handle<Quote>(rate), Actual365Fixed()));
        for (Size i = 0; i < years.size(); ++i) {
            quotes.push_back(ext::make_shared<SimpleQuote>(spreads[i]));
            helpers.push_back(ext::make_shared<SpreadCdsHelper>(
                Handle<Quote>(quotes.back()), years[i] * Years, 1, WeekendsOnly(), Quarterly, Following,
                DateGeneration::CDS2015, Actual360(), 0.4, discount, true, true, Date(), Actual360(true)));
        }
    }
};

template <class Curve>
json look(const Curve& curve, Flag& flag) {
    json out{{"notified", flag.up}};
    flag.up = false;
    try {
        for (const Date& d : curve.dates())
            out["dates"].push_back(d.serialNumber());
        out["data"] = curve.data();
        out["times"] = curve.times();
        out["max_date"] = curve.maxDate().serialNumber();
        out["reference"] = curve.referenceDate().serialNumber();
        for (Time t : {0.1, 1.0, 2.5, 6.0, 9.0})
            out["values"].push_back(
                {curve.survivalProbability(t), curve.hazardRate(t), curve.defaultDensity(t)});
    } catch (std::exception& e) {
        out["error"] = e.what();
    }
    return out;
}

template <class Traits, class Interpolator>
void run(json& out, const std::string& name, bool moving, bool jumps, const Interpolator& i = Interpolator()) {
    Settings::instance().evaluationDate() = today;
    Market m;
    std::vector<Handle<Quote>> jumpQuotes;
    std::vector<Date> jumpDates;
    if (jumps) {
        jumpQuotes.emplace_back(m.jump);
        jumpDates.emplace_back(1, July, 2027);
    }
    using Curve = PiecewiseDefaultCurve<Traits, Interpolator>;
    const auto curve =
        moving ? ext::make_shared<Curve>(2, WeekendsOnly(), m.helpers, Actual365Fixed(), jumpQuotes, jumpDates, i) :
                 ext::make_shared<Curve>(today, m.helpers, Actual365Fixed(), jumpQuotes, jumpDates, i);
    Flag flag;
    flag.registerWith(curve);

    json steps = json::array();
    const auto step = [&](const std::string& what) {
        steps.push_back(look(*curve, flag));
        steps.back()["step"] = what;
    };
    step("built");
    m.quotes[2]->setValue(0.0115);
    step("quote");
    m.rate->setValue(0.05);
    step("rate");
    if (jumps) {
        m.jump->setValue(0.996);
        step("jump");
    }
    m.quotes[3]->setValue(-0.5);
    step("bad quote");
    m.quotes[3]->setValue(0.0127);
    step("good quote");
    Settings::instance().evaluationDate() = later;
    step("date");
    m.quotes[0]->setValue(0.0040);
    step("quote later");
    out.push_back({{"name", name}, {"moving", moving}, {"jumps", jumps}, {"steps", steps}});
}

}

int main() {
    json out;
    json& curves = out["curves"] = json::array();
    for (bool moving : {false, true})
        for (bool jumps : {false, true}) {
            run<HazardRate, BackwardFlat>(curves, "hazard_rate", moving, jumps);
            run<SurvivalProbability, LogLinear>(curves, "survival", moving, jumps);
            run<DefaultDensity, Linear>(curves, "density", moving, jumps);
            run<SurvivalProbability, LogCubic>(
                curves, "survival_spline", moving, jumps,
                LogCubic(CubicInterpolation::Spline, false, CubicInterpolation::SecondDerivative, 0.0,
                         CubicInterpolation::SecondDerivative, 0.0));
        }
    Settings::instance().evaluationDate() = today;
    try {
        PiecewiseDefaultCurve<HazardRate, BackwardFlat>(today, {}, Actual365Fixed());
    } catch (std::exception& e) {
        out["empty"] = e.what();
    }
    std::cout << out.dump(1) << std::endl;
    return 0;
}
