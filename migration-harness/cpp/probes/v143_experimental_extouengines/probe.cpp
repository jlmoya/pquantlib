// migration-harness/cpp/probes/v143_experimental_extouengines/probe.cpp
//
// The finite-difference engines for swing, storage and power plant options on the Kluge and the extended
// Ornstein-Uhlenbeck process, and the two solvers below them: FdmSimple2dExtOUSolver, FdmSimple3dExtOUJumpSolver,
// FdSimpleExtOUJumpSwingEngine, FdSimpleExtOUStorageEngine, FdSimpleKlugeExtOUVPPEngine. The last part is what
// the three instruments return after their last exercise date.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/experimental/extouengines.json.

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <ql/experimental/finitedifferences/fdmsimple2dextousolver.hpp>
#include <ql/experimental/finitedifferences/fdmsimple3dextoujumpsolver.hpp>
#include <ql/experimental/finitedifferences/fdsimpleextoujumpswingengine.hpp>
#include <ql/experimental/finitedifferences/fdsimpleextoustorageengine.hpp>
#include <ql/experimental/finitedifferences/fdsimpleklugeextouvppengine.hpp>
#include <ql/experimental/finitedifferences/vanillavppoption.hpp>
#include <ql/experimental/processes/extendedornsteinuhlenbeckprocess.hpp>
#include <ql/experimental/processes/extouwithjumpsprocess.hpp>
#include <ql/experimental/processes/klugeextouprocess.hpp>
#include <ql/instruments/vanillastorageoption.hpp>
#include <ql/instruments/vanillaswingoption.hpp>
#include <ql/methods/finitedifferences/meshers/exponentialjump1dmesher.hpp>
#include <ql/methods/finitedifferences/meshers/fdmmeshercomposite.hpp>
#include <ql/methods/finitedifferences/meshers/fdmsimpleprocess1dmesher.hpp>
#include <ql/methods/finitedifferences/meshers/uniform1dmesher.hpp>
#include <ql/methods/finitedifferences/operators/fdmlinearoplayout.hpp>
#include <ql/methods/finitedifferences/stepconditions/fdmstepconditioncomposite.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actualactual.hpp>

using namespace QuantLib;

namespace {

const Date kToday(18, December, 2011);
const DayCounter kDc = ActualActual(ActualActual::ISDA);
bool gFirst = true;

ext::shared_ptr<YieldTermStructure> flat(Rate r) { return ext::make_shared<FlatForward>(kToday, r, kDc); }

ext::shared_ptr<ExtendedOrnsteinUhlenbeckProcess> extOU(Real speed, Volatility vol, Real x0, Real level, Real slope) {
    return ext::make_shared<ExtendedOrnsteinUhlenbeckProcess>(speed, vol, x0,
                                                              [=](Real t) { return level + slope * t; });
}

ext::shared_ptr<ExtOUWithJumpsProcess> kluge() {
    return ext::make_shared<ExtOUWithJumpsProcess>(extOU(1.0, 2.0, 3.0, 3.0, 0.2), 0.05, 5.0, 1.0, 2.0);
}

void open(const std::string& kind, const std::string& name) {
    std::cout << (gFirst ? "" : ",\n") << "    {\"kind\": \"" << kind << "\", \"name\": \"" << name << "\", ";
    gFirst = false;
}

// exp(x + y) - 10 (1 + z), floored at zero; the last coordinate is z and y is left out in two dimensions
class Value : public FdmInnerValueCalculator {
  public:
    explicit Value(ext::shared_ptr<FdmMesher> mesher) : mesher_(std::move(mesher)) {}
    Real innerValue(const FdmLinearOpIterator& iter, Time) override {
        const Size n = mesher_->layout()->dim().size();
        Real x = mesher_->location(iter, 0);
        if (n == 3)
            x += mesher_->location(iter, 1);
        return std::max(0.0, std::exp(x) - 10.0 * (1.0 + mesher_->location(iter, n - 1)));
    }
    Real avgInnerValue(const FdmLinearOpIterator& iter, Time t) override { return innerValue(iter, t); }

  private:
    const ext::shared_ptr<FdmMesher> mesher_;
};

FdmSolverDesc description(const ext::shared_ptr<FdmMesher>& mesher, Time maturity) {
    return {mesher, FdmBoundaryConditionSet(),
            ext::make_shared<FdmStepConditionComposite>(std::list<std::vector<Time>>(),
                                                        FdmStepConditionComposite::Conditions()),
            ext::make_shared<Value>(mesher), maturity, 5, 1};
}

void solvers() {
    const Time maturity = 0.4;
    for (const bool defaultScheme : {true, false}) {
        const std::string name = defaultScheme ? "default" : "douglas";
        {
            const auto process = extOU(1.0, 0.5, 3.0, 3.0, 0.2);
            const auto mesher = ext::make_shared<FdmMesherComposite>(
                ext::make_shared<FdmSimpleProcess1dMesher>(20, process, maturity),
                ext::make_shared<Uniform1dMesher>(0.0, 2.0, 6));
            const Handle<ExtendedOrnsteinUhlenbeckProcess> h(process);
            const FdmSolverDesc desc = description(mesher, maturity);
            const auto solver = defaultScheme
                ? ext::make_shared<FdmSimple2dExtOUSolver>(h, flat(0.1), desc)
                : ext::make_shared<FdmSimple2dExtOUSolver>(h, flat(0.1), desc, FdmSchemeDesc::Douglas());
            open("solver_2d", name);
            std::cout << "\"points\": [";
            bool first = true;
            for (const Real x : {2.7, 3.0, 3.3})
                for (const Real y : {0.0, 0.7, 2.0}) {
                    std::cout << (first ? "" : ", ") << "[" << x << ", " << y << ", " << solver->valueAt(x, y) << "]";
                    first = false;
                }
            std::cout << "]}";
        }
        {
            const auto process = kluge();
            const auto mesher = ext::make_shared<FdmMesherComposite>(
                ext::make_shared<FdmSimpleProcess1dMesher>(
                    20, process->getExtendedOrnsteinUhlenbeckProcess(), maturity),
                ext::make_shared<ExponentialJump1dMesher>(8, process->beta(), process->jumpIntensity(), process->eta()),
                ext::make_shared<Uniform1dMesher>(0.0, 2.0, 5));
            const Handle<ExtOUWithJumpsProcess> h(process);
            const FdmSolverDesc desc = description(mesher, maturity);
            const auto solver = defaultScheme
                ? ext::make_shared<FdmSimple3dExtOUJumpSolver>(h, flat(0.1), desc)
                : ext::make_shared<FdmSimple3dExtOUJumpSolver>(h, flat(0.1), desc, FdmSchemeDesc::Douglas());
            open("solver_3d", name);
            std::cout << "\"points\": [";
            bool first = true;
            for (const Real x : {2.0, 3.0})
                for (const Real y : {0.05, 0.4})
                    for (const Real z : {0.0, 0.7, 2.0}) {
                        std::cout << (first ? "" : ", ") << "[" << x << ", " << y << ", " << z << ", "
                                  << solver->valueAt(x, y, z) << "]";
                        first = false;
                    }
            std::cout << "]}";
        }
    }
}

typedef std::vector<std::pair<Time, Real>> Shape;

// Knots at the times given, and one after them all.
ext::shared_ptr<Shape> shape(const std::vector<Time>& times, Real level, Real width) {
    auto s = ext::make_shared<Shape>();
    for (const Time t : times)
        s->emplace_back(t, level + width * std::sin(20.0 * t));
    s->emplace_back(times.back() + 1.0, level);
    return s;
}

void swing() {
    for (const bool shaped : {false, true}) {
        const auto exercise = shaped ? ext::make_shared<SwingExercise>(kToday, kToday + 3, 12 * 3600)
                                     : ext::make_shared<SwingExercise>(std::vector<Date>{
                                           kToday + 10, kToday + 20, kToday + 30, kToday + 45});
        for (const auto& [minRights, maxRights] : std::vector<std::pair<Size, Size>>{{0, 1}, {0, 3}, {2, 4}}) {
            for (const bool forward : {false, true}) {
                ext::shared_ptr<Payoff> payoff;
                if (forward)
                    payoff = ext::make_shared<VanillaForwardPayoff>(Option::Put, 25.0);
                else
                    payoff = ext::make_shared<PlainVanillaPayoff>(Option::Call, 20.0);
                VanillaSwingOption option(payoff, exercise, minRights, maxRights);
                const auto r = flat(0.1);
                option.setPricingEngine(ext::make_shared<FdSimpleExtOUJumpSwingEngine>(
                    kluge(), r, 5, 20, 8,
                    shaped ? shape(exercise->exerciseTimes(kDc, kToday), -0.1, 0.3) : ext::shared_ptr<Shape>()));
                open("swing", (shaped ? "shape/" : "plain/") + std::to_string(minRights) + "-" +
                                  std::to_string(maxRights) + (forward ? "/forward" : "/call"));
                std::cout << "\"shape\": " << (shaped ? "true" : "false") << ", \"min\": " << minRights
                          << ", \"max\": " << maxRights << ", \"forward\": " << (forward ? "true" : "false")
                          << ", \"npv\": " << option.NPV() << "}";
            }
        }
    }
}

void storage() {
    std::vector<Date> dates;
    for (Integer i = 1; i <= 12; ++i)
        dates.push_back(kToday + 7 * i);
    const auto exercise = ext::make_shared<BermudanExercise>(dates);
    struct Setup { std::string name; Real capacity, load, changeRate; bool uniform, shaped; };
    for (const Setup& s : std::vector<Setup>{{"empty", 8.0, 0.0, 1.0, false, false},
                                             {"filled", 8.0, 3.0, 1.0, false, false},
                                             {"uneven", 4.5, 1.2, 0.7, false, false},
                                             {"tenths", 1.0, 0.5, 0.1, false, false},
                                             {"uniform", 8.0, 3.0, 1.0, true, false},
                                             {"shape", 8.0, 3.0, 1.0, false, true}}) {
        std::vector<Time> times;
        for (const Date& d : dates)
            times.push_back(kDc.yearFraction(kToday, d));
        VanillaStorageOption option(exercise, s.capacity, s.load, s.changeRate);
        option.setPricingEngine(ext::make_shared<FdSimpleExtOUStorageEngine>(
            extOU(1.0, 0.5, 3.0, 3.0, 0.2), flat(0.1), 5, 15, s.uniform ? 13 : Null<Size>(),
            s.shaped ? shape(times, 0.1, 0.3) : ext::shared_ptr<Shape>()));
        open("storage", s.name);
        std::cout << "\"capacity\": " << s.capacity << ", \"load\": " << s.load << ", \"change_rate\": "
                  << s.changeRate << ", \"uniform\": " << (s.uniform ? "true" : "false")
                  << ", \"shape\": " << (s.shaped ? "true" : "false") << ", \"npv\": " << option.NPV() << "}";
    }
}

void powerPlant() {
    const auto exercise = ext::make_shared<SwingExercise>(kToday, kToday + 1, 3 * 3600);
    const auto process =
        ext::make_shared<KlugeExtOUProcess>(0.5, kluge(), extOU(1.0, std::sqrt(1.4), 3.0, 3.0, 0.0));
    const auto times = exercise->exerciseTimes(kDc, kToday);
    struct Setup { std::string name; Size nStarts; bool shaped; Real fuelCostAddon; };
    for (const Setup& s : std::vector<Setup>{{"plain", Null<Size>(), false, 0.0},
                                             {"shape", Null<Size>(), true, 3.0},
                                             {"starts", 1, true, 3.0}}) {
        VanillaVPPOption option(2.5, 8.0, 40.0, 2, 1, 20.0, 100.0, exercise, s.nStarts);
        option.setPricingEngine(ext::make_shared<FdSimpleKlugeExtOUVPPEngine>(
            process, flat(0.1), s.shaped ? shape(times, -0.2, 0.1) : ext::shared_ptr<Shape>(),
            s.shaped ? shape(times, 0.8, 0.4) : ext::shared_ptr<Shape>(), s.fuelCostAddon, 1, 12, 6, 7));
        open("vpp", s.name);
        std::cout << "\"n_starts\": ";
        if (s.nStarts == Null<Size>())
            std::cout << "null";
        else
            std::cout << s.nStarts;
        std::cout << ", \"shape\": " << (s.shaped ? "true" : "false") << ", \"fuel_cost_addon\": " << s.fuelCostAddon
                  << ", \"npv\": " << option.NPV() << "}";
    }
}

template <class F>
void emitError(const std::string& name, const F& f) {
    std::string message;
    try {
        f();
    } catch (const std::exception& e) {
        message = e.what();
    }
    open("error", name);
    std::cout << "\"message\": \"" << message << "\"}";
}

void errors() {
    const auto kl = kluge();
    const auto process = ext::make_shared<KlugeExtOUProcess>(0.5, kl, extOU(1.0, 1.0, 3.0, 3.0, 0.0));
    emitError("vpp_running_hours", [&] {
        VanillaVPPOption option(2.5, 8.0, 40.0, 2, 1, 20.0, 100.0,
                                ext::make_shared<SwingExercise>(kToday, kToday + 1, 3 * 3600), Null<Size>(), 5);
        option.setPricingEngine(ext::make_shared<FdSimpleKlugeExtOUVPPEngine>(
            process, flat(0.1), ext::shared_ptr<Shape>(), ext::shared_ptr<Shape>(), 0.0, 1, 12, 6, 7));
        option.NPV();
    });
}

// what each instrument returns the day before, on and after its last exercise date
void expired() {
    const std::vector<Date> dates = {kToday + 10, kToday + 20};
    for (const Integer days : {19, 20, 21}) {
        Settings::instance().evaluationDate() = kToday + days;
        VanillaSwingOption swingOption(ext::make_shared<PlainVanillaPayoff>(Option::Call, 20.0),
                                       ext::make_shared<SwingExercise>(dates), 0, 1);
        VanillaStorageOption storageOption(ext::make_shared<BermudanExercise>(dates), 8.0, 3.0, 1.0);
        VanillaVPPOption vppOption(2.5, 8.0, 40.0, 2, 1, 20.0, 100.0, ext::make_shared<SwingExercise>(dates));
        open("expired", std::to_string(days));
        std::cout << "\"days\": " << days << ", \"swing\": " << (swingOption.isExpired() ? "true" : "false")
                  << ", \"storage\": " << (storageOption.isExpired() ? "true" : "false")
                  << ", \"vpp\": " << (vppOption.isExpired() ? "true" : "false");
        if (days > 19) {
            std::cout << ", \"swing_results\": [" << swingOption.NPV() << ", " << swingOption.delta() << ", "
                      << swingOption.gamma() << ", " << swingOption.theta() << ", " << swingOption.vega() << ", "
                      << swingOption.rho() << ", " << swingOption.dividendRho() << ", "
                      << swingOption.itmCashProbability() << ", " << swingOption.deltaForward() << ", "
                      << swingOption.elasticity() << ", " << swingOption.thetaPerDay() << ", "
                      << swingOption.strikeSensitivity() << "], \"storage_npv\": " << storageOption.NPV()
                      << ", \"vpp_results\": [" << vppOption.NPV() << ", " << vppOption.delta() << ", "
                      << vppOption.gamma() << ", " << vppOption.theta() << ", " << vppOption.vega() << ", "
                      << vppOption.rho() << ", " << vppOption.dividendRho() << "]";
        }
        std::cout << "}";
    }
}

} // namespace

int main() {
    std::cout << std::setprecision(17);
    Settings::instance().evaluationDate() = kToday;
    std::cout << "{\n  \"cases\": [\n";
    solvers();
    swing();
    storage();
    powerPlant();
    errors();
    expired();
    std::cout << "\n  ]\n}\n";
    return 0;
}
