// migration-harness/cpp/probes/java/experimental/barrieroption/binomial_double_barrier_probe.cpp
// BinomialDoubleBarrierEngine with every tree and both discretizations, for all barriers and exercises.

#include <ql/exercise.hpp>
#include <ql/experimental/barrieroption/binomialdoublebarrierengine.hpp>
#include <ql/experimental/barrieroption/discretizeddoublebarrieroption.hpp>
#include <ql/experimental/lattices/extendedbinomialtree.hpp>
#include <ql/instruments/doublebarrieroption.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const Date today(16, September, 2015);

    ext::shared_ptr<GeneralizedBlackScholesProcess> process(Volatility vol) {
        const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed()));
        const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.05, Actual360()));
        const Handle<BlackVolTermStructure> v(
            ext::make_shared<BlackConstantVol>(today, NullCalendar(), vol, Actual365Fixed()));
        return ext::make_shared<GeneralizedBlackScholesProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), q, r, v);
    }

    template <class T, class D>
    json results(DoubleBarrier::Type type, const ext::shared_ptr<Exercise>& exercise, Volatility vol, Size steps) {
        DoubleBarrierOption option(type, 80.0, 125.0, 3.0,
                                   ext::make_shared<PlainVanillaPayoff>(Option::Call, 98.0), exercise);
        try {
            option.setPricingEngine(ext::make_shared<BinomialDoubleBarrierEngine<T, D>>(process(vol), steps));
            return {option.NPV(), option.delta(), option.gamma(), option.theta()};
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    const std::vector<std::pair<std::string, DoubleBarrier::Type>> barriers = {{"KnockIn", DoubleBarrier::KnockIn},
                                                                              {"KnockOut", DoubleBarrier::KnockOut},
                                                                              {"KIKO", DoubleBarrier::KIKO},
                                                                              {"KOKI", DoubleBarrier::KOKI}};
    const ext::shared_ptr<Exercise> european = ext::make_shared<EuropeanExercise>(today + 400);
    const ext::shared_ptr<Exercise> american = ext::make_shared<AmericanExercise>(today + 100, today + 400);
    const ext::shared_ptr<Exercise> bermudan =
        ext::make_shared<BermudanExercise>(std::vector<Date>{today + 90, today + 200, today + 400});

    template <class T>
    void tree(ReferenceWriter& out, const std::string& name) {
        for (const auto& [b, type] : barriers)
            for (Size steps : {40, 41})
                out.addCase(name + " " + b, {{"tree", name}, {"barrier", b}, {"steps", steps}},
                            results<T, DiscretizedDoubleBarrierOption>(type, american, 0.25, steps));
    }

    template <class D>
    void discretization(ReferenceWriter& out, const std::string& name) {
        for (const auto& [b, type] : barriers) {
            out.addCase(name + " European " + b, {{"discretization", name}, {"exercise", "European"}, {"barrier", b}},
                        results<CoxRossRubinstein, D>(type, european, 0.25, 60));
            out.addCase(name + " American " + b, {{"discretization", name}, {"exercise", "American"}, {"barrier", b}},
                        results<CoxRossRubinstein, D>(type, american, 0.25, 60));
            out.addCase(name + " Bermudan " + b, {{"discretization", name}, {"exercise", "Bermudan"}, {"barrier", b}},
                        results<CoxRossRubinstein, D>(type, bermudan, 0.25, 60));
        }
    }
}

int main() {
    ReferenceWriter out("experimental/barrieroption/binomial_double_barrier", QL_VERSION, "binomial_double_barrier_probe");
    Settings::instance().evaluationDate() = today;
    tree<JarrowRudd>(out, "JarrowRudd");
    tree<CoxRossRubinstein>(out, "CoxRossRubinstein");
    tree<AdditiveEQPBinomialTree>(out, "AdditiveEQPBinomialTree");
    tree<Trigeorgis>(out, "Trigeorgis");
    tree<Tian>(out, "Tian");
    tree<LeisenReimer>(out, "LeisenReimer");
    tree<Joshi4>(out, "Joshi4");
    tree<ExtendedCoxRossRubinstein>(out, "ExtendedCoxRossRubinstein");
    discretization<DiscretizedDoubleBarrierOption>(out, "DiscretizedDoubleBarrierOption");
    discretization<DiscretizedDermanKaniDoubleBarrierOption>(out, "DiscretizedDermanKaniDoubleBarrierOption");
    out.addCase("no volatility, Jarrow-Rudd", {{"tree", "JarrowRudd"}, {"barrier", "KnockOut"}, {"steps", 10}},
                results<JarrowRudd, DiscretizedDoubleBarrierOption>(DoubleBarrier::KnockOut, european, 0.0, 10));
    out.addCase("no volatility, Cox-Ross-Rubinstein",
                {{"tree", "CoxRossRubinstein"}, {"barrier", "KnockOut"}, {"steps", 10}},
                results<CoxRossRubinstein, DiscretizedDoubleBarrierOption>(DoubleBarrier::KnockOut, european, 0.0, 10));
    out.addCase("no steps", {{"tree", "CoxRossRubinstein"}, {"barrier", "KnockOut"}, {"steps", 0}},
                results<CoxRossRubinstein, DiscretizedDoubleBarrierOption>(DoubleBarrier::KnockOut, european, 0.25, 0));
    out.write();
    return 0;
}
