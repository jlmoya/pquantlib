// impliedVolatility() of the options that have a Black-Scholes process: with and without dividends, for each exercise
// type, with the default and with given limits of the solver, and what C++ refuses. The rates, the dividend yields and
// the volatilities have different day counters; only the reference date and the day counter of the volatilities matter.

#include <ql/quantlib.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("instruments/v143_implied_volatility", QL_VERSION, "v143_implied_volatility_probe");
    const Date today(17, May, 2023), T = today + 10 * Months;
    Settings::instance().evaluationDate() = today;

    const std::vector<Date> d = {today, today + 6 * Months, today + 36 * Months};
    const auto zero = [&](std::vector<Rate> y, const DayCounter& dc) {
        return Handle<YieldTermStructure>(ext::make_shared<ZeroCurve>(d, std::move(y), dc));
    };
    const auto process = ext::make_shared<GeneralizedBlackScholesProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), zero({0.01, 0.015, 0.03}, Actual365Fixed()),
        zero({0.02, 0.035, 0.04}, Actual360()),
        Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, TARGET(), 0.9, Business252(TARGET()))));
    const DividendSchedule dividends = DividendVector({today + 2 * Months, today + 7 * Months}, {1.5, 2.0});

    const auto european = ext::make_shared<EuropeanExercise>(T);
    const auto american = ext::make_shared<AmericanExercise>(today, T);
    const auto bermudan = ext::make_shared<BermudanExercise>(std::vector<Date>{today + 4 * Months, T});
    const auto expired = ext::make_shared<EuropeanExercise>(today - 1);

    const auto emit = [&](const std::string& name, Real target, const std::function<Volatility()>& f) {
        json e;
        try {
            e["volatility"] = f();
        } catch (const std::exception& x) {
            e["refused"] = x.what();
        }
        out.addCase(name, json{{"target", target}}, e);
    };
    // every way to call it, if there is an engine
    bool all = true;
    const auto each = [&](const std::string& name, const auto& option, Real target) {
        emit(name, target, [&] { return option.impliedVolatility(target, process); });
        if (!all)
            return;
        emit(name + "/accuracy", target, [&] { return option.impliedVolatility(target, process, 1.0e-9); });
        emit(name + "/limits", target, [&] { return option.impliedVolatility(target, process, 1.0e-6, 60, 0.05, 1.5); });
        emit(name + "/evaluations", target, [&] { return option.impliedVolatility(target, process, 1.0e-9, 4); });
        emit(name + "/outside", target, [&] { return option.impliedVolatility(target, process, 1.0e-4, 100, 2.0, 3.0); });
    };
    const auto eachWithDividends = [&](const std::string& name, const auto& option, Real target) {
        emit(name, target, [&] { return option.impliedVolatility(target, process, dividends); });
        if (!all)
            return;
        emit(name + "/accuracy", target, [&] { return option.impliedVolatility(target, process, dividends, 1.0e-9); });
        emit(name + "/limits", target,
             [&] { return option.impliedVolatility(target, process, dividends, 1.0e-6, 60, 0.05, 1.5); });
        emit(name + "/none", target, [&] { return option.impliedVolatility(target, process, DividendSchedule()); });
    };

    const auto call = ext::make_shared<PlainVanillaPayoff>(Option::Call, 105.0);
    const auto put = ext::make_shared<PlainVanillaPayoff>(Option::Put, 98.0);
    using Exercises = std::vector<std::pair<std::string, ext::shared_ptr<Exercise>>>;
    for (const auto& [e, exercise] :
         Exercises{{"european", european}, {"american", american}, {"bermudan", bermudan}, {"expired", expired}}) {
        all = e != "expired";
        each("vanilla/call/" + e, VanillaOption(call, exercise), 9.0);
        each("vanilla/put/" + e, VanillaOption(put, exercise), 7.5);
        eachWithDividends("vanilla_dividends/call/" + e, VanillaOption(call, exercise), 9.0);
        eachWithDividends("vanilla_dividends/put/" + e, VanillaOption(put, exercise), 7.5);

        all = e == "european";
        for (const auto& [b, type, level, target] : std::vector<std::tuple<std::string, Barrier::Type, Real, Real>>{
                 {"down_in", Barrier::DownIn, 85.0, 6.0}, {"down_out", Barrier::DownOut, 85.0, 7.0},
                 {"up_in", Barrier::UpIn, 120.0, 7.0}, {"up_out", Barrier::UpOut, 120.0, 1.2}}) {
            const BarrierOption option(type, level, 2.0, call, exercise);
            each("barrier/" + b + "/" + e, option, target);
            eachWithDividends("barrier_dividends/" + b + "/" + e, option, target);
        }
        each("double_barrier/knock_out/" + e, DoubleBarrierOption(DoubleBarrier::KnockOut, 80.0, 130.0, 0.0, call, exercise), 0.4);
        each("double_barrier/knock_in/" + e, DoubleBarrierOption(DoubleBarrier::KnockIn, 80.0, 130.0, 0.0, call, exercise), 7.0);
        each("soft_barrier/down_in/" + e, SoftBarrierOption(Barrier::DownIn, 80.0, 90.0, call, exercise), 3.0);
        each("soft_barrier/down_out/" + e, SoftBarrierOption(Barrier::DownOut, 80.0, 90.0, call, exercise), 7.0);
    }
    out.write();
    return 0;
}
