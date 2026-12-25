// impliedVolatility() of Swaption, for both kinds of volatility and both kinds of price, and of IrregularSwaption.

#include <ql/version.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/swaptions/irregularswaption.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/pricingengines/swaption/blackswaptionengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("instruments/swaption_implied_volatility", QL_VERSION, "swaption_implied_volatility_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.031, Actual365Fixed()));
    const auto index = ext::make_shared<Euribor6M>(curve);
    const Date expiry = TARGET().advance(today, 2 * Years), start = TARGET().advance(expiry, 2, Days),
               end = start + 5 * Years;
    const auto schedule = [&](const Period& tenor) {
        return Schedule(start, end, tenor, TARGET(), ModifiedFollowing, ModifiedFollowing, DateGeneration::Forward,
                        false);
    };
    const auto swap = [&](Swap::Type type, Rate strike, Spread spread) {
        return ext::make_shared<VanillaSwap>(type, 100.0, schedule(1 * Years), strike,
                                             Thirty360(Thirty360::BondBasis), schedule(6 * Months), index, spread,
                                             index->dayCounter());
    };
    const auto emit = [&](const std::string& name, const json& inputs, const std::function<Volatility()>& f) {
        json e;
        try {
            e["volatility"] = f();
        } catch (const std::exception& x) {
            e["refused"] = x.what();
        }
        out.addCase(name, inputs, e);
    };

    int n = 0;
    for (Swap::Type type : {Swap::Payer, Swap::Receiver})
        for (Rate strike : {0.02, 0.031, 0.045})
            for (Spread spread : {0.0, 0.002})
                for (bool normal : {false, true})
                    for (Real shift : {0.0, 0.01})
                        for (bool forward : {false, true}) {
                            const Swaption swaption(swap(type, strike, spread),
                                                    ext::make_shared<EuropeanExercise>(expiry));
                            const Real intrinsic = std::max(0.0, (type == Swap::Payer ? 1.0 : -1.0) * (0.032 - strike));
                            const Real target = 420.0 * intrinsic + 1.7;
                            const VolatilityType kind = normal ? Normal : ShiftedLognormal;
                            const auto priceType = forward ? Swaption::Forward : Swaption::Spot;
                            const Volatility guess = normal ? 0.01 : 0.2;
                            emit("swaption/" + std::to_string(++n),
                                 {{"type", int(type)}, {"strike", strike}, {"spread", spread}, {"normal", normal},
                                  {"displacement", shift}, {"forward", forward}, {"target", target}, {"guess", guess}},
                                 [&] {
                                     return swaption.impliedVolatility(target, curve, guess, 1.0e-10, 100, 1.0e-7, 4.0,
                                                                       kind, shift, priceType);
                                 });
                        }

    const auto payer = swap(Swap::Payer, 0.03, 0.0);
    const auto european = ext::make_shared<EuropeanExercise>(expiry);
    emit("defaults", json::object(), [&] { return Swaption(payer, european).impliedVolatility(2.5, curve, 0.3); });
    emit("cash", json::object(), [&] {
        return Swaption(payer, european, Settlement::Cash, Settlement::ParYieldCurve)
            .impliedVolatility(2.5, curve, 0.3, 1.0e-9);
    });
    emit("evaluations", json::object(),
         [&] { return Swaption(payer, european).impliedVolatility(2.5, curve, 3.9, 1.0e-12, 3); });
    emit("unreachable", json::object(), [&] { return Swaption(payer, european).impliedVolatility(1000.0, curve, 0.3); });
    emit("bermudan", json::object(), [&] {
        return Swaption(payer, ext::make_shared<BermudanExercise>(std::vector<Date>{expiry - 30, expiry}))
            .impliedVolatility(2.5, curve, 0.3);
    });
    emit("expired", json::object(), [&] {
        return Swaption(payer, ext::make_shared<EuropeanExercise>(today - 1)).impliedVolatility(2.5, curve, 0.3);
    });

    const Leg fixed = {ext::make_shared<FixedRateCoupon>(end, 100.0, 0.03, Actual365Fixed(), start, end)};
    const Leg floating = {ext::make_shared<IborCoupon>(end, 100.0, start, end, 2, index)};
    const auto irregular = ext::make_shared<IrregularSwap>(Swap::Payer, fixed, floating);
    emit("irregular/no engine", json::object(),
         [&] { return IrregularSwaption(irregular, european).impliedVolatility(2.5, curve, 0.3); });
    emit("irregular/expired", json::object(), [&] {
        return IrregularSwaption(irregular, ext::make_shared<EuropeanExercise>(today - 1))
            .impliedVolatility(2.5, curve, 0.3);
    });
    // an engine that prices it, so that only the search for the volatility is left to fail
    class Engine : public GenericEngine<IrregularSwaption::arguments, Instrument::results> {
      public:
        void calculate() const override { results_.value = 2.0; }
    };
    emit("irregular/engine", json::object(), [&] {
        IrregularSwaption swaption(irregular, european);
        swaption.setPricingEngine(ext::make_shared<Engine>());
        return swaption.impliedVolatility(2.5, curve, 0.3);
    });
    out.write();
    return 0;
}
