// migration-harness/cpp/probes/java/instruments/const_notional_cross_currency_options_probe.cpp
// The options that v1.44.1 added to the constant-notional cross-currency swaps: indexed coupons, the payment lag on the
// notional exchanges and the indices of broken periods.
//
//   "basis/..."        ConstNotionalCrossCurrencyBasisSwap, Euribor against USD Libor
//   "fixed_float/..."  ConstNotionalCrossCurrencyFixedVsFloatingSwap
//   "error/..."        what the coupons refuse

#include <ql/version.hpp>
#include <ql/cashflows/stubiborcoupon.hpp>
#include <ql/currencies/america.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/instruments/constnotionalcrosscurrencybasisswap.hpp>
#include <ql/instruments/constnotionalcrosscurrencyfixedvsfloatingswap.hpp>
#include <ql/pricingengines/swap/discountingconstnotionalcrosscurrencyswapengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    json indexed(const std::optional<bool>& flag) { return flag ? json(*flag) : json(nullptr); }

    json flows(const Leg& leg) {
        json rows = json::array();
        for (const auto& cf : leg)
            rows.push_back(json::array({cf->date().serialNumber(), cf->amount()}));
        return rows;
    }

    json results(const ConstNotionalCrossCurrencySwap& swap) {
        json legs = json::array();
        for (Size i = 0; i < 2; ++i)
            legs.push_back(json{{"flows", flows(swap.leg(i))},
                                {"npv", swap.legNPV(i)},
                                {"bps", swap.legBPS(i)},
                                {"npv_in_currency", swap.inCcyLegNPV(i)},
                                {"bps_in_currency", swap.inCcyLegBPS(i)}});
        return json{{"npv", swap.NPV()}, {"legs", legs}};
    }

}

int main() {
    ReferenceWriter out("instruments/const_notional_cross_currency_options", QL_VERSION,
                        "const_notional_cross_currency_options_probe");
    const Date today(28, January, 2026), start(30, January, 2026), end(29, September, 2027);
    Settings::instance().evaluationDate() = today;
    const auto curve = [&](Rate r1, Rate r2, Rate r3) {
        return Handle<YieldTermStructure>(
            ext::make_shared<ZeroCurve>(std::vector<Date>{today, today + 3 * Years, today + 40 * Years},
                                        std::vector<Rate>{r1, r2, r3}, Actual365Fixed()));
    };
    const Handle<YieldTermStructure> eur = curve(0.010, 0.025, 0.040), usd = curve(0.030, 0.035, 0.045);
    const auto euribor = [&](Integer months) { return ext::make_shared<Euribor>(months * Months, eur); };
    const auto libor = [&](Integer months) { return ext::make_shared<USDLibor>(months * Months, usd); };
    const auto engine = ext::make_shared<DiscountingConstNotionalCrossCurrencySwapEngine>(
        USDCurrency(), usd, EURCurrency(), eur, makeQuoteHandle(1.17));
    // the first period has two months
    const auto schedule = [&](const Calendar& calendar) {
        return Schedule(start, end, 3 * Months, calendar, ModifiedFollowing, Following, DateGeneration::Backward,
                        false);
    };
    const Schedule european = schedule(TARGET()),
                   american = schedule(UnitedStates(UnitedStates::GovernmentBond));
    const auto selection = [&](const std::string& kind, bool american) {
        if (kind == "none")
            return StubIndexSelection();
        std::vector<ext::shared_ptr<IborIndex>> indices;
        for (Integer months : {1, 3}) {
            if (american)
                indices.push_back(libor(months));
            else
                indices.push_back(euribor(months));
        }
        return StubIndexSelection(
            kind == "closest" ? StubIndexSelection::ClosestIndex : StubIndexSelection::Interpolated, indices);
    };
    const std::vector<std::optional<bool>> flags = {std::nullopt, false, true};
    const std::vector<std::pair<std::string, std::string>> stubs = {
        {"none", "none"}, {"closest", "none"}, {"none", "interpolated"}, {"interpolated", "closest"}};

    const auto basis = [&](const std::optional<bool>& flag, bool lagged, const std::string& pay,
                           const std::string& rec) {
        const auto swap = ext::make_shared<ConstNotionalCrossCurrencyBasisSwap>(
            100.0, EURCurrency(), european, euribor(3), 0.0015, 1.1, 117.0, USDCurrency(), american, libor(3), 0.0005,
            1.0, 2, 3, false, Null<Natural>(), false, 0, RateAveraging::Compound, false, Null<Natural>(), false, 0,
            RateAveraging::Compound, false, flag, lagged, selection(pay, false), selection(rec, true));
        swap->setPricingEngine(engine);
        return swap;
    };
    const auto fixedFloat = [&](Swap::Type type, const std::optional<bool>& flag, const std::string& stub) {
        const auto swap = ext::make_shared<ConstNotionalCrossCurrencyFixedVsFloatingSwap>(
            type, 100.0, EURCurrency(), european, 0.022, Actual365Fixed(), ModifiedFollowing, 1, TARGET(), 117.0,
            USDCurrency(), american, libor(3), 0.0005, Following, 4, UnitedStates(UnitedStates::GovernmentBond),
            false, false, Null<Natural>(), false, 0, RateAveraging::Compound, flag, selection(stub, true));
        swap->setPricingEngine(engine);
        return swap;
    };

    Integer n = 0;
    for (const bool lagged : {false, true})
        for (const auto& flag : flags)
            for (const auto& stub : stubs) {
                const bool selected = stub.first != "none" || stub.second != "none";
                if (selected && !flag.value_or(false))
                    continue; // refused, see below
                const auto swap = basis(flag, lagged, stub.first, stub.second);
                json expected = results(*swap);
                expected["fair"] = json::array({swap->fairPaySpread(), swap->fairRecSpread()});
                out.addCase("basis/" + std::to_string(n++),
                            json{{"use_indexed_coupons", indexed(flag)},
                                 {"lag_on_exchanges", lagged},
                                 {"pay_stub", stub.first},
                                 {"rec_stub", stub.second}},
                            expected);
            }
    n = 0;
    for (const auto type : {Swap::Payer, Swap::Receiver})
        for (const auto& flag : flags)
            for (const std::string stub : {"none", "closest", "interpolated"}) {
                if (stub != "none" && !flag.value_or(false))
                    continue;
                const auto swap = fixedFloat(type, flag, stub);
                json expected = results(*swap);
                expected["fair"] = json::array({swap->fairRate(), swap->fairSpread()});
                out.addCase("fixed_float/" + std::to_string(n++),
                            json{{"payer", type == Swap::Payer}, {"use_indexed_coupons", indexed(flag)}, {"stub", stub}},
                            expected);
            }

    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase("error/" + name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase("error/" + name, json::object(), e.what());
        }
    };
    refused("basis, par coupons on the pay leg", [&] { basis(false, false, "closest", "none")->NPV(); });
    refused("basis, par coupons by default", [&] { basis(std::nullopt, false, "none", "interpolated")->NPV(); });
    refused("fixed_float, par coupons", [&] { fixedFloat(Swap::Payer, false, "closest")->NPV(); });
    out.write();
    return 0;
}
