// migration-harness/cpp/probes/v143_inst_xccyovernight/probe.cpp
//
// Cross-currency swaps with overnight legs: spreads compounded daily, lookback, observation shift, lockout, simple
// averaging and telescopic value dates, for swaps with coupons that are partly fixed. C++ refuses some combinations.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/inst/xccyovernight.json.

#include <iomanip>
#include <iostream>
#include <sstream>

#include <ql/currencies/america.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/instruments/constnotionalcrosscurrencybasisswap.hpp>
#include <ql/instruments/constnotionalcrosscurrencyfixedvsfloatingswap.hpp>
#include <ql/pricingengines/swap/discountingconstnotionalcrosscurrencyswapengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

    struct Options {
        bool compoundSpread = false;
        Natural lookback = Null<Natural>();
        bool shift = false;
        Natural lockout = 0;
        RateAveraging::Type averaging = RateAveraging::Compound;
    };

    std::ostream& operator<<(std::ostream& out, const Options& o) {
        out << "{\"compound_spread\": " << (o.compoundSpread ? "true" : "false") << ", \"lookback_days\": ";
        if (o.lookback == Null<Natural>())
            out << "null";
        else
            out << o.lookback;
        return out << ", \"observation_shift\": " << (o.shift ? "true" : "false") << ", \"lockout_days\": " << o.lockout
                   << ", \"simple\": " << (o.averaging == RateAveraging::Simple ? "true" : "false") << "}";
    }

    void printLeg(std::ostream& out, const Leg& leg) {
        for (Size i = 0; i < leg.size(); ++i)
            out << (i == 0 ? "[[" : ", [") << leg[i]->date().serialNumber() << ", " << leg[i]->amount() << "]";
        out << "]";
    }

    // ``fair`` prints the results that only one of the classes has.
    template <class Make, class Fair>
    void printSwap(const Make& make, const ext::shared_ptr<PricingEngine>& engine, const Fair& fair) {
        std::ostringstream out;
        out << std::setprecision(17);
        try {
            const auto swap = make();
            swap->setPricingEngine(engine);
            fair(out, *swap);
            out << ", \"npv\": " << swap->NPV() << ", \"leg_npv\": [" << swap->legNPV(0) << ", " << swap->legNPV(1)
                << "], \"leg_bps\": [" << swap->legBPS(0) << ", " << swap->legBPS(1) << "],\n     \"legs\": [";
            printLeg(out, swap->leg(0));
            out << ",\n              ";
            printLeg(out, swap->leg(1));
            out << "]}";
            std::cout << out.str();
        } catch (std::exception& e) {
            std::cout << "\"error\": \"" << e.what() << "\"}";
        }
    }

}

int main() {
    std::cout << std::setprecision(17);
    const Date today(28, January, 2026), start(12, January, 2026), end(12, January, 2028);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Handle<YieldTermStructure> eur(ext::make_shared<FlatForward>(today, 0.021, dc));
    const Handle<YieldTermStructure> usd(ext::make_shared<FlatForward>(today, 0.037, dc));
    const auto estr = ext::make_shared<Estr>(eur);
    const auto sofr = ext::make_shared<Sofr>(usd);
    Integer k = 0;
    for (Date d(1, December, 2025); d < today; ++d, ++k) {
        if (estr->isValidFixingDate(d))
            estr->addFixing(d, 0.019 + 0.0001 * (k % 7));
        if (sofr->isValidFixingDate(d))
            sofr->addFixing(d, 0.036 + 0.0001 * (k % 5));
    }
    const auto engine = ext::make_shared<DiscountingConstNotionalCrossCurrencySwapEngine>(
        USDCurrency(), usd, EURCurrency(), eur, makeQuoteHandle(1.17));
    const auto schedule = [&](const Period& tenor) {
        return Schedule(start, end, tenor, TARGET(), ModifiedFollowing, ModifiedFollowing, DateGeneration::Backward,
                        false);
    };

    std::vector<Options> options(8);
    options[1].compoundSpread = true;
    options[2].lookback = 2;
    options[3].lookback = 5;
    options[3].shift = true;
    options[4].lockout = 3;
    options[5].averaging = RateAveraging::Simple;
    options[6].averaging = RateAveraging::Simple;
    options[6].lookback = 3;
    options[7].compoundSpread = true;
    options[7].lookback = 5;
    options[7].shift = true;
    options[7].lockout = 2;

    std::cout << "{\n  \"basis\": [";
    bool first = true;
    for (Size i = 0; i < options.size(); ++i)
        for (const bool telescopic : {false, true}) {
            const Options &pay = options[i], &rec = options[(i + 3) % options.size()];
            std::cout << (first ? "\n" : ",\n") << "    {\"pay\": " << pay << ", \"rec\": " << rec
                      << ", \"telescopic\": " << (telescopic ? "true" : "false") << ",\n     ";
            printSwap(
                [&] {
                    return ext::make_shared<ConstNotionalCrossCurrencyBasisSwap>(
                        100.0, EURCurrency(), schedule(3 * Months), estr, 0.0015, 1.1, 117.0, USDCurrency(),
                        schedule(6 * Months), sofr, 0.0005, 1.0, 2, 1, pay.compoundSpread, pay.lookback, pay.shift,
                        pay.lockout, pay.averaging, rec.compoundSpread, rec.lookback, rec.shift, rec.lockout,
                        rec.averaging, telescopic);
                },
                engine, [](std::ostream& out, const ConstNotionalCrossCurrencyBasisSwap& swap) {
                    out << "\"fair_pay_spread\": " << swap.fairPaySpread() << ", \"fair_rec_spread\": "
                        << swap.fairRecSpread();
                });
            first = false;
        }

    std::cout << "\n  ],\n  \"fixed_vs_floating\": [";
    first = true;
    for (const Options& o : options)
        for (const bool telescopic : {false, true}) {
            std::cout << (first ? "\n" : ",\n") << "    {\"float\": " << o
                      << ", \"telescopic\": " << (telescopic ? "true" : "false") << ",\n     ";
            printSwap(
                [&] {
                    return ext::make_shared<ConstNotionalCrossCurrencyFixedVsFloatingSwap>(
                        Swap::Payer, 100.0, EURCurrency(), schedule(1 * Years), 0.022, dc, ModifiedFollowing, 1,
                        TARGET(), 117.0, USDCurrency(), schedule(3 * Months), sofr, 0.0005, ModifiedFollowing, 2,
                        TARGET(), telescopic, o.compoundSpread, o.lookback, o.shift, o.lockout, o.averaging);
                },
                engine, [](std::ostream& out, const ConstNotionalCrossCurrencyFixedVsFloatingSwap& swap) {
                    out << "\"fair_rate\": " << swap.fairRate() << ", \"fair_spread\": " << swap.fairSpread();
                });
            first = false;
        }
    std::cout << "\n  ]\n}\n";
    return 0;
}
