// migration-harness/cpp/probes/v143_inst_swapindexproducts/probe.cpp
//
// What is built on a swap index, for vanilla and overnight indexes alike: its underlying swap, the swaptions of
// MakeSwaption and CMS coupons with LinearTsrPricer. The evaluation date is a business day or a Saturday.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/inst/swapindexproducts.json.

#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

#include <ql/cashflows/cmscoupon.hpp>
#include <ql/cashflows/lineartsrpricer.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/indexes/swap/usdliborswap.hpp>
#include <ql/instruments/makeswaption.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/pricingengines/swaption/blackswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>

using namespace QuantLib;

namespace {

    using IndexPtr = ext::shared_ptr<SwapIndex>;

    std::map<std::string, IndexPtr> indexes(const Handle<YieldTermStructure>& f, const Handle<YieldTermStructure>& d) {
        const auto estr = ext::make_shared<Estr>(f);
        const auto euribor = ext::make_shared<Euribor6M>(f);
        const auto ois = [&](const Period& tenor, const ext::shared_ptr<OvernightIndex>& on, bool telescopic,
                             RateAveraging::Type averaging) {
            return ext::make_shared<OvernightIndexedSwapIndex>("OIS", tenor, 2, on->currency(), on, telescopic,
                                                               averaging);
        };
        return {
            {"euribor_a/2Y", ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, f)},
            {"euribor_a/5Y/discount", ext::make_shared<EuriborSwapIsdaFixA>(5 * Years, f, d)},
            {"usd_libor_am/5Y/discount", ext::make_shared<UsdLiborSwapIsdaFixAm>(5 * Years, f, d)},
            // the calendar of the swap index is not the one of its Euribor
            {"other_calendar/2Y", ext::make_shared<SwapIndex>("Other", 2 * Years, 2, EURCurrency(),
                                                              UnitedStates(UnitedStates::GovernmentBond), 6 * Months,
                                                              Unadjusted, Thirty360(Thirty360::BondBasis), euribor)},
            {"estr/2Y", ois(2 * Years, estr, false, RateAveraging::Compound)},
            {"estr/2Y/simple", ois(2 * Years, estr, false, RateAveraging::Simple)},
            {"estr/5Y/telescopic", ois(5 * Years, estr, true, RateAveraging::Compound)},
            {"sofr/18M", ois(18 * Months, ext::make_shared<Sofr>(f), false, RateAveraging::Compound)},
        };
    }

    std::string leg(const Leg& leg) {
        std::ostringstream out;
        out << std::setprecision(17);
        for (Size i = 0; i < leg.size(); ++i)
            out << (i == 0 ? "[[" : ", [") << leg[i]->date().serialNumber() << ", " << leg[i]->amount() << "]";
        out << "]";
        return out.str();
    }

    template <class S>
    std::string swap(const S& s) {
        std::ostringstream out;
        out << std::setprecision(17) << "{\"overnight\": "
            << (dynamic_cast<const OvernightIndexedSwap*>(&s) != nullptr ? "true" : "false")
            << ", \"payer\": " << (s.type() == Swap::Payer ? "true" : "false") << ", \"nominal\": " << s.nominal()
            << ", \"fixed_rate\": " << s.fixedRate() << ", \"fair_rate\": " << s.fairRate() << ", \"npv\": " << s.NPV()
            << ", \"maturity\": " << s.maturityDate().serialNumber() << ",\n      \"fixed_leg\": " << leg(s.fixedLeg())
            << ",\n      \"floating_leg\": " << leg(s.floatingLeg()) << "}";
        return out.str();
    }

    struct Choice {
        std::string strike; // "null" for at the money
        bool byDate;
        Integer exercise; // days before the fixing date, 0 if not given
        bool payer;
        Real nominal;
        std::string indexed; // "null" if not given
    };

    std::string text(const std::exception& e) { return std::string("{\"error\": \"") + e.what() + "\"}"; }

}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"cases\": [\n";
    bool first = true;
    for (const Date& today : {Date(15, January, 2026), Date(17, January, 2026)}) {
        Settings::instance().evaluationDate() = today;
        const Handle<YieldTermStructure> forecast(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
        const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.025, Actual365Fixed()));
        const auto engine = ext::make_shared<BlackSwaptionEngine>(discount, 0.2);
        const Handle<SwaptionVolatilityStructure> vol(ext::make_shared<ConstantSwaptionVolatility>(
            today, TARGET(), ModifiedFollowing, 0.2, Actual365Fixed()));
        for (const auto& entry : indexes(forecast, discount)) {
            const IndexPtr& index = entry.second;
            const auto on = ext::dynamic_pointer_cast<OvernightIndexedSwapIndex>(index);
            const Date fixing = index->fixingCalendar().advance(today, 6 * Months);

            std::cout << (first ? "" : ",\n") << "    {\"name\": \"" << today.serialNumber() << "/" << entry.first
                      << "\", \"index\": \"" << entry.first << "\", \"today\": " << today.serialNumber()
                      << ", \"fixing_date\": " << fixing.serialNumber() << ",\n     \"fixing\": " << index->fixing(fixing)
                      << ",\n     \"maturity_dates\": [";
            // some of these swaps end on a weekend at the end of a month
            bool firstDate = true;
            for (Date d(28, April, 2026); d <= Date(30, April, 2026); ++d) {
                if (today.weekday() != Saturday && index->fixingCalendar().isBusinessDay(d)) {
                    std::cout << (firstDate ? "[" : ", [") << d.serialNumber() << ", "
                              << index->maturityDate(d).serialNumber() << "]";
                    firstDate = false;
                }
            }
            std::cout << "]"
                      << ",\n     \"underlying\": "
                      << (on != nullptr ? swap(*on->underlyingSwap(fixing)) : swap(*index->underlyingSwap(fixing)))
                      << ",\n     \"swaptions\": [";
            first = false;

            const std::vector<Choice> choices = {
                {"null", false, 0, true, 1.0, "null"},      {"null", true, 5, false, 100.0, "null"},
                {"0.025", false, 5, true, 250.0, "null"},   {"0.035", true, 0, false, 100.0, "true"},
                {"0.025", true, 0, true, 100.0, "false"},   {"0.025", true, -1, true, 100.0, "null"},
            };
            for (Size i = 0; i < choices.size(); ++i) {
                const Choice& c = choices[i];
                std::cout << (i == 0 ? "\n" : ",\n") << "      {\"strike\": " << c.strike
                          << ", \"by_date\": " << (c.byDate ? "true" : "false") << ", \"exercise\": " << c.exercise
                          << ", \"payer\": " << (c.payer ? "true" : "false") << ", \"nominal\": " << c.nominal
                          << ", \"indexed\": " << c.indexed << ",\n       \"expected\": ";
                try {
                    const Rate strike = c.strike == "null" ? Null<Rate>() : std::stod(c.strike);
                    MakeSwaption make = c.byDate ? MakeSwaption(index, fixing, strike)
                                                 : MakeSwaption(index, 6 * Months, strike);
                    make.withNominal(c.nominal).withUnderlyingType(c.payer ? Swap::Payer : Swap::Receiver);
                    make.withPricingEngine(engine);
                    if (c.exercise != 0)
                        make.withExerciseDate(fixing - c.exercise);
                    if (c.indexed != "null")
                        make.withIndexedCoupons(c.indexed == "true");
                    const ext::shared_ptr<Swaption> swaption = make;
                    std::ostringstream out;
                    out << std::setprecision(17) << "{\"npv\": " << swaption->NPV()
                        << ", \"exercise_date\": " << swaption->exercise()->lastDate().serialNumber()
                        << ", \"swap\": " << swap(*swaption->underlying()) << "}";
                    std::cout << out.str();
                } catch (std::exception& e) {
                    std::cout << text(e);
                }
                std::cout << "}";
            }

            std::cout << "],\n     \"cms\": ";
            try {
                const Date start = index->valueDate(fixing);
                const Date end = start + 1 * Years;
                const auto coupon = ext::make_shared<CmsCoupon>(end + 2, 100.0, start, end, 2, index, 1.5, 0.001);
                const auto pricer = ext::make_shared<LinearTsrPricer>(
                    vol, Handle<Quote>(ext::make_shared<SimpleQuote>(0.01)), discount);
                coupon->setPricer(pricer);
                std::ostringstream out;
                out << std::setprecision(17) << "{\"rate\": " << coupon->rate() << ", \"amount\": " << coupon->amount()
                    << ", \"swaplet\": " << pricer->swapletPrice() << ", \"caplet\": " << pricer->capletPrice(0.04)
                    << ", \"floorlet\": " << pricer->floorletPrice(0.02) << "}";
                std::cout << out.str();
            } catch (std::exception& e) {
                std::cout << text(e);
            }
            std::cout << "}";
        }
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
