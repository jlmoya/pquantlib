// migration-harness/cpp/probes/currencies/empty_currency_probe.cpp
// Currencies without data, the money made of them, and swaps in currencies that have no default conventions.

#include <ql/version.hpp>
#include <functional>
#include <sstream>
#include <ql/currencies/america.hpp>
#include <ql/currencies/asia.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/currencies/exchangeratemanager.hpp>
#include <ql/exchangerate.hpp>
#include <ql/indexes/iborindex.hpp>
#include <ql/instruments/makevanillaswap.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/money.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json results = json::object();

    template <class F>
    void call(const std::string& name, const F& f) {
        try {
            results[name] = f();
        } catch (const std::exception&) {
            results[name] = "error";
        }
    }

    template <class T>
    std::string text(const T& t) {
        std::ostringstream s;
        s << t;
        return s.str();
    }
}

int main() {
    ReferenceWriter out("currencies/empty_currency", QL_VERSION, "empty_currency_probe");
    const Currency none;
    const Currency usd = USDCurrency();
    call("empty", [&] { return none.empty(); });
    call("name", [&] { return none.name(); });
    call("code", [&] { return none.code(); });
    call("numericCode", [&] { return none.numericCode(); });
    call("symbol", [&] { return none.symbol(); });
    call("fractionSymbol", [&] { return none.fractionSymbol(); });
    call("fractionsPerUnit", [&] { return none.fractionsPerUnit(); });
    call("rounding", [&] { return none.rounding()(1.234); });
    call("triangulationCurrency", [&] { return none.triangulationCurrency().empty(); });
    call("text", [&] { return text(none); });
    call("equal to an empty one", [&] { return none == Currency(); });
    call("equal to another", [&] { return none == usd; });
    call("another equal to it", [&] { return usd == none; });
    call("triangulation of USD", [&] { return text(usd.triangulationCurrency()); });
    call("triangulation of ATS", [&] { return text(ATSCurrency().triangulationCurrency()); });

    call("money/value", [] { return Money().value(); });
    call("money/currency", [] { return text(Money().currency()); });
    call("money/rounded", [] { return Money().rounded().value(); });
    call("money/text", [] { return text(Money()); });
    call("money/negative", [] { return (-Money(2.0, Currency())).value(); });
    call("money/times", [] { return (Money(2.0, Currency()) * 3.0).value(); });
    const Money amount(2.0, none), dollars(5.0, usd);
    const std::vector<Money::ConversionType> types = {Money::NoConversion, Money::BaseCurrencyConversion,
                                                      Money::AutomatedConversion};
    for (Size i = 0; i < 4; ++i) {
        const std::string s = "money/" + std::to_string(i) + "/";
        // the first time with the settings as they come
        if (i > 0)
            Money::Settings::instance().conversionType() = types[i - 1];
        call(s + "sum of empty ones", [&] { return (amount + Money(3.0, Currency())).value(); });
        call(s + "sum", [&] { return (amount + dollars).value(); });
        call(s + "sum the other way", [&] { return (dollars + amount).value(); });
        call(s + "ratio of empty ones", [&] { return amount / Money(4.0, Currency()); });
        call(s + "less", [&] { return amount < dollars; });
        call(s + "equal", [&] { return amount == dollars; });
        call(s + "two currencies", [&] { return (dollars + Money(1.0, EURCurrency())).value(); });
    }
    Money::Settings::instance().conversionType() = Money::NoConversion;

    const ExchangeRate rate(none, usd, 1.5);
    call("rate/exchange empty", [&] { return rate.exchange(amount).value(); });
    call("rate/exchange dollars", [&] { return rate.exchange(dollars).value(); });
    call("rate/exchange others", [&] { return rate.exchange(Money(1.0, EURCurrency())).value(); });
    call("rate/lookup", [&] { return ExchangeRateManager::instance().lookup(none, usd).rate(); });
    call("rate/lookup the other way", [&] { return ExchangeRateManager::instance().lookup(usd, none).rate(); });
    call("rate/lookup empty", [&] { return ExchangeRateManager::instance().lookup(none, none).rate(); });
    call("rate/add", [&] {
        ExchangeRateManager::instance().add(rate);
        return true;
    });

    const Date today(15, January, 2026);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const std::vector<std::pair<std::string, Currency>> currencies = {
        {"none", none}, {"NOK", NOKCurrency()}, {"THB", THBCurrency()}, {"HKD", HKDCurrency()}, {"EUR", EURCurrency()}};
    for (const auto& c : currencies) {
        const auto index = ext::make_shared<IborIndex>("test", 6 * Months, 2, c.second, TARGET(), ModifiedFollowing,
                                                       false, Actual360(), curve);
        call("swap/" + c.first + "/defaults", [&] {
            const ext::shared_ptr<VanillaSwap> swap = MakeVanillaSwap(5 * Years, index);
            return swap->fixedRate();
        });
        call("swap/" + c.first + "/tenor", [&] {
            const ext::shared_ptr<VanillaSwap> swap = MakeVanillaSwap(5 * Years, index).withFixedLegTenor(1 * Years);
            return swap->fixedRate();
        });
        call("swap/" + c.first + "/tenor and day count", [&] {
            const ext::shared_ptr<VanillaSwap> swap = MakeVanillaSwap(5 * Years, index)
                                                          .withFixedLegTenor(1 * Years)
                                                          .withFixedLegDayCount(Actual365Fixed());
            return swap->fixedRate();
        });
    }
    out.addCase("calls", json::object(), results);
    out.write();
    return 0;
}
