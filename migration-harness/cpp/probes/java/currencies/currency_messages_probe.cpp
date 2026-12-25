// migration-harness/cpp/probes/currencies/currency_messages_probe.cpp
// What currencies, money and exchange rates refuse, their texts, and divisions by zero.

#include <ql/version.hpp>
#include <ql/currencies/all.hpp>
#include <ql/currencies/exchangeratemanager.hpp>
#include <ql/exchangerate.hpp>
#include <ql/money.hpp>
#include <ql/settings.hpp>
#include <functional>
#include <sstream>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    template <class T>
    std::string text(const T& t) {
        std::ostringstream s;
        s << t;
        return s.str();
    }
}

int main() {
    ReferenceWriter out("currencies/currency_messages", QL_VERSION, "currency_messages_probe");
    Settings::instance().evaluationDate() = Date(16, September, 2015);
    const auto call = [&](const std::string& name, const std::function<json()>& f) {
        json e;
        try {
            e = {{"value", f()}};
        } catch (const Error& error) {
            e = {{"message", error.what()}};
        }
        out.addCase(name, json::object(), e);
    };
    const Currency none;
    const EURCurrency eur;
    const USDCurrency usd;
    const JPYCurrency jpy;
    call("name", [&] { return none.name(); });
    call("code", [&] { return none.code(); });
    call("numeric code", [&] { return none.numericCode(); });
    call("symbol", [&] { return none.symbol(); });
    call("fraction symbol", [&] { return none.fractionSymbol(); });
    call("fractions per unit", [&] { return none.fractionsPerUnit(); });
    call("rounding", [&] { return none.rounding()(1.0); });
    call("triangulation currency", [&] { return none.triangulationCurrency().empty(); });
    call("minor unit codes", [&] { return none.minorUnitCodes().size(); });
    const Currency unnamed("", "", 0, "", "", 100, Rounding());
    call("unnamed, empty", [&] { return unnamed.empty(); });
    call("unnamed, code", [&] { return unnamed.code(); });
    call("unnamed, equal to an empty one", [&] { return unnamed == none; });
    call("unnamed, text", [&] { return text(unnamed); });

    for (const Real x : {100.0, 12.345, 1234567.891, 0.004, -7.5, 1e-7, 1e15}) {
        call("text of euros " + std::to_string(x), [&] { return text(Money(x, eur)); });
        call("text of yens " + std::to_string(x), [&] { return text(Money(x, jpy)); });
    }
    call("text of an amount without currency", [&] { return text(Money(1.0, none)); });
    call("amount divided by zero", [&] { return (Money(1.0, eur) / 0.0).value(); });
    call("ratio with zero", [&] { return Money(1.0, eur) / Money(0.0, eur); });
    call("ratio of zeros", [&] { return Money(0.0, eur) / Money(0.0, eur); });
    call("ratio of two currencies", [&] { return Money(1.0, eur) / Money(1.0, usd); });
    call("sum of two currencies", [&] { return (Money(1.0, eur) + Money(1.0, usd)).value(); });

    const ExchangeRate zero(eur, usd, 0.0), dollars(eur, usd, 1.1), yens(usd, jpy, 120.0), noYens(usd, jpy, 0.0);
    call("exchange with a rate of zero", [&] { return zero.exchange(Money(1.0, eur)).value(); });
    call("exchange back with a rate of zero", [&] { return zero.exchange(Money(1.0, usd)).value(); });
    call("exchange of another currency", [&] { return dollars.exchange(Money(1.0, jpy)).value(); });
    call("chain", [&] { return ExchangeRate::chain(dollars, yens).rate(); });
    call("exchange of another currency with a chain", [&] {
        return ExchangeRate::chain(dollars, yens).exchange(Money(1.0, GBPCurrency())).value();
    });
    call("chain with zero", [&] { return ExchangeRate::chain(ExchangeRate(usd, eur, 0.0), yens).rate(); });
    call("chain with zero the other way", [&] { return ExchangeRate::chain(dollars, ExchangeRate(jpy, usd, 0.0)).rate(); });
    call("chain with zero twice", [&] { return ExchangeRate::chain(dollars, ExchangeRate(jpy, eur, 0.0)).rate(); });
    call("chain of others", [&] { return ExchangeRate::chain(dollars, ExchangeRate(GBPCurrency(), jpy, 1.0)).rate(); });

    ExchangeRateManager& manager = ExchangeRateManager::instance();
    manager.add(ExchangeRate(eur, usd, 1.3), Date(1, January, 2014), Date(31, December, 2014));
    manager.add(ExchangeRate(eur, usd, 1.1), Date(1, January, 2015), Date(31, December, 2015));
    call("lookup today", [&] { return manager.lookup(eur, usd).rate(); });
    call("lookup of a null date", [&] { return manager.lookup(eur, usd, Date()).rate(); });
    call("lookup in 2014", [&] { return manager.lookup(eur, usd, Date(16, September, 2014)).rate(); });
    call("lookup in 2016", [&] { return manager.lookup(eur, usd, Date(16, September, 2016)).rate(); });
    call("direct lookup in 2016", [&] {
        return manager.lookup(eur, usd, Date(16, September, 2016), ExchangeRate::Direct).rate();
    });
    call("lookup without conversion", [&] { return manager.lookup(eur, jpy).rate(); });
    call("sum without base currency", [&] {
        Money::Settings::instance().conversionType() = Money::BaseCurrencyConversion;
        return (Money(1.0, eur) + Money(1.0, usd)).value();
    });
    call("sum in the base currency", [&] {
        Money::Settings::instance().baseCurrency() = eur;
        return text(Money(1.0, eur) + Money(1.0, usd));
    });
    call("sum with a conversion", [&] {
        Money::Settings::instance().conversionType() = Money::AutomatedConversion;
        return text(Money(1.0, usd) + Money(1.0, eur));
    });

    out.write();
    return 0;
}
