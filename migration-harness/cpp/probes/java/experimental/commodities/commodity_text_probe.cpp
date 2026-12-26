// migration-harness/cpp/probes/java/experimental/commodities/commodity_text_probe.cpp
// How commodity types, quantities, costs, curves and indexes print, and the tables of costs, cash flows,
// positions and errors.

#include <ql/version.hpp>
#include <ql/currencies/america.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/experimental/commodities/commoditycashflow.hpp>
#include <ql/experimental/commodities/commoditycurve.hpp>
#include <ql/experimental/commodities/commodityindex.hpp>
#include <ql/experimental/commodities/commodityunitcost.hpp>
#include <ql/experimental/commodities/dateinterval.hpp>
#include <ql/experimental/commodities/energycommodity.hpp>
#include <ql/experimental/commodities/paymentterm.hpp>
#include <ql/experimental/commodities/petroleumunitsofmeasure.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <sstream>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const Date today(16, September, 2015);

    template <class T>
    std::string text(const T& value) {
        try {
            std::ostringstream out;
            out << value;
            return out.str();
        } catch (const std::exception& e) {
            return std::string("error: ") + e.what();
        }
    }

    ext::shared_ptr<CommodityCurve> curve(const std::string& name, const Currency& currency, const UnitOfMeasure& unit) {
        return ext::make_shared<CommodityCurve>(name, NullCommodityType(), currency, unit, TARGET(),
                                                std::vector<Date>{today, today + 90}, std::vector<Real>{30.0, 35.0}, Actual365Fixed());
    }

    CommodityIndex index(const Currency& currency, const ext::shared_ptr<CommodityCurve>& forward) {
        return CommodityIndex("oil", NullCommodityType(), currency, BarrelUnitOfMeasure(), TARGET(), 10.0, forward, nullptr, 0);
    }
}

int main() {
    ReferenceWriter out("experimental/commodities/commodity_text", QL_VERSION, "commodity_text_probe");
    const USDCurrency usd;
    const EURCurrency eur;
    const BarrelUnitOfMeasure barrel;
    const NullCommodityType type;

    const auto plain = curve("plain", usd, barrel), basis = curve("basis", usd, barrel), nameless = curve("nameless", Currency(), barrel);
    basis->setBasisOfCurve(plain);
    const auto second = curve("second", usd, barrel);
    second->setBasisOfCurve(basis);
    out.addCase("curves", json::object(), {text(*plain), text(*basis), text(*second), text(*nameless)});
    out.addCase("indexes", json::object(),
                {text(index(usd, nullptr)), text(index(eur, plain)), text(index(usd, second)), text(index(Currency(), nullptr)),
                 text(index(usd, nameless))});

    json quantities = json::array(), costs = json::array();
    for (Real amount : {0.0, 1000.0, 1234567.0, 0.1234567, -2.5}) {
        quantities.push_back(text(Quantity(type, barrel, amount)));
        costs.push_back(text(CommodityUnitCost(Money(amount, usd), barrel)));
    }
    costs.push_back(text(CommodityUnitCost(Money(1.0, Currency()), barrel)));
    out.addCase("quantities", json::object(), quantities);
    out.addCase("unit costs", json::object(), costs);
    out.addCase("types", json::object(),
                {text(CommodityType()), text(type), text(CommodityType("HO", "Heating Oil")), text(UnitOfMeasure()), text(barrel),
                 text(PaymentTerm()), text(PaymentTerm("30 days", PaymentTerm::TradeDate, 30, TARGET())), text(DateInterval()),
                 text(DateInterval(today, today + 30))});

    const std::vector<SecondaryCostAmounts> amounts = {
        {},
        {{"transport", Money(1234.567, usd)}, {"agent", Money(-7.005, usd)}},
        {{"b", Money(1.0, usd)}, {"a", Money(2.0, eur)}, {"a name of more than twenty-eight letters", Money(12345678901.25, usd)}},
        {{"a", Money(1.0, Currency())}}};
    for (Size i = 0; i < amounts.size(); ++i)
        out.addCase("costs " + std::to_string(i), json::object(), text(amounts[i]));

    const auto flow = [&](Real discounted, Real undiscounted) {
        return ext::make_shared<CommodityCashFlow>(today, Money(discounted, usd), Money(undiscounted, usd), Money(discounted, eur),
                                                   Money(undiscounted, eur), 0.9, 0.8, true);
    };
    const std::vector<CommodityCashFlows> flows = {
        {},
        {{today + 60, flow(99.995, 101.5)}, {today, flow(-1234567.891, -1234568.0)}},
        {{Date(1, January, 2020), flow(12345678901234567.0, 0.0)}}};
    for (Size i = 0; i < flows.size(); ++i)
        out.addCase("cash flows " + std::to_string(i), json::object(), text(flows[i]));

    EnergyDailyPosition closed(today, 30.1234567, 31.0, false), open(today + 1, 1234567.5, -0.25, true);
    closed.quantityAmount = 1000.0;
    closed.riskDelta = 12.345;
    open.quantityAmount = 123456789.125;
    open.riskDelta = -5.0;
    out.addCase("positions 0", json::object(), text(EnergyDailyPositions()));
    out.addCase("positions 1", json::object(), text(EnergyDailyPositions{{today + 1, open}, {today, closed}}));

    out.addCase("errors 0", json::object(), text(PricingErrors()));
    out.addCase("errors 1", json::object(),
                text(PricingErrors{PricingError(PricingError::Info, "a", ""), PricingError(PricingError::Warning, "b", "why"),
                                   PricingError(PricingError::Error, "c", "how"), PricingError(PricingError::Fatal, "d", "")}));
    out.write();
    return 0;
}
