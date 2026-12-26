// migration-harness/cpp/probes/java/experimental/commodities/energy_commodities_probe.cpp
// Energy futures and swaps: values, warnings, refusals and what makes them calculate again.

#include <ql/version.hpp>
#include <ql/currencies/america.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/currencies/exchangeratemanager.hpp>
#include <ql/instruments/swap.hpp>
#include <ql/experimental/commodities/commoditypricinghelpers.hpp>
#include <ql/experimental/commodities/commoditysettings.hpp>
#include <ql/experimental/commodities/energybasisswap.hpp>
#include <ql/experimental/commodities/energyfuture.hpp>
#include <ql/experimental/commodities/energyvanillaswap.hpp>
#include <ql/experimental/commodities/petroleumunitsofmeasure.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <sstream>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json outcome(const std::function<json()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    const Date today(18, March, 2020);

    ext::shared_ptr<CommodityCurve> curve(const std::string& name, bool filled = true) {
        if (!filled)
            return ext::make_shared<CommodityCurve>(name, NullCommodityType(), USDCurrency(), BarrelUnitOfMeasure(), TARGET(), Actual365Fixed());
        return ext::make_shared<CommodityCurve>(name, NullCommodityType(), USDCurrency(), BarrelUnitOfMeasure(), TARGET(),
                                                std::vector<Date>{Date(16, March, 2020), Date(19, March, 2020), Date(15, September, 2020)},
                                                std::vector<Real>{30.0, 35.0, 40.0}, Actual365Fixed());
    }

    ext::shared_ptr<CommodityIndex> oil(const std::string& name, const std::vector<Real>& fixings, const Currency& currency = USDCurrency(),
                                          bool filled = true) {
        const auto result =
            ext::make_shared<CommodityIndex>(name, NullCommodityType(), currency, BarrelUnitOfMeasure(), TARGET(), 10.0, curve(name + " forward", filled), nullptr, 0);
        // a negative number stands for a day without a fixing
        for (Size i = 0; i < fixings.size(); ++i)
            if (fixings[i] >= 0.0)
                result->addFixing(Date(16, March, 2020) + Integer(i), fixings[i], true);
        return result;
    }

    json errors(const Commodity& instrument) {
        json result = json::array();
        for (const auto& e : instrument.pricingErrors()) {
            std::ostringstream out;
            out << e;
            result.push_back(out.str());
        }
        return result;
    }

    json costs(const Commodity& instrument) {
        json result = json::object();
        for (const auto& c : instrument.secondaryCostAmounts())
            result[c.first] = c.second.value();
        return result;
    }

    json priced(const Commodity& instrument) {
        const json value = outcome([&]() -> json { return instrument.NPV(); });
        return {{"npv", value}, {"errors", errors(instrument)}, {"costs", costs(instrument)}};
    }

    PricingPeriods periods(Real amount = 1000.0) {
        const Quantity quantity(NullCommodityType(), BarrelUnitOfMeasure(), amount);
        return {ext::make_shared<PricingPeriod>(Date(15, March, 2020), Date(17, March, 2020), Date(19, March, 2020), quantity),
                ext::make_shared<PricingPeriod>(Date(18, March, 2020), Date(20, March, 2020), Date(31, March, 2020), quantity)};
    }

    json listed(const PricingPeriods& p) {
        json result = json::array();
        for (const auto& i : p)
            result.push_back({i->startDate().serialNumber(), i->endDate().serialNumber(), i->paymentDate().serialNumber(), i->quantity().amount()});
        return result;
    }

    // an energy commodity that is priced by an engine
    class Tank : public EnergyCommodity {
      public:
        Tank() : EnergyCommodity(NullCommodityType(), nullptr) {}
        bool isExpired() const override { return false; }
        Quantity quantity() const override { return Quantity(NullCommodityType(), BarrelUnitOfMeasure(), 3.0); }
    };
    template <class Base>
    class TankEngine : public Base {
        void calculate() const override {
            this->results_.value = 12.5;
            this->results_.errorEstimate = 0.25;
            this->results_.additionalResults["level"] = Real(0.75);
        }
    };
    struct OtherEngine : GenericEngine<EnergyCommodity::arguments, Instrument::results> {};
    struct WrongEngine : GenericEngine<Swap::arguments, EnergyCommodity::results> {};

    json stored(const ext::shared_ptr<PricingEngine>& engine) {
        Tank tank;
        if (engine)
            tank.setPricingEngine(engine);
        return outcome([&]() -> json { return {tank.NPV(), tank.errorEstimate(), tank.result<Real>("level")}; });
    }
}

int main() {
    ReferenceWriter out("experimental/commodities/energy_commodities", QL_VERSION, "energy_commodities_probe");
    Settings::instance().evaluationDate() = today;
    CommoditySettings::instance().currency() = USDCurrency();
    CommoditySettings::instance().unitOfMeasure() = BarrelUnitOfMeasure();
    ExchangeRateManager::instance().add(ExchangeRate(EURCurrency(), USDCurrency(), 1.1));
    ExchangeRateManager::instance().add(ExchangeRate(EURCurrency(), GBPCurrency(), 0.9));

    const NullCommodityType type;
    const BarrelUnitOfMeasure barrel;
    const USDCurrency usd;
    const GBPCurrency gbp;
    const Quantity quantity(type, barrel, 1000.0);
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.01, Actual365Fixed())),
        other(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));

    const auto secondary = ext::make_shared<SecondaryCosts>();
    (*secondary)["transport"] = CommodityUnitCost(Money(gbp, 0.1), barrel);
    (*secondary)["agent"] = Money(EURCurrency(), 7.0);
    (*secondary)["insurance"] = CommodityUnitCost(Money(usd, 0.002), GallonUnitOfMeasure());
    (*secondary)["free"] = CommodityUnitCost(Money(CHFCurrency(), 0.0), LitreUnitOfMeasure());
    const auto wrong = ext::make_shared<SecondaryCosts>(), unknown = ext::make_shared<SecondaryCosts>();
    (*wrong)["agent"] = Money(CHFCurrency(), 7.0);
    (*unknown)["transport"] = CommodityUnitCost(Money(usd, 0.1), MTUnitOfMeasure());

    const auto future = [&](const ext::shared_ptr<CommodityIndex>& i, const ext::shared_ptr<SecondaryCosts>& c, Real price = 28.0) {
        return EnergyFuture(-1, quantity, CommodityUnitCost(Money(usd, price), barrel), i, type, c);
    };
    const auto vanilla = [&](bool payer, const ext::shared_ptr<CommodityIndex>& i, const ext::shared_ptr<SecondaryCosts>& c, Real amount = 1000.0,
                             const Currency& receive = USDCurrency()) {
        return EnergyVanillaSwap(payer, TARGET(), Money(usd, 30.0), barrel, i, usd, receive, periods(amount), type, c, discount, other, discount);
    };
    const auto basis = [&](bool toPay, const ext::shared_ptr<CommodityIndex>& pay, const ext::shared_ptr<CommodityIndex>& receive,
                           const ext::shared_ptr<SecondaryCosts>& c) {
        return EnergyBasisSwap(TARGET(), pay, pay, receive, toPay, usd, usd, periods(), CommodityUnitCost(Money(usd, 0.5), barrel), type, c, discount, other,
                               discount);
    };

    out.addCase("future", json::object(),
                {{"fixed", priced(future(oil("f1", {30.0, 31.0, 32.0}), secondary))},
                 {"in pounds", priced(future(oil("f2", {30.0, 31.0, 32.0}, gbp), nullptr))},
                 {"old quotes", priced(future(oil("f3", {30.0}), nullptr))},
                 {"no quote today", priced(future(oil("f4", {30.0, 31.0}), nullptr))},
                 {"no quotes", priced(future(oil("f5", {}), nullptr))},
                 {"no exchange rate", priced(future(oil("f6", {30.0, 31.0, 32.0}), wrong))},
                 {"no conversion", priced(future(oil("f7", {30.0, 31.0, 32.0}), unknown))}});

    out.addCase("vanilla swap", json::object(),
                {{"payer", priced(vanilla(true, oil("v1", {30.0, 31.0, 32.0, 33.0, 34.0}), secondary))},
                 {"receiver", priced(vanilla(false, oil("v2", {30.0, 31.0, 32.0, 33.0, 34.0}), nullptr))},
                 {"in pounds", priced(vanilla(true, oil("v3", {30.0, 31.0, 32.0}), nullptr, 1000.0, gbp))},
                 {"old quotes", priced(vanilla(true, oil("v4", {30.0}), nullptr))},
                 {"worthless", priced(vanilla(true, oil("v5", {30.0, 0.0, 32.0}), nullptr))},
                 {"a day without a quote", priced(vanilla(true, oil("v6", {30.0, -1.0, 32.0}), nullptr))},
                 {"no quotes", priced(vanilla(true, oil("v7", {}), nullptr))},
                 {"nothing", priced(vanilla(true, oil("v8", {}, usd, false), nullptr))},
                 {"no exchange rate", priced(vanilla(true, oil("v9", {30.0, 31.0, 32.0}), wrong))},
                 {"nothing to deliver", priced(vanilla(true, oil("v10", {30.0, 31.0, 32.0}), nullptr, 0.0))}});

    const auto full = oil("b0", {30.0, 31.0, 32.0, 33.0, 34.0});
    out.addCase("basis swap", json::object(),
                {{"to pay", priced(basis(true, oil("b1", {30.0, 30.0, 31.0, 33.0, 34.0}), full, secondary))},
                 {"to receive", priced(basis(false, oil("b2", {30.0, 30.0, 31.0, 33.0, 34.0}), full, nullptr))},
                 {"old quotes", priced(basis(true, oil("b3", {30.0}), oil("b4", {29.0}), nullptr))},
                 {"worthless", priced(basis(true, oil("b5", {30.0, 0.0, 31.0}), oil("b6", {0.0, 30.0, 31.0}), nullptr))},
                 {"nothing to pay", priced(basis(true, oil("b7", {30.0, -1.0, 31.0}), full, nullptr))},
                 {"nothing to receive", priced(basis(true, full, oil("b8", {30.0, -1.0, 31.0}), nullptr))},
                 {"no quotes", priced(basis(true, full, oil("b9", {}), nullptr))},
                 {"nothing", priced(basis(true, full, oil("b10", {}, usd, false), nullptr))}});

    const auto watched = oil("w", {30.0, 31.0, 32.0, 33.0, 34.0}), still = oil("s", {30.0, 31.0, 32.0, 33.0, 34.0});
    const auto f = future(watched, nullptr);
    const auto v = vanilla(true, watched, nullptr);
    const auto b = basis(true, still, watched, nullptr);
    json values = json::array();
    const auto record = [&] { values.push_back({f.NPV(), v.NPV(), b.NPV()}); };
    record();
    watched->addFixing(today, 36.0, true);
    record();
    Settings::instance().evaluationDate() = Date(17, March, 2020);
    record();
    Settings::instance().evaluationDate() = today;
    out.addCase("calculated again", json::object(), {{"values", values}});

    const Calendar target = TARGET();
    const PaymentTerm term("five days", PaymentTerm::PricingDate, 5, target);
    const auto created = [&](EnergyCommodity::DeliverySchedule schedule, EnergyCommodity::QuantityPeriodicity periodicity) {
        return outcome([&]() -> json {
            PricingPeriods result;
            CommodityPricingHelper::createPricingPeriods(Date(31, January, 2020), Date(15, April, 2020), quantity, schedule, periodicity, term, result);
            return listed(result);
        });
    };
    out.addCase("periods", json::object(),
                {{"monthly", created(EnergyCommodity::Monthly, EnergyCommodity::PerMonth)},
                 {"daily", created(EnergyCommodity::Daily, EnergyCommodity::PerDay)},
                 {"weekly", created(EnergyCommodity::Weekly, EnergyCommodity::PerWeek)},
                 {"monthly per day", created(EnergyCommodity::Monthly, EnergyCommodity::PerDay)},
                 {"daily per month", created(EnergyCommodity::Daily, EnergyCommodity::PerMonth)}});
    out.addCase("own engine", json::object(),
                {{"priced", stored(ext::make_shared<TankEngine<EnergyCommodity::engine>>())},
                 {"no engine", stored(nullptr)},
                 {"other results", stored(ext::make_shared<TankEngine<OtherEngine>>())},
                 {"other arguments", stored(ext::make_shared<TankEngine<WrongEngine>>())}});
    out.write();
    return 0;
}
