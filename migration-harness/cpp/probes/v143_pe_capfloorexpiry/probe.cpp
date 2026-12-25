// migration-harness/cpp/probes/v143_pe_capfloorexpiry/probe.cpp
//
// Pins the date from which BlackCapFloorEngine and BachelierCapFloorEngine
// measure the time to each fixing.
//
// It is the reference date of the volatility, not that of the discount curve.
// Built from a number or a quote the volatility is a ConstantOptionletVolatility
// with zero settlement days, so its reference date is the evaluation date and
// moves with it. The curve only decides which payments are over.
//
// The grid prices the same cap, floor and collar on curves dated before, on and
// after the evaluation date. The first optionlet fixes the day after the
// evaluation date, which is before the date of the spot curve. The rest covers
// an engine built on a volatility structure, what a change of the quote and of
// the evaluation date does to a priced cap, the at-the-money strike, and a
// seasoned cap whose past coupons may or may not have a fixing.
//
// A forward that C++ leaves at Null<Rate> is null here.
//
// Emits JSON on stdout; stored as references/v143/pe/capfloorexpiry.json.

#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/indexmanager.hpp>
#include <ql/instruments/capfloor.hpp>
#include <ql/instruments/makecapfloor.hpp>
#include <ql/pricingengines/capfloor/bacheliercapfloorengine.hpp>
#include <ql/pricingengines/capfloor/blackcapfloorengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionlet.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionletadapter.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

const Date kToday(15, January, 2024);
const Date kEffective(18, January, 2024); // fixes on 16 January
const Rate kCapRate = 0.03, kFloorRate = 0.025;

Handle<YieldTermStructure> curveAt(const Date& d) {
    return Handle<YieldTermStructure>(
        ext::make_shared<FlatForward>(d, 0.031, Actual365Fixed()));
}

Leg floatingLeg(const Handle<YieldTermStructure>& curve) {
    ext::shared_ptr<CapFloor> cap =
        MakeCapFloor(CapFloor::Cap, 2 * Years, ext::make_shared<Euribor3M>(curve), kCapRate)
            .withNominal(1.0e6)
            .withEffectiveDate(kEffective, false);
    return cap->floatingLeg();
}

ext::shared_ptr<CapFloor> instrument(CapFloor::Type type, const Leg& leg) {
    return ext::make_shared<CapFloor>(type, leg, std::vector<Rate>(1, kCapRate),
                                      std::vector<Rate>(1, kFloorRate));
}

std::string number(Real x) {
    if (x == Null<Real>())
        return "null";
    std::ostringstream out;
    out << std::setprecision(17) << x;
    return out.str();
}

std::string numbers(const std::vector<Real>& v) {
    std::string out = "[";
    for (Size i = 0; i < v.size(); ++i)
        out += (i ? ", " : "") + number(v[i]);
    return out + "]";
}

std::string results(const CapFloor& c) {
    std::string out = "{\"npv\": " + number(c.NPV());
    out += ", \"vega\": " + number(c.result<Real>("vega"));
    for (const char* tag : {"optionletsPrice", "optionletsVega", "optionletsDiscountFactor",
                            "optionletsAtmForward"})
        out += ", \"" + std::string(tag) + "\": " + numbers(c.result<std::vector<Real>>(tag));
    if (c.type() != CapFloor::Collar)
        out += ", \"optionletsStdDev\": " +
               numbers(c.result<std::vector<Real>>("optionletsStdDev"));
    return out + "}";
}

std::string outcome(const std::function<std::string()>& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        return "\"" + std::string(e.what()) + "\"";
    }
}

std::vector<std::pair<std::string, std::string>> entries;

void emit(const std::string& key, const std::string& value) {
    entries.emplace_back(key, value);
}

} // namespace

int main() {
    Settings::instance().evaluationDate() = kToday;
    const std::vector<std::pair<std::string, CapFloor::Type>> types = {
        {"cap", CapFloor::Cap}, {"floor", CapFloor::Floor}, {"collar", CapFloor::Collar}};

    // A) curve date x instrument x model
    const std::vector<std::pair<std::string, Date>> curves = {
        {"curve_10jan", Date(10, January, 2024)},
        {"curve_15jan", kToday},
        {"curve_17jan", Date(17, January, 2024)}};
    for (const auto& c : curves) {
        const auto curve = curveAt(c.second);
        const Leg leg = floatingLeg(curve);
        const std::vector<std::pair<std::string, ext::shared_ptr<PricingEngine>>> engines = {
            {"black", ext::make_shared<BlackCapFloorEngine>(curve, 0.20)},
            {"black_act360", ext::make_shared<BlackCapFloorEngine>(curve, 0.20, Actual360())},
            {"black_shifted",
             ext::make_shared<BlackCapFloorEngine>(curve, 0.15, Actual365Fixed(), 0.01)},
            {"bachelier", ext::make_shared<BachelierCapFloorEngine>(curve, 0.006)}};
        for (const auto& e : engines) {
            for (const auto& t : types) {
                const auto i = instrument(t.second, leg);
                i->setPricingEngine(e.second);
                emit(c.first + "_" + e.first + "_" + t.first, results(*i));
            }
            const CapFloor atm = MakeCapFloor(CapFloor::Cap, 2 * Years,
                                              ext::make_shared<Euribor3M>(curve))
                                     .withPricingEngine(e.second);
            emit(c.first + "_" + e.first + "_atm",
                 "{\"strike\": " + number(atm.capRates()[0]) + ", \"npv\": " + number(atm.NPV()) +
                     "}");
        }
    }

    // B) engines built on a volatility structure
    const auto spot = curveAt(Date(17, January, 2024));
    const Leg leg = floatingLeg(spot);
    const auto constant = [](Volatility v, VolatilityType type, Real shift) {
        return Handle<OptionletVolatilityStructure>(ext::make_shared<ConstantOptionletVolatility>(
            Date(10, January, 2024), TARGET(), Following, v, Actual365Fixed(), type, shift));
    };
    // strike-dependent, from the evaluation date
    const std::vector<Date> fixings = {Date(15, April, 2024), Date(15, October, 2024),
                                       Date(15, April, 2025), Date(15, October, 2025)};
    std::vector<std::vector<Handle<Quote>>> quotes(fixings.size());
    for (Size i = 0; i < fixings.size(); ++i)
        for (Size j = 0; j < 3; ++j)
            quotes[i].emplace_back(
                ext::make_shared<SimpleQuote>(0.25 - 0.01 * Real(i) - 0.02 * Real(j)));
    auto stripped = ext::make_shared<StrippedOptionlet>(
        0, TARGET(), Following, ext::make_shared<Euribor3M>(spot), fixings,
        std::vector<Rate>{0.02, 0.03, 0.04}, quotes, Actual365Fixed());
    auto adapter = ext::make_shared<StrippedOptionletAdapter>(stripped);
    adapter->enableExtrapolation();
    const Handle<OptionletVolatilityStructure> smile(adapter);

    for (const auto& t : types) {
        const auto price = [&](const ext::shared_ptr<PricingEngine>& engine) {
            const auto i = instrument(t.second, leg);
            i->setPricingEngine(engine);
            return results(*i);
        };
        emit("surface_black_" + t.first, price(ext::make_shared<BlackCapFloorEngine>(
                                             spot, constant(0.20, ShiftedLognormal, 0.0))));
        emit("surface_black_shifted_" + t.first,
             price(ext::make_shared<BlackCapFloorEngine>(
                 spot, constant(0.15, ShiftedLognormal, 0.01))));
        emit("surface_bachelier_" + t.first, price(ext::make_shared<BachelierCapFloorEngine>(
                                                 spot, constant(0.006, Normal, 0.0))));
        emit("surface_smile_" + t.first, price(ext::make_shared<BlackCapFloorEngine>(spot, smile)));
    }
    const auto constructed = [](const std::function<void()>& f) {
        return outcome([&f] {
            f();
            return std::string("\"ok\"");
        });
    };
    emit("construct_black_same_shift", constructed([&] {
             BlackCapFloorEngine e(spot, constant(0.15, ShiftedLognormal, 0.01), 0.01);
         }));
    emit("construct_black_other_shift", constructed([&] {
             BlackCapFloorEngine e(spot, constant(0.15, ShiftedLognormal, 0.01), 0.02);
         }));
    emit("construct_black_normal_vol",
         constructed([&] { BlackCapFloorEngine e(spot, constant(0.006, Normal, 0.0)); }));
    emit("construct_bachelier_lognormal_vol", constructed([&] {
             BachelierCapFloorEngine e(spot, constant(0.20, ShiftedLognormal, 0.0));
         }));

    // C) a priced cap follows the quote and the evaluation date
    {
        auto vol = ext::make_shared<SimpleQuote>(0.20);
        const auto cap = instrument(CapFloor::Cap, leg);
        cap->setPricingEngine(
            ext::make_shared<BlackCapFloorEngine>(spot, Handle<Quote>(vol)));
        emit("moving_before", results(*cap));
        vol->setValue(0.25);
        emit("moving_quote", results(*cap));
        Euribor3M(spot).addFixing(Date(16, January, 2024), 0.0391);
        Settings::instance().evaluationDate() = Date(5, February, 2024);
        emit("moving_date", results(*cap));
        IndexManager::instance().clearHistories();
    }

    // D) seasoned caps, on curves dated at the evaluation date
    {
        const Date dates[] = {Date(18, October, 2024), Date(1, November, 2024)};
        const std::string names[] = {"seasoned_18oct", "seasoned_1nov"};
        const Date fixingDates[] = {Date(16, July, 2024), Date(16, October, 2024)};
        const Rate fixingValues[] = {0.0368, 0.0322};
        for (Size i = 0; i < 2; ++i) {
            Settings::instance().evaluationDate() = dates[i];
            const auto curve = curveAt(dates[i]);
            const Leg seasoned = floatingLeg(curve);
            const auto price = [&](CapFloor::Type type) {
                return outcome([&] {
                    const auto c = instrument(type, seasoned);
                    c->setPricingEngine(ext::make_shared<BlackCapFloorEngine>(curve, 0.20));
                    return results(*c);
                });
            };
            emit(names[i] + "_no_fixings", price(CapFloor::Cap));
            // the last fixing only: enough on 1 November, one short on 18 October,
            // when the coupon paid that day is still looked at
            Euribor3M(curve).addFixing(fixingDates[1], fixingValues[1]);
            emit(names[i] + "_last_fixing", price(CapFloor::Cap));
            Euribor3M(curve).addFixing(fixingDates[0], fixingValues[0]);
            for (const auto& t : types)
                emit(names[i] + "_" + t.first, price(t.second));
            IndexManager::instance().clearHistories();
        }
    }

    std::cout << "{\n";
    for (Size i = 0; i < entries.size(); ++i)
        std::cout << "  \"" << entries[i].first << "\": " << entries[i].second
                  << (i + 1 < entries.size() ? ",\n" : "\n");
    std::cout << "}\n";
    return 0;
}
