// migration-harness/cpp/probes/instruments/forward_rate_agreement_probe.cpp
// Forward rate agreements before, on and after their value date, and the settings that decide whether an event of the
// evaluation date has occurred.

#include <ql/version.hpp>
#include <functional>
#include <ql/event.hpp>
#include <ql/experimental/varianceoption/varianceoption.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/forwardrateagreement.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json get(const std::function<json()>& f) {
        try {
            return f();
        } catch (const std::exception&) {
            return "error";
        }
    }
}

int main() {
    ReferenceWriter out("instruments/forward_rate_agreement", QL_VERSION, "forward_rate_agreement_probe");
    const Date start(15, May, 2026), valueDate(19, November, 2026);
    Settings::instance().evaluationDate() = start;

    const Handle<YieldTermStructure> forecast(ext::make_shared<FlatForward>(start, 0.03, Actual365Fixed()));
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(start, 0.02, Actual365Fixed()));
    const auto index = ext::make_shared<Euribor3M>(forecast);
    index->addFixing(index->fixingDate(valueDate), 0.0333);

    const auto make = [&](const std::string& maturity, Position::Type type, Real strike, Real notional,
                          const Handle<YieldTermStructure>& curve) {
        if (maturity == "index")
            return ext::make_shared<ForwardRateAgreement>(index, valueDate, type, strike, notional, curve);
        const Date d = maturity == "saturday" ? Date(20, February, 2027)
                                              : (maturity == "same" ? valueDate : Date(31, May, 2027));
        return ext::make_shared<ForwardRateAgreement>(index, valueDate, d, type, strike, notional, curve);
    };

    for (const std::string maturity : {"index", "saturday", "may"})
        for (const Position::Type type : {Position::Long, Position::Short})
            for (const bool ownCurve : {true, false}) {
                json results = json::object();
                for (const Date& today : {start, Date(17, November, 2026), Date(18, November, 2026), valueDate,
                                          Date(20, November, 2026)})
                    for (const bool include : {false, true}) {
                        Settings::instance().evaluationDate() = today;
                        Settings::instance().includeReferenceDateEvents() = include;
                        const auto fra =
                            make(maturity, type, 0.025, 1000000.0, ownCurve ? discount : Handle<YieldTermStructure>());
                        const bool expired = fra->isExpired();
                        json r = {{"isExpired", expired},
                                  {"NPV", get([&] { return fra->NPV(); })},
                                  {"forwardRate", get([&] { return fra->forwardRate().rate(); })},
                                  {"fixingDate", fra->fixingDate().serialNumber()}};
                        // C++ leaves the amount of an expired agreement undefined
                        if (!expired)
                            r["amount"] = get([&] { return fra->amount(); });
                        results[std::to_string(today.serialNumber()) + (include ? "/included" : "/excluded")] = r;
                    }
                out.addCase(maturity + (type == Position::Long ? "/long" : "/short") + (ownCurve ? "/own" : "/index"),
                            json{{"maturity", maturity}, {"long", type == Position::Long}, {"ownCurve", ownCurve}},
                            results);
            }
    out.addCase("noNotional", json::object(),
                get([&] { return make("may", Position::Long, 0.02, 0.0, discount)->isExpired(); }));
    out.addCase("noPeriod", json::object(),
                get([&] { return make("same", Position::Long, 0.02, 1.0, discount)->isExpired(); }));

    Settings::instance().evaluationDate() = start;
    json events = json::object();
    for (const int include : {-1, 0, 1})
        for (const bool setting : {false, true})
            for (const int days : {-1, 0, 1}) {
                Settings::instance().includeReferenceDateEvents() = setting;
                const detail::simple_event event(start + days);
                const ext::optional<bool> flag = include < 0 ? ext::optional<bool>() : ext::optional<bool>(include == 1);
                VarianceOption option(ext::make_shared<PlainVanillaPayoff>(Option::Call, 0.05), 1.0, start - 100,
                                      start + days);
                events[std::to_string(include) + (setting ? "/included/" : "/excluded/") + std::to_string(days)] = {
                    event.hasOccurred(Date(), flag), event.hasOccurred(start, flag), option.isExpired()};
            }
    out.addCase("events", json::object(), events);
    out.write();
}
