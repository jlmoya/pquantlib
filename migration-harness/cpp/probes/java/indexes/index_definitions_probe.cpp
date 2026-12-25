// migration-harness/cpp/probes/indexes/index_definitions_probe.cpp
// The definition of every interest-rate index class, and the dates it gives over 2026 and 2027.

#include <ql/version.hpp>
#include <ql/currency.hpp>
#include <ql/indexes/all.hpp>
#include <ql/settings.hpp>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json describe(const InterestRateIndex& index) {
        json j{{"name", index.name()},
               {"family", index.familyName()},
               {"tenor_length", index.tenor().length()},
               {"tenor_unit", int(index.tenor().units())},
               {"fixing_days", index.fixingDays()},
               {"currency", index.currency().code()},
               {"calendar", index.fixingCalendar().name()},
               {"day_counter", index.dayCounter().name()}};
        const auto* ibor = dynamic_cast<const IborIndex*>(&index);
        const auto* swap = dynamic_cast<const SwapIndex*>(&index);
        if (ibor != nullptr) {
            j["convention"] = int(ibor->businessDayConvention());
            j["end_of_month"] = ibor->endOfMonth();
        }
        if (swap != nullptr) {
            j["fixed_tenor_length"] = swap->fixedLegTenor().length();
            j["fixed_tenor_unit"] = int(swap->fixedLegTenor().units());
            j["convention"] = int(swap->fixedLegConvention());
            j["ibor_index"] = swap->iborIndex()->name();
        }
        // one character per day: is it a valid fixing date?
        std::string valid;
        // for every fourth valid day: days to the value date, from there to maturity, and from there back to the fixing
        std::ostringstream dates;
        int n = 0;
        for (Date d(1, January, 2026); d <= Date(31, December, 2027); ++d) {
            const bool ok = index.isValidFixingDate(d);
            valid += ok ? '1' : '0';
            if (ok && n++ % 4 == 0) {
                const Date value = index.valueDate(d);
                dates << (value - d);
                if (swap == nullptr)
                    dates << ':' << (index.maturityDate(value) - value);
                dates << ':' << (value - index.fixingDate(value)) << ' ';
            }
        }
        j["valid"] = valid;
        j["dates"] = dates.str();
        return j;
    }
}

int main() {
    ReferenceWriter out("indexes/index_definitions", QL_VERSION, "index_definitions_probe");
    Settings::instance().evaluationDate() = Date(15, January, 2026);

    const auto add = [&](const std::string& cls, const std::string& args, const json& inputs,
                         const std::function<ext::shared_ptr<InterestRateIndex>()>& make) {
        json in = inputs;
        in["class"] = cls;
        json expected;
        try {
            expected = describe(*make());
        } catch (const Error& e) {
            expected = json{{"error", e.what()}};
        }
        out.addCase(cls + args, in, expected);
    };

#define PLAIN(C) add(#C, "", json{{"kind", "plain"}}, [] { return ext::make_shared<C>(); });
#define TENOR(C)                                                                                                       \
    for (const Period& p : {1 * Days, 1 * Weeks, 1 * Months, 6 * Months, 1 * Years})                                   \
        add(#C, "/" + std::to_string(p.length()) + "DWMY"[int(p.units())],                                             \
            json{{"kind", "tenor"}, {"length", p.length()}, {"unit", int(p.units())}},                                 \
            [&] { return ext::make_shared<C>(p); });
#define DAILY(C)                                                                                                       \
    for (Natural days : {0, 1})                                                                                        \
        add(#C, "/" + std::to_string(days), json{{"kind", "daily"}, {"settlement_days", days}},                        \
            [&] { return ext::make_shared<C>(days); });
#define SWAP(C)                                                                                                        \
    for (const Period& p : {1 * Years, 10 * Years})                                                                    \
        add(#C, "/" + std::to_string(p.length()) + "Y",                                                                \
            json{{"kind", "tenor"}, {"length", p.length()}, {"unit", int(p.units())}},                                 \
            [&] { return ext::make_shared<C>(p); });

    PLAIN(Aonia) PLAIN(BMAIndex) PLAIN(Bbsw1M) PLAIN(Bbsw2M) PLAIN(Bbsw3M) PLAIN(Bbsw4M) PLAIN(Bbsw5M) PLAIN(Bbsw6M)
    PLAIN(Bibor1M) PLAIN(Bibor1Y) PLAIN(Bibor2M) PLAIN(Bibor3M) PLAIN(Bibor6M) PLAIN(BiborSW) PLAIN(Bkbm1M)
    PLAIN(Bkbm2M) PLAIN(Bkbm3M) PLAIN(Bkbm4M) PLAIN(Bkbm5M) PLAIN(Bkbm6M) PLAIN(CADLiborON) PLAIN(Cdi) PLAIN(Corra)
    PLAIN(Destr) PLAIN(EURLibor1M) PLAIN(EURLibor1Y) PLAIN(EURLibor3M) PLAIN(EURLibor6M) PLAIN(EURLiborON) PLAIN(Eonia)
    PLAIN(Estr) PLAIN(Euribor1M) PLAIN(Euribor1W) PLAIN(Euribor1Y) PLAIN(Euribor3M) PLAIN(Euribor6M) PLAIN(FedFunds)
    PLAIN(GBPLiborON) PLAIN(Kofr) PLAIN(Nzocr) PLAIN(Saron) PLAIN(Shir) PLAIN(Sofr) PLAIN(Sonia) PLAIN(Swestr)
    PLAIN(Tonar) PLAIN(USDLiborON) PLAIN(Zaronia)
    TENOR(AUDLibor) TENOR(Bbsw) TENOR(Bibor) TENOR(Bkbm) TENOR(CADLibor) TENOR(CHFLibor) TENOR(Cdor) TENOR(DKKLibor)
    TENOR(EURLibor) TENOR(Euribor) TENOR(Euribor365) TENOR(GBPLibor) TENOR(JPYLibor) TENOR(Jibar) TENOR(Mosprime)
    TENOR(NZDLibor) TENOR(Nibor) TENOR(Pribor) TENOR(Robor) TENOR(SEKLibor) TENOR(Shibor) TENOR(THBFIX) TENOR(TRLibor)
    TENOR(Tibor) TENOR(USDLibor) TENOR(Wibor) TENOR(Zibor)
    DAILY(DailyTenorCHFLibor) DAILY(DailyTenorEURLibor) DAILY(DailyTenorGBPLibor) DAILY(DailyTenorJPYLibor)
    DAILY(DailyTenorUSDLibor)
    SWAP(ChfLiborSwapIsdaFix) SWAP(EurLiborSwapIfrFix) SWAP(EurLiborSwapIsdaFixA) SWAP(EurLiborSwapIsdaFixB)
    SWAP(EuriborSwapIfrFix) SWAP(EuriborSwapIsdaFixA) SWAP(EuriborSwapIsdaFixB) SWAP(GbpLiborSwapIsdaFix)
    SWAP(JpyLiborSwapIsdaFixAm) SWAP(JpyLiborSwapIsdaFixPm) SWAP(UsdLiborSwapIsdaFixAm) SWAP(UsdLiborSwapIsdaFixPm)
    out.write();
    return 0;
}
