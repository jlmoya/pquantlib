// migration-harness/cpp/probes/instruments/expiry_probe.cpp
//
// Whether instruments whose last date is yesterday, today or tomorrow are expired, with the default settings and with
// Settings::includeReferenceDateEvents.

#include <ql/version.hpp>
#include "../common.hpp"

#include <ql/exercise.hpp>
#include <ql/experimental/finitedifferences/vanillavppoption.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/instruments/basketoption.hpp>
#include <ql/instruments/bondforward.hpp>
#include <ql/instruments/bonds/zerocouponbond.hpp>
#include <ql/instruments/overnightindexfuture.hpp>
#include <ql/instruments/twoassetbarrieroption.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/instruments/vanillastorageoption.hpp>
#include <ql/instruments/vanillaswingoption.hpp>
#include <ql/instruments/varianceswap.hpp>
#include <ql/instruments/writerextensibleoption.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace jqml_harness;
using namespace QuantLib;

int main() {
    ReferenceWriter out("instruments/expiry", QL_VERSION, "expiry_probe");

    const Date today(12, May, 2025);
    const Date start = today - 30;
    Settings::instance().evaluationDate() = today;
    const auto payoff = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);

    for (bool include : {false, true}) {
        Settings::instance().includeReferenceDateEvents() = include;
        for (Integer days : {-1, 0, 1}) {
            const Date last = today + days;
            const auto european = ext::make_shared<EuropeanExercise>(last);
            const auto swing = ext::make_shared<SwingExercise>(std::vector<Date>{start, last});
            const auto bond = ext::make_shared<ZeroCouponBond>(0, NullCalendar(), 100.0, today + 1000);

            std::vector<std::pair<std::string, ext::shared_ptr<Instrument> > > instruments = {
                {"vanilla", ext::make_shared<VanillaOption>(payoff, european)},
                {"basket", ext::make_shared<BasketOption>(ext::make_shared<MaxBasketPayoff>(payoff), european)},
                {"writerExtensible", ext::make_shared<WriterExtensibleOption>(
                                         payoff, ext::make_shared<EuropeanExercise>(start), payoff, european)},
                {"varianceSwap", ext::make_shared<VarianceSwap>(Position::Long, 0.04, 100.0, start, last)},
                {"swing", ext::make_shared<VanillaSwingOption>(payoff, swing, 0, 1)},
                {"storage", ext::make_shared<VanillaStorageOption>(
                                ext::make_shared<BermudanExercise>(std::vector<Date>{start, last}), 50, 0, 1)},
                {"twoAssetBarrier",
                 ext::make_shared<TwoAssetBarrierOption>(Barrier::DownOut, 90.0, payoff, european)},
                {"vpp", ext::make_shared<VanillaVPPOption>(2.5, 8, 40, 6, 2, 20, 100, swing)},
                {"overnightFuture", ext::make_shared<OvernightIndexFuture>(ext::make_shared<Sofr>(), start, last)},
                {"bondForward", ext::make_shared<BondForward>(start, last, Position::Long, 100.0, 0, Actual365Fixed(),
                                                              NullCalendar(), Unadjusted, bond)},
                {"bondForwardTwoDays",
                 ext::make_shared<BondForward>(start, last + 2, Position::Long, 100.0, 2, Actual365Fixed(),
                                               NullCalendar(), Unadjusted, bond)}};
            json expired;
            for (const auto& i : instruments)
                expired[i.first] = i.second->isExpired();
            out.addCase(std::string(include ? "included" : "default") + std::to_string(days),
                        json{{"includeReferenceDateEvents", include}, {"days", days}}, expired);
        }
    }
    out.write();
    return 0;
}
