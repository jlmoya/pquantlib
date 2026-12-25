// migration-harness/cpp/probes/v143_methods_oisinnervalue/probe.cpp
//
// FdmAffineModelSwapInnerValue rebuilds the swap on its own forward curve
// (fdmaffinemodelswapinnervalue.hpp). This pins that the payment lag and the
// fixing conventions of an overnight-indexed swap survive it.
//
// Emits JSON on stdout; stored as references/v143/methods/oisinnervalue.json.

#include <iomanip>
#include <iostream>
#include <map>
#include <string>

#include <ql/indexes/ibor/sofr.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/methods/finitedifferences/meshers/fdmmeshercomposite.hpp>
#include <ql/methods/finitedifferences/meshers/uniform1dmesher.hpp>
#include <ql/methods/finitedifferences/operators/fdmlinearoplayout.hpp>
#include <ql/methods/finitedifferences/utilities/fdmaffinemodelswapinnervalue.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>

using namespace QuantLib;

namespace {

    const Date kToday(15, January, 2024);
    const Date kStart(15, January, 2025);
    const Date kEnd(15, January, 2027);

    Handle<YieldTermStructure> flat(Rate r) {
        return Handle<YieldTermStructure>(
            ext::make_shared<FlatForward>(kToday, r, Actual365Fixed()));
    }

    void emit(const std::string& key,
              Integer lag,
              const Calendar& paymentCalendar,
              bool telescopic,
              RateAveraging::Type averaging,
              Natural lookback,
              Natural lockout,
              bool shift) {
        const Handle<YieldTermStructure> discount = flat(0.045), forward = flat(0.050);
        auto index = ext::make_shared<Sofr>(forward);
        const Schedule schedule = MakeSchedule()
                                      .from(kStart)
                                      .to(kEnd)
                                      .withTenor(1 * Years)
                                      .withCalendar(index->fixingCalendar())
                                      .withConvention(ModifiedFollowing);
        auto swap = ext::make_shared<OvernightIndexedSwap>(
            Swap::Payer, 1000.0, schedule, 0.0480, Actual365Fixed(), index, 0.0010, lag,
            ModifiedFollowing, paymentCalendar, telescopic, averaging, lookback, lockout, shift);

        const Time t = Actual365Fixed().yearFraction(kToday, kStart);
        auto mesher = ext::make_shared<FdmMesherComposite>(
            ext::make_shared<Uniform1dMesher>(-0.04, 0.04, 5));
        FdmAffineModelSwapInnerValue<HullWhite> calculator(
            ext::make_shared<HullWhite>(discount, 0.05, 0.0075),
            ext::make_shared<HullWhite>(forward, 0.05, 0.0075), swap,
            std::map<Time, Date>{{t, kStart}}, mesher, 0);

        std::cout << ",\n  \"" << key << "\": [";
        Size i = 0;
        for (const auto& iter : *mesher->layout())
            std::cout << (i++ == 0 ? "" : ", ") << calculator.innerValue(iter, t);
        std::cout << "]";
    }

} // namespace

int main() {
    Settings::instance().evaluationDate() = kToday;
    std::cout << std::setprecision(17);

    std::cout << "{\n  \"exercise_time\": " << Actual365Fixed().yearFraction(kToday, kStart);
    const auto compound = RateAveraging::Compound;
    const auto none = Null<Natural>();
    emit("default", 0, Calendar(), false, compound, none, 0, false);
    emit("payment_lag", 2, Calendar(), false, compound, none, 0, false);
    emit("payment_calendar", 2, TARGET(), false, compound, none, 0, false);
    emit("averaged", 0, Calendar(), false, RateAveraging::Simple, none, 0, false);
    emit("averaged_telescopic", 0, Calendar(), true, RateAveraging::Simple, none, 0, false);
    emit("lockout", 0, Calendar(), false, compound, none, 20, false);
    std::cout << "\n}\n";
    return 0;
}
