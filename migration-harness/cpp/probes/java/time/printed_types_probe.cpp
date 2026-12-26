// migration-harness/cpp/probes/java/time/printed_types_probe.cpp
// What the types of dates, cash flows and instruments look like in a message.

#include <ql/version.hpp>
#include <ql/cashflows/conundrumpricer.hpp>
#include <ql/cashflows/duration.hpp>
#include <ql/cashflows/replication.hpp>
#include <ql/compounding.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/experimental/coupons/swapspreadindex.hpp>
#include <ql/experimental/swaptions/irregularswaption.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swapindex.hpp>
#include <ql/instruments/averagetype.hpp>
#include <ql/instruments/barriertype.hpp>
#include <ql/instruments/capfloor.hpp>
#include <ql/instruments/doublebarriertype.hpp>
#include <ql/instruments/futures.hpp>
#include <ql/instruments/inflationcapfloor.hpp>
#include <ql/instruments/perpetualfutures.hpp>
#include <ql/instruments/swap.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/math/optimization/endcriteria.hpp>
#include <ql/option.hpp>
#include <ql/position.hpp>
#include <ql/termstructures/bootstraphelper.hpp>
#include <ql/termstructures/volatility/volatilitytype.hpp>
#include <ql/time/calendars/bespokecalendar.hpp>
#include <ql/time/calendars/jointcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/dategenerationrule.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/time/frequency.hpp>
#include <ql/time/period.hpp>
#include <sstream>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    template <class T>
    std::string text(const T& t) {
        try {
            std::ostringstream s;
            s << t;
            return s.str();
        } catch (const std::exception& e) {
            return e.what();
        }
    }

    template <class T>
    json texts(const std::vector<T>& v) {
        json a = json::array();
        for (const T& t : v)
            a.push_back(text(t));
        return a;
    }

}

int main() {
    ReferenceWriter out("java/time/printed/types", QL_VERSION, "printed_types_probe");
    out.addCase(
        "time", json::object(),
        {{"business day conventions",
          texts<BusinessDayConvention>({Following, ModifiedFollowing, Preceding, ModifiedPreceding, Unadjusted,
                                        HalfMonthModifiedFollowing, Nearest})},
         {"calendars", texts<Calendar>({TARGET(), UnitedStates(UnitedStates::NYSE),
                                        JointCalendar(TARGET(), UnitedStates(UnitedStates::NYSE)),
                                        BespokeCalendar("home"), Calendar()})},
         {"day counters", texts<DayCounter>({Actual360(), Actual360(true), Thirty360(Thirty360::BondBasis),
                                             DayCounter()})},
         {"frequencies", texts<Frequency>({NoFrequency, Once, Annual, Semiannual, EveryFourthMonth, Quarterly,
                                           Bimonthly, Monthly, EveryFourthWeek, Biweekly, Weekly, Daily,
                                           OtherFrequency})},
         {"rules", texts<DateGeneration::Rule>(
                       {DateGeneration::Backward, DateGeneration::Forward, DateGeneration::Zero,
                        DateGeneration::ThirdWednesday, DateGeneration::ThirdWednesdayInclusive,
                        DateGeneration::Twentieth, DateGeneration::TwentiethIMM, DateGeneration::OldCDS,
                        DateGeneration::CDS, DateGeneration::CDS2015})},
         {"time units", texts<TimeUnit>({Days, Weeks, Months, Years, Hours, Minutes, Seconds, Milliseconds,
                                         Microseconds})},
         {"weekdays", texts<Weekday>({Sunday, Monday, Tuesday, Wednesday, Thursday, Friday, Saturday})},
         {"months", texts<Month>({January, February, March, April, May, June, July, August, September, October,
                                  November, December})},
         {"periods", texts<Period>({3 * Months, 18 * Months, -2 * Weeks, 9 * Days, 5 * Years, 0 * Days})}});
    out.addCase(
        "cash flows and instruments", json::object(),
        {{"averages", texts<Average::Type>({Average::Arithmetic, Average::Geometric})},
         {"barriers", texts<Barrier::Type>({Barrier::DownIn, Barrier::UpIn, Barrier::DownOut, Barrier::UpOut})},
         {"caps", texts<CapFloor::Type>({CapFloor::Cap, CapFloor::Floor, CapFloor::Collar})},
         {"compounding", texts<Compounding>({Simple, Compounded, Continuous, SimpleThenCompounded,
                                             CompoundedThenSimple})},
         {"double barriers", texts<DoubleBarrier::Type>({DoubleBarrier::KnockIn, DoubleBarrier::KnockOut, DoubleBarrier::KIKO,
                                                         DoubleBarrier::KOKI})},
         {"end criteria", texts<EndCriteria::Type>({EndCriteria::None, EndCriteria::MaxIterations, EndCriteria::StationaryPoint,
                                                    EndCriteria::StationaryFunctionValue,
                                                    EndCriteria::StationaryFunctionAccuracy,
                                                    EndCriteria::ZeroGradientNorm, EndCriteria::FunctionEpsilonTooSmall,
                                                    EndCriteria::Unknown})},
         {"irregular settlements", texts<IrregularSettlement::Type>({IrregularSettlement::Physical, IrregularSettlement::Cash})},
         {"perpetual payoffs", texts<PerpetualFutures::PayoffType>({PerpetualFutures::Linear, PerpetualFutures::Inverse,
                                                                    PerpetualFutures::Quanto})},
         {"perpetual fundings", texts<PerpetualFutures::FundingType>({PerpetualFutures::FundingWithPreviousSpot,
                                                                      PerpetualFutures::FundingWithCurrentSpot})},
         {"pillars", texts<Pillar::Choice>({Pillar::MaturityDate, Pillar::LastRelevantDate, Pillar::CustomDate})},
         {"volatility types", texts<VolatilityType>({ShiftedLognormal, Normal})},
         {"durations", texts<Duration::Type>({Duration::Simple, Duration::Macaulay, Duration::Modified})},
         {"futures", texts<Futures::Type>({Futures::IMM, Futures::ASX, Futures::Custom})},
         {"inflation caps", texts<YoYInflationCapFloor::Type>({YoYInflationCapFloor::Cap, YoYInflationCapFloor::Floor,
                                                               YoYInflationCapFloor::Collar})},
         {"options", texts<Option::Type>({Option::Put, Option::Call})},
         {"positions", texts<Position::Type>({Position::Long, Position::Short})},
         {"replications", texts<Replication::Type>({Replication::Sub, Replication::Central, Replication::Super})},
         {"settlements", texts<Settlement::Type>({Settlement::Physical, Settlement::Cash})},
         {"settlement methods",
          texts<Settlement::Method>({Settlement::PhysicalOTC, Settlement::PhysicalCleared,
                                     Settlement::CollateralizedCashPrice, Settlement::ParYieldCurve})},
         {"swaps", texts<Swap::Type>({Swap::Receiver, Swap::Payer})},
         {"yield curve models",
          texts<GFunctionFactory::YieldCurveModel>({GFunctionFactory::Standard, GFunctionFactory::ExactYield,
                                                    GFunctionFactory::ParallelShifts,
                                                    GFunctionFactory::NonParallelShifts})}});
    // a message with calendars, day counters and conventions
    const auto index = [](const Calendar& calendar, const BusinessDayConvention convention, const DayCounter& dc) {
        return ext::make_shared<SwapIndex>("own", 5 * Years, 2, EURCurrency(), calendar, 1 * Years, convention, dc,
                                           ext::make_shared<Euribor6M>());
    };
    const auto refused = [&](const ext::shared_ptr<SwapIndex>& other) -> std::string {
        try {
            SwapSpreadIndex("spread", index(TARGET(), ModifiedFollowing, Actual360()), other);
            return "no error";
        } catch (const std::exception& e) {
            return e.what();
        }
    };
    out.addCase("swap spread", json::object(),
                {refused(index(UnitedStates(UnitedStates::NYSE), ModifiedFollowing, Actual360())),
                 refused(index(TARGET(), HalfMonthModifiedFollowing, Actual360())),
                 refused(index(TARGET(), ModifiedFollowing, Thirty360(Thirty360::BondBasis)))});
    out.write();
    return 0;
}
