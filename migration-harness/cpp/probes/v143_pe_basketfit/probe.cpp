// migration-harness/cpp/probes/v143_pe_basketfit/probe.cpp
//
// BasketGeneratingEngine::calibrationBasket(MaturityStrikeByDeltaGamma), the
// Levenberg-Marquardt fit of (nominal, maturity, rate) through MatchHelper
// (ql/pricingengines/swaption/basketgeneratingengine.{hpp,cpp}, v1.43).
//
// The market is the one of v143_pe_swaption. The minimum of this fit is flat
// along (nominal, rate), so the solution shows any difference in the residuals
// or in the optimizer: this reference needs a C++ library built without fused
// multiply-add, or the fitted nominal moves by 1e-7.
//
// Cases: an exotic that is a standard swap, payer and receiver; an amortizing
// one with three exercise dates; one with a rate per period.
//
// Emits JSON on stdout, stored as references/v143/pe/basketfit.json.

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/currencies/europe.hpp>
#include <ql/exercise.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swapindex.hpp>
#include <ql/instruments/nonstandardswap.hpp>
#include <ql/instruments/nonstandardswaption.hpp>
#include <ql/models/shortrate/calibrationhelpers/swaptionhelper.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/pricingengines/swaption/gaussian1dnonstandardswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/time/schedule.hpp>

using namespace QuantLib;

namespace {

const Date kToday(3, March, 2025);

Handle<YieldTermStructure> curve() {
    static const Handle<YieldTermStructure> h(
        ext::make_shared<FlatForward>(kToday, 0.03, Actual365Fixed(), Continuous, Annual));
    return h;
}

ext::shared_ptr<IborIndex> index6m() {
    static const auto index = ext::make_shared<Euribor>(6 * Months, curve());
    return index;
}

std::string list(const std::vector<Real>& v) {
    std::ostringstream o;
    o << std::setprecision(17) << "[";
    for (Size i = 0; i < v.size(); ++i)
        o << (i == 0 ? "" : ", ") << v[i];
    o << "]";
    return o.str();
}

std::string list(const std::vector<Date>& v) {
    std::ostringstream o;
    o << "[";
    for (Size i = 0; i < v.size(); ++i)
        o << (i == 0 ? "" : ", ") << v[i].serialNumber();
    o << "]";
    return o.str();
}

void emit(const std::string& name,
          Swap::Type type,
          const std::vector<Real>& nominals,
          const std::vector<Real>& rates,
          const std::vector<Date>& exerciseDates,
          bool last) {
    const Calendar calendar = TARGET();
    const Date start = calendar.advance(calendar.advance(kToday, 5, Years), 2, Days);
    const Date end = calendar.advance(start, 5, Years);
    const Schedule fixed(start, end, 1 * Years, calendar, ModifiedFollowing, ModifiedFollowing,
                         DateGeneration::Backward, false);
    const Schedule floating(start, end, 6 * Months, calendar, ModifiedFollowing, ModifiedFollowing,
                            DateGeneration::Backward, false);
    std::vector<Real> floatingNominals;
    for (Real n : nominals) {
        floatingNominals.push_back(n);
        floatingNominals.push_back(n);
    }
    auto swap = ext::make_shared<NonstandardSwap>(
        type, nominals, floatingNominals, fixed, rates, Thirty360(Thirty360::BondBasis), floating,
        index6m(), 1.0, 0.0, Actual360());
    auto exercise = ext::make_shared<BermudanExercise>(exerciseDates);
    NonstandardSwaption swaption(swap, exercise);

    auto model = ext::make_shared<Gsr>(curve(), std::vector<Date>(), std::vector<Real>(1, 0.01),
                                       std::vector<Real>(1, 0.01), 60.0);
    auto engine = ext::make_shared<Gaussian1dNonstandardSwaptionEngine>(model);
    swaption.setPricingEngine(engine);
    const Real npv = swaption.NPV();

    auto swapIndex = ext::make_shared<SwapIndex>("EurSwap5Y", 5 * Years, 2, EURCurrency(),
                                                 calendar, 1 * Years, ModifiedFollowing,
                                                 Thirty360(Thirty360::BondBasis), index6m());
    auto volatility = ext::make_shared<ConstantSwaptionVolatility>(
        0, calendar, Following, 0.20, Actual365Fixed(), ShiftedLognormal, 0.0);

    std::vector<Date> expiries, maturities;
    std::vector<Real> strikes, helperNominals, vols;
    for (const auto& h : engine->calibrationBasket(
             exercise, swapIndex, volatility,
             BasketGeneratingEngine::MaturityStrikeByDeltaGamma)) {
        auto helper = ext::dynamic_pointer_cast<SwaptionHelper>(h);
        // swaption() builds underlying(), so it has to come first
        expiries.push_back(helper->swaption()->exercise()->date(0));
        maturities.push_back(helper->underlying()->maturityDate());
        strikes.push_back(helper->underlying()->fixedRate());
        helperNominals.push_back(helper->underlying()->nominal());
        vols.push_back(helper->volatility()->value());
    }

    std::cout << "    {\"name\": \"" << name << "\", \"type\": " << static_cast<int>(type)
              << ",\n     \"nominals\": " << list(nominals) << ", \"rates\": " << list(rates)
              << ",\n     \"exercise_dates\": " << list(exerciseDates)
              << ", \"npv\": " << std::setprecision(17) << npv
              << ",\n     \"expiries\": " << list(expiries)
              << ", \"maturities\": " << list(maturities)
              << ",\n     \"strikes\": " << list(strikes)
              << ",\n     \"helper_nominals\": " << list(helperNominals)
              << ",\n     \"volatilities\": " << list(vols) << "}" << (last ? "" : ",") << "\n";
}

} // namespace

int main() {
    Settings::instance().evaluationDate() = kToday;
    const Calendar calendar = TARGET();
    const std::vector<Real> flat(5, 1.0);
    const Date first = calendar.advance(kToday, 5, Years);

    std::cout << "{\n  \"cases\": [\n";
    emit("payer", Swap::Payer, flat, std::vector<Real>(5, 0.030), {first}, false);
    emit("receiver", Swap::Receiver, flat, std::vector<Real>(5, 0.020), {first}, false);
    emit("amortizing, three dates", Swap::Payer, {1.0, 0.8, 0.6, 0.4, 0.2},
         std::vector<Real>(5, 0.035),
         {first, calendar.advance(kToday, 6, Years), calendar.advance(kToday, 7, Years)}, false);
    emit("rate per period", Swap::Receiver, flat, {0.020, 0.025, 0.030, 0.035, 0.040}, {first},
         true);
    std::cout << "  ]\n}" << std::endl;
    return 0;
}
