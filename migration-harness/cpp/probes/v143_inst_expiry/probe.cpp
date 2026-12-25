// migration-harness/cpp/probes/v143_inst_expiry/probe.cpp
//
// Whether instruments whose last date is yesterday, today or tomorrow are expired, with the default settings and with
// Settings::includeReferenceDateEvents: the instruments that java/instruments/expiry leaves out.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/inst/expiry.json.

#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <ql/currencies/america.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/commodities/energyvanillaswap.hpp>
#include <ql/experimental/commodities/petroleumunitsofmeasure.hpp>
#include <ql/experimental/credit/cdsoption.hpp>
#include <ql/experimental/credit/riskyassetswapoption.hpp>
#include <ql/experimental/mcbasket/pathmultiassetoption.hpp>
#include <ql/experimental/swaptions/irregularswaption.hpp>
#include <ql/experimental/varianceoption/varianceoption.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/instruments/floatfloatswaption.hpp>
#include <ql/instruments/forwardrateagreement.hpp>
#include <ql/instruments/fxforward.hpp>
#include <ql/instruments/nonstandardswaption.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

class Fixings : public PathMultiAssetOption {
  public:
    explicit Fixings(std::vector<Date> dates) : dates_(std::move(dates)) {}
    ext::shared_ptr<PathPayoff> pathPayoff() const override { return {}; }
    std::vector<Date> fixingDates() const override { return dates_; }

  private:
    std::vector<Date> dates_;
};

}

int main() {
    const Date today(12, May, 2025);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.02, dc));
    const Handle<DefaultProbabilityTermStructure> credit(ext::make_shared<FlatHazardRate>(today, 0.02, dc));
    const auto index = ext::make_shared<Euribor6M>(curve);
    const Date first(11, June, 2025), end(11, June, 2027);
    const Schedule schedule(first, end, 6 * Months, NullCalendar(), Unadjusted, Unadjusted, DateGeneration::Forward,
                            false);
    const auto payoff = ext::make_shared<PlainVanillaPayoff>(Option::Call, 100.0);

    std::cout << "{\n  \"cases\": [\n";
    bool firstCase = true;
    for (bool include : {false, true}) {
        Settings::instance().includeReferenceDateEvents() = include;
        for (Integer days : {-1, 0, 1}) {
            const Date last = today + days;
            const auto exercise = ext::make_shared<BermudanExercise>(std::vector<Date>{today - 30, last});
            const auto swap = ext::make_shared<VanillaSwap>(Swap::Payer, 100.0, schedule, 0.02, dc, schedule, index,
                                                            0.0, dc);
            const Swaption swaption(swap, exercise);
            const auto cds = ext::make_shared<CreditDefaultSwap>(Protection::Buyer, 100.0, 0.01, schedule,
                                                                 Unadjusted, dc);
            const auto asset = ext::make_shared<RiskyAssetSwap>(true, 100.0, schedule, schedule, dc, dc, 0.01, 0.4,
                                                                curve, credit);
            const auto energy = [&](const Date& periodEnd, const Date& payment) {
                const Quantity barrels(NullCommodityType(), BarrelUnitOfMeasure(), 1000.0);
                const PricingPeriods periods{ext::make_shared<PricingPeriod>(today - 60, periodEnd, payment, barrels)};
                return ext::make_shared<EnergyVanillaSwap>(true, NullCalendar(), Money(USDCurrency(), 30.0),
                                                           BarrelUnitOfMeasure(), ext::shared_ptr<CommodityIndex>(),
                                                           USDCurrency(), USDCurrency(), periods, NullCommodityType(),
                                                           ext::shared_ptr<SecondaryCosts>(), curve, curve, curve);
            };
            const std::vector<std::pair<std::string, ext::shared_ptr<Instrument> > > instruments = {
                {"swaption", ext::make_shared<Swaption>(swap, exercise)},
                {"nonstandard_swaption", ext::make_shared<NonstandardSwaption>(swaption)},
                {"float_float_swaption",
                 ext::make_shared<FloatFloatSwaption>(
                     ext::make_shared<FloatFloatSwap>(Swap::Payer, 100.0, 100.0, schedule, index, dc, schedule, index,
                                                      dc),
                     exercise)},
                {"irregular_swaption",
                 ext::make_shared<IrregularSwaption>(
                     ext::make_shared<IrregularSwap>(IrregularSwap::Payer, swap->fixedLeg(), swap->floatingLeg()),
                     exercise)},
                {"cds_option", ext::make_shared<CdsOption>(cds, exercise)},
                {"risky_asset_swap_option", ext::make_shared<RiskyAssetSwapOption>(asset, last, 0.01, 0.4)},
                {"forward_rate_agreement",
                 ext::make_shared<ForwardRateAgreement>(index, last, Position::Long, 0.02, 100.0, curve)},
                {"fx_forward",
                 ext::make_shared<FxForward>(100.0, EURCurrency(), 110.0, USDCurrency(), last, true)},
                {"variance_option", ext::make_shared<VarianceOption>(payoff, 100.0, today - 30, last)},
                {"path_multi_asset_option", ext::make_shared<Fixings>(std::vector<Date>{today - 30, last})},
                {"energy_vanilla_swap", energy(last, last + 10)}};
            std::cout << (firstCase ? "" : ",\n") << "    {\"include_reference_date_events\": "
                      << (include ? "true" : "false") << ", \"days\": " << days << ", \"expired\": {";
            firstCase = false;
            for (Size i = 0; i < instruments.size(); ++i)
                std::cout << (i == 0 ? "" : ", ") << "\"" << instruments[i].first
                          << "\": " << (instruments[i].second->isExpired() ? "true" : "false");
            // EnergySwap takes the payment date, EnergyVanillaSwap the end of the period
            std::cout << ", \"energy_swap\": "
                      << (energy(last - 10, last)->EnergySwap::isExpired() ? "true" : "false") << "}}";
        }
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
