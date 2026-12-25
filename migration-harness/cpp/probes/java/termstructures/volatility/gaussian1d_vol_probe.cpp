// migration-harness/cpp/probes/termstructures/volatility/gaussian1d_vol_probe.cpp
// Gaussian1dSmileSection and Gaussian1dSwaptionVolatility on a Gsr model.
//
// Sections:
//   "atm_NN"      smile section atm level and annuity
//   "smile_NN"    option prices and volatility with a given engine
//   "default_..." the same with the default engine, for several indexes and index curves
//   "swvol_NN"    volatility surface by date and tenor
//   "surface_..." the surface for other index families, by date and by time
//   "ibor_..."    the constructor that takes an Ibor index

#include <ql/version.hpp>
#include "../../common.hpp"

#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/termstructures/volatility/gaussian1dsmilesection.hpp>
#include <ql/termstructures/volatility/swaption/gaussian1dswaptionvolatility.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/indexes/swap/usdliborswap.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/makeswaption.hpp>
#include <ql/math/rounding.hpp>
#include <ql/pricingengines/blackformula.hpp>
#include <ql/pricingengines/swaption/gaussian1dswaptionengine.hpp>

#include <vector>
#include <cstdio>
#include <cmath>
#include <string>

using namespace jqml_harness;
using namespace QuantLib;

// optionPrice and volatilityImpl of Gaussian1dSmileSection with the nominal set. MakeSwaption leaves its nominal
// uninitialised in v1.43 when it is given a fixing date (v1.44.1 sets it to 1), so the class itself returns prices
// scaled by whatever is in memory, and volatilities that are often 0.
struct Smile {
    Date fixing;
    ext::shared_ptr<SwapIndex> index;
    ext::shared_ptr<Gaussian1dModel> model;
    ext::shared_ptr<PricingEngine> engine;

    Smile(const Date& f, ext::shared_ptr<SwapIndex> i, ext::shared_ptr<Gaussian1dModel> m,
          ext::shared_ptr<PricingEngine> e = {})
    : fixing(f), index(std::move(i)), model(std::move(m)), engine(std::move(e)) {
        if (engine == nullptr)
            engine = ext::make_shared<Gaussian1dSwaptionEngine>(model, 64, 7.0, true, false,
                                                                index->discountingTermStructure());
    }
    Real atm() const { return model->swapRate(fixing, index->tenor(), Date(), 0.0, index); }
    Real annuity() const { return model->swapAnnuity(fixing, index->tenor(), Date(), 0.0, index); }
    Real optionPrice(Rate strike, Option::Type type, Real discount = 1.0) const {
        Swaption s = MakeSwaption(index, fixing, strike)
                         .withUnderlyingType(type == Option::Call ? Swap::Payer : Swap::Receiver)
                         .withPricingEngine(engine)
                         .withNominal(1.0);
        return s.NPV() / annuity() * discount;
    }
    Real volatility(Rate strike) const {
        try {
            const Option::Type type = strike >= atm() ? Option::Call : Option::Put;
            return blackFormulaImpliedStdDev(type, strike, atm(), optionPrice(strike, type)) /
                   std::sqrt(Actual365Fixed().yearFraction(model->termStructure()->referenceDate(), fixing));
        } catch (...) {
            return 0.0;
        }
    }
};

int main() {
    ReferenceWriter out("termstructures/volatility/gaussian1d_vol",
                        QL_VERSION, "gaussian1d_vol_probe");

    const Date today(15, May, 2026);
    Settings::instance().evaluationDate() = today;

    Handle<YieldTermStructure> yts(ext::shared_ptr<YieldTermStructure>(
        new FlatForward(today, 0.03, Actual360())));

    std::vector<Date> volStepDates;
    volStepDates.push_back(today + Period(1, Years));
    volStepDates.push_back(today + Period(2, Years));
    std::vector<Real> vols;
    vols.push_back(0.01);
    vols.push_back(0.012);
    vols.push_back(0.015);
    Real reversion = 0.01;

    ext::shared_ptr<Gsr> gsr(new Gsr(yts, volStepDates, vols, reversion));

    // The default forward measure ends after 60 years. At the end of the grid the payoff over that numeraire is about
    // 1e4 for a 5Y expiry, and one ulp of erf moves a price by 3e-12. A horizon of 15 years has no such rounding noise.
    const auto shortGsr = ext::make_shared<Gsr>(yts, volStepDates, vols, reversion, 15.0);

    // Use 2Y tenor swap index as index base
    ext::shared_ptr<SwapIndex> swapIdx2y(new EuriborSwapIsdaFixA(2 * Years, yts));

    // Section A: atm level and annuity
    {
        // Use a default-constructed DayCounter (Actual365Fixed) for the SmileSection
        // base class. The atm/annuity values are independent of the day counter.
        Period tenors[] = {Period(1, Years), Period(2, Years), Period(5, Years)};
        Period expiries[] = {Period(1, Years), Period(2, Years), Period(3, Years)};

        int idx = 0;
        for (Period exp_p : expiries) {
            for (Period ten : tenors) {
                ext::shared_ptr<SwapIndex> si(new EuriborSwapIsdaFixA(ten, yts));
                Date fixing = si->fixingCalendar().adjust(today + exp_p);

                // Construct SmileSection with no engine (nullptr) → atm+annuity computable
                ext::shared_ptr<Gaussian1dSmileSection> smile(
                    new Gaussian1dSmileSection(fixing, si, gsr, Actual365Fixed()));

                Real atm_val = smile->atmLevel();
                // annuity is not directly accessible via public SmileSection API in C++;
                // compute it separately via model
                Real annuity_val = gsr->swapAnnuity(fixing, ten, Date(), 0.0, si);

                char nm[32];
                std::snprintf(nm, sizeof nm, "atm_%02d", idx++);
                out.addCase(nm,
                    json{{"expiry_serial", static_cast<long>(fixing.serialNumber())},
                         {"tenor_years", ten.length()},
                         {"expiry_period_years", exp_p.length()}},
                    json{{"atm", atm_val}, {"annuity", annuity_val}});
            }
        }
    }

    // Section B: smile section with a given engine
    const auto engine = ext::make_shared<Gaussian1dSwaptionEngine>(gsr, 64, 7.0, true, false,
                                                                   swapIdx2y->discountingTermStructure());
    {
        const Smile smile(swapIdx2y->fixingCalendar().adjust(today + Period(2, Years)), swapIdx2y, gsr, engine);
        int idx = 0;
        for (Real K : {0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06}) {
            char nm[32];
            std::snprintf(nm, sizeof nm, "smile_%02d", idx++);
            out.addCase(nm, json{{"strike", K}},
                        json{{"vol", smile.volatility(K)},
                             {"option_call", smile.optionPrice(K, Option::Call)},
                             {"option_put", smile.optionPrice(K, Option::Put)}});
        }
    }

    // Section C: the default engine, with the model's curve, no curve and another curve in the index
    const Handle<YieldTermStructure> other(ext::make_shared<FlatForward>(today, 0.045, Actual365Fixed()));
    const std::vector<std::pair<std::string, Handle<YieldTermStructure>>> curves{
        {"model", yts}, {"none", Handle<YieldTermStructure>()}, {"other", other}};
    const auto makeIndex = [](const std::string& family, const Period& tenor, const Handle<YieldTermStructure>& h) {
        return family == "EuriborSwapIsdaFixA"
                   ? ext::shared_ptr<SwapIndex>(ext::make_shared<EuriborSwapIsdaFixA>(tenor, h))
                   : ext::shared_ptr<SwapIndex>(ext::make_shared<UsdLiborSwapIsdaFixAm>(tenor, h));
    };
    for (const auto& c : curves)
        for (const std::string family : {"EuriborSwapIsdaFixA", "UsdLiborSwapIsdaFixAm"})
            for (Integer months : {1, 60}) {
                const auto index = makeIndex(family, 5 * Years, c.second);
                const Date fixing = index->fixingCalendar().adjust(today + months * Months);
                const Smile smile(fixing, index, shortGsr);
                const Gaussian1dSmileSection section(fixing, index, shortGsr, Actual365Fixed());
                int idx = 0;
                // the first strikes are far out of the money, where an implied volatility may not exist
                for (Real K : {0.0, 0.0001, 0.02, 0.031, 0.045, 0.10, 0.50}) {
                    char nm[96];
                    std::snprintf(nm, sizeof nm, "default_%s_%s_%dM_%d", c.first.c_str(), family.c_str(), months,
                                  idx++);
                    out.addCase(nm,
                                json{{"curve", c.first},
                                     {"index", family},
                                     {"fixing", fixing.serialNumber()},
                                     {"strike", K}},
                                json{{"atm", section.atmLevel()},
                                     {"time", section.exerciseTime()},
                                     {"vol", smile.volatility(K)},
                                     {"option_call", smile.optionPrice(K, Option::Call)},
                                     {"option_put_09", smile.optionPrice(K, Option::Put, 0.9)}});
                }
            }

    // Section D: volatility surface by date and tenor
    {
        int idx = 0;
        for (Period e : {Period(1, Years), Period(2, Years), Period(5, Years)})
            for (Period t : {Period(2, Years), Period(5, Years), Period(10, Years)})
                for (Real K : {0.01, 0.02, 0.03, 0.04, 0.05}) {
                    const Date d = swapIdx2y->fixingCalendar().adjust(today + e);
                    char nm[48];
                    std::snprintf(nm, sizeof nm, "swvol_%02d", idx++);
                    out.addCase(nm,
                                json{{"expiry_period_years", e.length()}, {"tenor_years", t.length()}, {"strike", K}},
                                json{{"vol", Smile(d, swapIdx2y->clone(t), gsr, engine).volatility(K)}});
                }
    }

    // Section E: the surface keeps the conventions of its base index at every tenor, also when it is asked by time
    for (const std::string family : {"EuriborSwapIsdaFixA", "UsdLiborSwapIsdaFixAm"}) {
        const auto base = makeIndex(family, 2 * Years, yts);
        const Gaussian1dSwaptionVolatility surface(base->fixingCalendar(), Following, base, shortGsr,
                                                   Actual365Fixed());
        int idx = 0;
        for (Real t : {0.3, 1.0, 3.7})
            for (Real length : {1.0, 1.49, 7.0})
                for (Real K : {0.02, 0.04}) {
                    const ext::shared_ptr<SmileSection> section = surface.smileSection(t, length, true);
                    const Date fixing = section->exerciseDate();
                    const Period tenor(Integer(Rounding(0)(length * 12.0)), Months);
                    char nm[64];
                    std::snprintf(nm, sizeof nm, "surface_%s_%02d", family.c_str(), idx++);
                    out.addCase(nm,
                                json{{"index", family}, {"time", t}, {"length", length}, {"strike", K}},
                                json{{"fixing", fixing.serialNumber()},
                                     {"months", tenor.length()},
                                     {"atm", section->atmLevel()},
                                     {"vol", Smile(fixing, base->clone(tenor), shortGsr).volatility(K)}});
                }
    }

    // Section F: with an Ibor index the constructor asks MakeCapFloor for an at-the-money cap without an engine
    {
        std::string error;
        try {
            const auto index = ext::make_shared<Euribor6M>(yts);
            const Date fixing = index->fixingCalendar().adjust(today + 1 * Years);
            const Gaussian1dSmileSection section(fixing, index, gsr, Actual365Fixed());
        } catch (const Error& e) {
            error = e.what();
        }
        out.addCase("ibor_constructor", json::object(), json{{"error", error}});
    }

    out.write();
    return 0;
}
