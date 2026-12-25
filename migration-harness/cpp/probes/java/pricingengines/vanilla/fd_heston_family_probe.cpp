// Reference values for the finite-difference engines around the Heston model, and for the Black-Scholes and CIR
// engines with a quanto helper: dividends, leverage function, mixing factor, changed model parameters, several strikes.

#include <ql/exercise.hpp>
#include <ql/instruments/barrieroption.hpp>
#include <ql/instruments/doublebarrieroption.hpp>
#include <ql/instruments/dividendschedule.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/methods/finitedifferences/utilities/fdmquantohelper.hpp>
#include <ql/models/equity/batesmodel.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/pricingengines/barrier/fdhestonbarrierengine.hpp>
#include <ql/pricingengines/barrier/fdhestondoublebarrierengine.hpp>
#include <ql/pricingengines/barrier/fdhestonrebateengine.hpp>
#include <ql/pricingengines/vanilla/fdbatesvanillaengine.hpp>
#include <ql/pricingengines/vanilla/fdblackscholesvanillaengine.hpp>
#include <ql/pricingengines/vanilla/fdcirvanillaengine.hpp>
#include <ql/pricingengines/vanilla/fdhestonhullwhitevanillaengine.hpp>
#include <ql/pricingengines/vanilla/fdhestonvanillaengine.hpp>
#include <ql/processes/batesprocess.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/coxingersollrossprocess.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/processes/hullwhiteprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancecurve.hpp>
#include <ql/termstructures/volatility/equityfx/fixedlocalvolsurface.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

namespace {

    const Date today(15, January, 2026);
    const DayCounter dc = Actual365Fixed();

    json results(const OneAssetOption& option) {
        return json{{"npv", option.NPV()}, {"delta", option.delta()}, {"gamma", option.gamma()}, {"theta", option.theta()}};
    }

    struct Market {
        ext::shared_ptr<SimpleQuote> spot = ext::make_shared<SimpleQuote>(100.0);
        Handle<Quote> s0{spot};
        Handle<YieldTermStructure> r{ext::make_shared<FlatForward>(today, 0.05, dc)};
        Handle<YieldTermStructure> q{ext::make_shared<FlatForward>(today, 0.02, dc)};
        ext::shared_ptr<HestonProcess> heston = ext::make_shared<HestonProcess>(r, q, s0, 0.04, 1.0, 0.05, 0.4, -0.6);
        ext::shared_ptr<BatesProcess> bates =
            ext::make_shared<BatesProcess>(r, q, s0, 0.04, 1.0, 0.05, 0.4, -0.6, 0.3, -0.1, 0.15);
        ext::shared_ptr<HullWhiteProcess> hullWhite = ext::make_shared<HullWhiteProcess>(r, 0.1, 0.01);

        ext::shared_ptr<GeneralizedBlackScholesProcess> blackScholes() const {
            return ext::make_shared<GeneralizedBlackScholesProcess>(
                s0, q, r,
                Handle<BlackVolTermStructure>(ext::make_shared<BlackVarianceCurve>(
                    today, std::vector<Date>{today + 90, today + 180, today + 365, today + 730},
                    std::vector<Volatility>{0.18, 0.21, 0.25, 0.27}, dc)));
        }
    };

    DividendSchedule dividends(bool used) {
        return used ? DividendVector({today + 100, today + 250}, {3.0, 2.0}) : DividendSchedule();
    }

    ext::shared_ptr<FdmQuantoHelper> quanto(const Market& m, bool used) {
        if (!used)
            return {};
        return ext::make_shared<FdmQuantoHelper>(m.r.currentLink(), ext::make_shared<FlatForward>(today, 0.03, dc),
                                                 ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.15, dc), -0.4, 1.1);
    }

    ext::shared_ptr<LocalVolTermStructure> leverage(bool used) {
        if (!used)
            return {};
        const std::vector<Time> times = {0.1, 0.5, 1.0, 2.0};
        const std::vector<Real> strikes = {50.0, 75.0, 100.0, 125.0, 150.0, 200.0};
        auto values = ext::make_shared<Matrix>(strikes.size(), times.size());
        for (Size i = 0; i < strikes.size(); ++i)
            for (Size j = 0; j < times.size(); ++j)
                (*values)[i][j] = 0.8 + 0.004 * std::fabs(strikes[i] - 100.0) + 0.05 * times[j];
        return ext::make_shared<FixedLocalVolSurface>(today, times, strikes, values, dc);
    }

    ext::shared_ptr<Exercise> exercise(bool american) {
        if (american)
            return ext::make_shared<AmericanExercise>(today, today + 365);
        return ext::make_shared<EuropeanExercise>(today + 365);
    }

    // theta, kappa, sigma, rho, v0: what a calibration would set
    Array changed(const CalibratedModel& model) {
        Array p = model.params();
        p[0] = 0.06; p[1] = 1.5; p[2] = 0.3; p[3] = -0.4; p[4] = 0.05;
        return p;
    }

    const FdmSchemeDesc scheme = FdmSchemeDesc::Hundsdorfer();
}

int main() {
    ReferenceWriter out("pricingengines/vanilla/fd_heston_family", QL_VERSION, "fd_heston_family_probe");
    Settings::instance().evaluationDate() = today;

    struct Setup { std::string name; bool dividends, quanto, leverage; Real mixing; bool changed; };
    const auto describe = [](const std::string& engine, const Setup& s) {
        return json{{"engine", engine}, {"dividends", s.dividends}, {"quanto", s.quanto}, {"leverage", s.leverage},
                    {"mixing", s.mixing}, {"changed", s.changed}};
    };

    // vanilla options in the Heston model
    for (const Setup& s : std::vector<Setup>{{"plain", false, false, false, 1.0, false}, {"dividends", true, false, false, 1.0, false},
                                             {"quanto", false, true, false, 1.0, false}, {"leverage", false, false, true, 1.0, false},
                                             {"all", true, true, true, 0.6, false}, {"changed", false, false, false, 1.0, true}}) {
        for (const bool american : {false, true}) {
            const Market m;
            const auto model = ext::make_shared<HestonModel>(m.heston);
            if (s.changed)
                model->setParams(changed(*model));
            VanillaOption option(ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0), exercise(american));
            option.setPricingEngine(ext::make_shared<FdHestonVanillaEngine>(
                model, dividends(s.dividends), quanto(m, s.quanto), 20, 40, 15, 2, scheme, leverage(s.leverage), s.mixing));
            json in = describe("vanilla", s);
            in["american"] = american;
            out.addCase("vanilla/" + s.name + (american ? "/american" : "/european"), in, results(option));
        }
    }

    // barrier options and their rebates
    const std::vector<std::pair<std::string, std::pair<Barrier::Type, Real>>> barriers = {
        {"DownIn", {Barrier::DownIn, 85.0}}, {"DownOut", {Barrier::DownOut, 85.0}},
        {"UpIn", {Barrier::UpIn, 120.0}}, {"UpOut", {Barrier::UpOut, 120.0}}};
    for (const Setup& s : std::vector<Setup>{{"plain", false, false, false, 1.0, false}, {"dividends", true, false, false, 1.0, false},
                                             {"leverage", false, false, true, 0.6, false}, {"changed", false, false, false, 1.0, true}}) {
        for (const auto& [name, barrier] : barriers) {
            const Market m;
            const auto model = ext::make_shared<HestonModel>(m.heston);
            if (s.changed)
                model->setParams(changed(*model));
            BarrierOption option(barrier.first, barrier.second, 2.0, ext::make_shared<PlainVanillaPayoff>(Option::Call, 95.0), exercise(false));
            for (const std::string engine : {"barrier", "rebate"}) {
                if (engine == "barrier")
                    option.setPricingEngine(ext::make_shared<FdHestonBarrierEngine>(
                        model, dividends(s.dividends), 20, 40, 15, 2, scheme, leverage(s.leverage), s.mixing));
                else
                    option.setPricingEngine(ext::make_shared<FdHestonRebateEngine>(
                        model, dividends(s.dividends), 20, 40, 15, 2, scheme, leverage(s.leverage), s.mixing));
                json in = describe(engine, s);
                in["type"] = name;
                in["barrier"] = barrier.second;
                out.addCase(engine + "/" + s.name + "/" + name, in, results(option));
            }
        }
        if (!s.dividends) {
            const Market m;
            const auto model = ext::make_shared<HestonModel>(m.heston);
            if (s.changed)
                model->setParams(changed(*model));
            DoubleBarrierOption option(DoubleBarrier::KnockOut, 80.0, 130.0, 2.0, ext::make_shared<PlainVanillaPayoff>(Option::Call, 95.0), exercise(false));
            option.setPricingEngine(ext::make_shared<FdHestonDoubleBarrierEngine>(model, 20, 40, 15, 2, scheme, leverage(s.leverage), s.mixing));
            out.addCase("double_barrier/" + s.name, describe("double_barrier", s), results(option));
        }
    }

    // the Heston model with Hull-White rates
    for (const Setup& s : std::vector<Setup>{{"plain", false, false, false, 1.0, false}, {"dividends", true, false, false, 1.0, false},
                                             {"changed", false, false, false, 1.0, true}}) {
        for (const bool controlVariate : {false, true}) {
            const Market m;
            const auto model = ext::make_shared<HestonModel>(m.heston);
            if (s.changed)
                model->setParams(changed(*model));
            VanillaOption option(ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0), exercise(true));
            option.setPricingEngine(ext::make_shared<FdHestonHullWhiteVanillaEngine>(
                model, m.hullWhite, dividends(s.dividends), 0.3, 10, 25, 10, 8, 0, controlVariate, scheme));
            json in = describe("hull_white", s);
            in["control_variate"] = controlVariate;
            out.addCase("hull_white/" + s.name + (controlVariate ? "/control_variate" : "/direct"), in, results(option));
        }
    }

    // several strikes from one solution: the first strike solves, the listed ones come from the cache, 95 is not
    // listed, another exercise solves again and a new spot clears the cache
    for (const std::string engine : {"vanilla", "hull_white"}) {
        const Market m;
        const auto model = ext::make_shared<HestonModel>(m.heston);
        const std::vector<Real> strikes = {80.0, 100.0, 120.0};
        ext::shared_ptr<PricingEngine> pricer;
        if (engine == "vanilla") {
            auto fd = ext::make_shared<FdHestonVanillaEngine>(model, 20, 40, 15, 2, scheme);
            fd->enableMultipleStrikesCaching(strikes);
            pricer = fd;
        } else {
            auto fd = ext::make_shared<FdHestonHullWhiteVanillaEngine>(model, m.hullWhite, 0.3, 10, 25, 10, 8, 0, true, scheme);
            fd->enableMultipleStrikesCaching(strikes);
            pricer = fd;
        }
        json steps = json::array(), values = json::array();
        const auto price = [&](Real spot, Real strike, bool american, Option::Type type) {
            m.spot->setValue(spot);
            VanillaOption option(ext::make_shared<PlainVanillaPayoff>(type, strike), exercise(american));
            option.setPricingEngine(pricer);
            steps.push_back(json{{"spot", spot}, {"strike", strike}, {"american", american}, {"call", type == Option::Call}});
            values.push_back(results(option));
        };
        price(100.0, 100.0, false, Option::Call);
        price(100.0, 80.0, false, Option::Call);
        price(100.0, 120.0, false, Option::Call);
        price(100.0, 120.0, false, Option::Put);
        price(100.0, 80.0, false, Option::Put);
        price(100.0, 95.0, false, Option::Put);
        price(100.0, 120.0, false, Option::Put);
        price(100.0, 120.0, true, Option::Put);
        price(104.0, 120.0, true, Option::Put);
        out.addCase("strikes/" + engine, json{{"engine", engine}, {"strikes", strikes}, {"steps", steps}}, values);
    }

    // the Bates model
    for (const Setup& s : std::vector<Setup>{{"plain", false, false, false, 1.0, false}, {"dividends", true, false, false, 1.0, false},
                                             {"changed", false, false, false, 1.0, true}}) {
        for (const bool american : {false, true}) {
            const Market m;
            const auto model = ext::make_shared<BatesModel>(m.bates);
            if (s.changed) {
                Array p = changed(*model);
                p[5] = -0.05; p[6] = 0.2; p[7] = 0.4;
                model->setParams(p);
            }
            VanillaOption option(ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0), exercise(american));
            option.setPricingEngine(ext::make_shared<FdBatesVanillaEngine>(model, dividends(s.dividends), 20, 40, 15, 2, scheme));
            json in = describe("bates", s);
            in["american"] = american;
            out.addCase("bates/" + s.name + (american ? "/american" : "/european"), in, results(option));
        }
    }

    // Black-Scholes, with and without local volatility
    for (const Setup& s : std::vector<Setup>{{"plain", false, false, false, 1.0, false}, {"quanto", false, true, false, 1.0, false},
                                             {"both", true, true, false, 1.0, false}}) {
        for (const bool localVol : {false, true}) {
            const Market m;
            VanillaOption option(ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0), exercise(true));
            option.setPricingEngine(ext::make_shared<FdBlackScholesVanillaEngine>(
                m.blackScholes(), dividends(s.dividends), quanto(m, s.quanto), 30, 50, 2, FdmSchemeDesc::Douglas(), localVol));
            json in = describe("black_scholes", s);
            in["local_vol"] = localVol;
            out.addCase("black_scholes/" + s.name + (localVol ? "/local_vol" : "/black_vol"), in, results(option));
        }
    }

    // Black-Scholes with Cox-Ingersoll-Ross rates; the builder uses its own default scheme
    for (const Setup& s : std::vector<Setup>{{"plain", false, false, false, 1.0, false}, {"quanto", false, true, false, 1.0, false},
                                             {"both", true, true, false, 1.0, false}}) {
        const Market m;
        const auto cir = ext::make_shared<CoxIngersollRossProcess>(1.2, 0.03, 0.05, 0.03);
        VanillaOption option(ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0), exercise(true));
        auto builder = MakeFdCIRVanillaEngine(cir, m.blackScholes(), 0.1).withTGrid(20).withXGrid(40).withRGrid(15);
        if (s.quanto)
            builder.withQuantoHelper(quanto(m, true));
        if (s.dividends)
            builder.withCashDividends({today + 100, today + 250}, {3.0, 2.0});
        option.setPricingEngine(builder);
        out.addCase("cir/" + s.name, describe("cir", s), results(option));
    }

    // the process a model hands out after its parameters changed, and the default discretization
    {
        const Market m;
        const auto model = ext::make_shared<HestonModel>(m.heston);
        const auto evolve = [](const HestonProcess& p) {
            Array x = p.initialValues();
            std::vector<Real> path;
            for (const auto& [a, b] : std::vector<std::pair<Real, Real>>{{0.3, -0.8}, {-1.2, 1.5}, {0.7, -2.0}}) {
                x = p.evolve(0.1, x, 0.25, Array{a, b});
                path.push_back(x[0]);
                path.push_back(x[1]);
            }
            return path;
        };
        const auto describeProcess = [&](const HestonProcess& p) {
            return json{{"theta", p.theta()}, {"kappa", p.kappa()}, {"sigma", p.sigma()}, {"rho", p.rho()}, {"v0", p.v0()}, {"path", evolve(p)}};
        };
        out.addCase("process/initial", json{{"engine", "process"}, {"changed", false}}, describeProcess(*model->process()));
        model->setParams(changed(*model));
        out.addCase("process/changed", json{{"engine", "process"}, {"changed", true}}, describeProcess(*model->process()));
    }

    out.write();
    return 0;
}
