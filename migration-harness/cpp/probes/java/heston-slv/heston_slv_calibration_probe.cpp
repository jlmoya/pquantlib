// Reference values for the calibrated leverage functions of HestonSLVMCModel and HestonSLVFDMModel.

#include <ql/version.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/models/equity/hestonslvfdmmodel.hpp>
#include <ql/models/equity/hestonslvmcmodel.hpp>
#include <ql/models/marketmodels/browniangenerators/sobolbrowniangenerator.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/fixedlocalvolsurface.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <iterator>
#include <vector>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    const std::vector<Time> sampleTimes = {0.0, 0.03, 0.1, 0.17, 0.25, 0.33, 0.42, 0.5};
    const std::vector<Real> sampleStrikes = {50, 70, 85, 95, 99.5, 100, 101, 107, 120, 150, 250};

    json leverageValues(const LocalVolTermStructure& leverage) {
        json rows = json::array();
        for (Time t : sampleTimes) {
            json row = json::array();
            for (Real k : sampleStrikes)
                row.push_back(leverage.localVol(t, k, true));
            rows.push_back(row);
        }
        return rows;
    }

    ext::shared_ptr<LocalVolTermStructure> skewedLocalVol(const Date& today, const DayCounter& dc) {
        const std::vector<Time> times = {0.05, 0.3, 1.0};
        const std::vector<Real> strikes = {40, 70, 90, 100, 110, 140, 250};
        const auto vols = ext::make_shared<Matrix>(strikes.size(), times.size());
        for (Size i = 0; i < strikes.size(); ++i)
            for (Size j = 0; j < times.size(); ++j)
                (*vols)[i][j] = 0.25 - 0.1 * std::log(strikes[i] / 100.0) + 0.02 * times[j];
        const auto surface = ext::make_shared<FixedLocalVolSurface>(today, times, strikes, vols, dc);
        surface->enableExtrapolation();
        return surface;
    }

}

int main() {
    ReferenceWriter out("heston-slv/heston_slv_calibration", QL_VERSION, "heston_slv_calibration_probe");

    const Date today(15, May, 2026);
    const Date endDate = today + 183;
    const DayCounter dc = Actual365Fixed();
    const Handle<YieldTermStructure> rTS(ext::make_shared<FlatForward>(today, 0.03, dc));
    const Handle<YieldTermStructure> qTS(ext::make_shared<FlatForward>(today, 0.01, dc));
    const Handle<Quote> spot(ext::make_shared<SimpleQuote>(100.0));
    const Handle<LocalVolTermStructure> localVol(skewedLocalVol(today, dc));

    const Handle<HestonModel> hestonModel(ext::make_shared<HestonModel>(
        ext::make_shared<HestonProcess>(rTS, qTS, spot, 0.06, 1.5, 0.08, 0.3, -0.6)));

    for (Real mixingFactor : {1.0, 0.5}) {
        const HestonSLVMCModel model(
            localVol, hestonModel,
            ext::make_shared<SobolBrownianGeneratorFactory>(SobolBrownianGenerator::Diagonal, 1234,
                                                            SobolRsg::JoeKuoD7),
            endDate, 40, 13, 517, {today + 50}, mixingFactor);
        out.addCase(mixingFactor == 1.0 ? "mc" : "mc_mixing", json{{"mixingFactor", mixingFactor}},
                    leverageValues(*model.leverageFunction()));
    }

    // Close to the parameter sets of the C++ test cases, on smaller grids. There are no Rannacher steps: they solve the
    // implicit Euler scheme with BiCGstab, which stops at a residual of 1e-8.
    const struct {
        std::string name;
        Real mixingFactor;
        HestonSLVFokkerPlanckFdmParams params;
    } cases[] = {
        {"fdm_log", 1.0,
         {51, 41, 500, 50, 2.0, 0, 2, 0.1, 1e-4, 10000, 1e-5, 1e-5, 0.0000025, 1.0, 0.1, 0.9, 1e-5,
          FdmHestonGreensFct::Gaussian, FdmSquareRootFwdOp::Log, FdmSchemeDesc::ModifiedCraigSneyd()}},
        {"fdm_plain", 0.7,
         {51, 41, 500, 50, 2.0, 0, 2, 0.1, 1e-4, 10000, 1e-5, 1e-5, 0.0, 1.0, 1.0, 1.0, 1e-6,
          FdmHestonGreensFct::ZeroCorrelation, FdmSquareRootFwdOp::Plain, FdmSchemeDesc::Hundsdorfer()}},
        {"fdm_power", 1.0,
         {51, 41, 500, 50, 2.0, 0, 2, 0.1, 1e-3, 10000, 1e-6, 1e-6, 0.001, 1.0, 0.001, 1.0, 1e-5,
          FdmHestonGreensFct::Gaussian, FdmSquareRootFwdOp::Power, FdmSchemeDesc::Hundsdorfer()}}};

    for (const auto& c : cases) {
        const HestonSLVFDMModel model(localVol, hestonModel, endDate, c.params, true, std::vector<Date>(),
                                      c.mixingFactor);

        json expected;
        // before leverageFunction(): the log is there without another call
        const auto& log = model.logEntries();
        expected["nLogEntries"] = log.size();
        const auto& last = log.back();
        expected["lastTime"] = last.t;
        json prob = json::array();
        for (Size i = 0; i < last.prob->size(); i += 37)
            prob.push_back((*last.prob)[i]);
        expected["lastProb"] = prob;
        expected["leverage"] = leverageValues(*model.leverageFunction());
        out.addCase(c.name, json{{"mixingFactor", c.mixingFactor}}, expected);
    }

    out.write();
    return 0;
}
