// CreditRisk+ with the two sectors of the example in "Integrating Correlations", Risk, July 1999.
//
// The class left QuantLib with version 1.41. creditriskplus.hpp and .cpp in this folder are from version 1.35.

#include "creditriskplus.cpp"

#include <iomanip>
#include <iostream>

using namespace QuantLib;

int main() {
    std::vector<Real> exposure(1000, 1.0), pd(1000, 0.04);
    std::vector<Size> sector(1000, 0);
    exposure.insert(exposure.end(), 1000, 2.0);
    pd.insert(pd.end(), 1000, 0.02);
    sector.insert(sector.end(), 1000, 1);
    Matrix rho(2, 2, 1.0);
    rho[0][1] = rho[1][0] = 0.50;
    CreditRiskPlus cr(exposure, pd, sector, std::vector<Real>(2, 0.75 * 0.75), rho, 0.1);

    std::cout << std::setprecision(17) << "{\n"
              << "  \"cr_sector0_exposure\": " << cr.sectorExposures()[0] << ",\n"
              << "  \"cr_sector1_exposure\": " << cr.sectorExposures()[1] << ",\n"
              << "  \"cr_sector0_el\": " << cr.sectorExpectedLoss()[0] << ",\n"
              << "  \"cr_sector1_el\": " << cr.sectorExpectedLoss()[1] << ",\n"
              << "  \"cr_sector0_ul\": " << cr.sectorUnexpectedLoss()[0] << ",\n"
              << "  \"cr_sector1_ul\": " << cr.sectorUnexpectedLoss()[1] << ",\n"
              << "  \"cr_exposure\": " << cr.exposure() << ",\n"
              << "  \"cr_expected_loss\": " << cr.expectedLoss() << ",\n"
              << "  \"cr_unexpected_loss\": " << cr.unexpectedLoss() << ",\n"
              << "  \"cr_relative_default_variance\": " << cr.relativeDefaultVariance() << ",\n"
              << "  \"cr_loss_quantile_99\": " << cr.lossQuantile(0.99) << ",\n"
              << "  \"cr_loss_quantile_999\": " << cr.lossQuantile(0.999) << ",\n"
              << "  \"cr_loss_0\": " << cr.loss()[0] << "\n"
              << "}\n";
    return 0;
}
