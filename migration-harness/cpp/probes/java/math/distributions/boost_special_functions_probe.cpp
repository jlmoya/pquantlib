// The functions that C++ QuantLib takes from Boost: incomplete gamma functions, the non-central chi-squared distribution
// and Student's t distribution. The points cover every method that Boost chooses between.

#include <ql/version.hpp>
#include <ql/types.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/math/distributions/non_central_chi_squared.hpp>
#include <boost/math/distributions/students_t.hpp>
#include "../../common.hpp"

using QuantLib::Real;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;
namespace bm = boost::math;

int main() {
    ReferenceWriter out("math/distributions/boost_special_functions", QL_VERSION, "boost_special_functions_probe");

    const std::vector<Real> shapes = {0.02, 0.05, 0.2, 0.44, 0.5, 0.9, 1.0, 1.3, 1.5, 2.0, 2.5, 3.3, 7.0, 10.5, 14.99,
                                      15.0, 19.7, 25.3, 29.5, 30.0, 40.2, 99.0, 100.5, 150.5, 171.0, 201.0, 500.0, 2500.0, 1.0e5};
    const std::vector<Real> ratios = {1.0e-10, 0.001, 0.01, 0.1, 0.3, 0.6, 0.9, 0.99, 1.0, 1.01, 1.1, 1.5, 2.0, 5.0, 20.0};
    const std::vector<Real> points = {1.0e-9, 1.0e-3, 0.1, 0.3, 0.5, 0.7, 1.0, 1.05, 1.2};
    const std::vector<Real> probabilities = {1.0e-12, 1.0e-8, 1.0e-4, 0.01, 0.1, 0.3, 0.5, 0.7, 0.89, 0.91, 0.99, 0.9999, 1.0 - 1.0e-8};

    for (Real a : shapes) {
        std::vector<Real> x = points, p, q, derivative, pInverse, qInverse;
        for (Real r : ratios)
            x.push_back(a * r);
        for (Real v : x) {
            p.push_back(bm::gamma_p(a, v));
            q.push_back(bm::gamma_q(a, v));
            derivative.push_back(bm::gamma_p_derivative(a, v));
        }
        std::vector<Real> u;
        for (Real v : probabilities) {
            // the smallest shapes have quantiles below the smallest double
            if (std::log(v) / a < -600.0 || std::log1p(-v) / a < -600.0)
                continue;
            u.push_back(v);
            pInverse.push_back(bm::gamma_p_inv(a, v));
            qInverse.push_back(bm::gamma_q_inv(a, v));
        }
        out.addCase("gamma/" + std::to_string(a), json{{"kind", "gamma"}, {"a", a}, {"x", x}, {"u", u}},
                    json{{"lgamma", bm::lgamma(a)}, {"p", p}, {"q", q}, {"derivative", derivative},
                         {"p_inverse", pInverse}, {"q_inverse", qInverse}});
    }

    for (Real df : {0.2, 0.88, 1.0, 2.0, 3.7, 10.0, 100.0, 1000.0}) {
        for (Real ncp : {0.0, 1.0e-4, 0.1, 2.0, 20.0, 49.0, 60.0, 199.0, 250.0, 1500.0}) {
            const bm::non_central_chi_squared_distribution<Real> d(df, ncp);
            std::vector<Real> x, cdf, complement, pdf, quantile;
            // closer to zero Boost starts the density for ncp = 250 from a number with two digits left
            for (Real r : {0.01, 0.1, 0.5, 0.9, 1.0, 1.1, 1.5, 3.0})
                x.push_back(r * (df + ncp));
            for (Real v : x) {
                cdf.push_back(bm::cdf(d, v));
                complement.push_back(bm::cdf(bm::complement(d, v)));
                pdf.push_back(bm::pdf(d, v));
            }
            const std::vector<Real> u = {1.0e-8, 1.0e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 0.9999, 1.0 - 1.0e-8};
            for (Real v : u)
                quantile.push_back(bm::quantile(d, v));
            out.addCase("chi2/" + std::to_string(df) + "/" + std::to_string(ncp),
                        json{{"kind", "chi2"}, {"df", df}, {"ncp", ncp}, {"x", x}, {"u", u}},
                        json{{"cdf", cdf}, {"complement", complement}, {"pdf", pdf}, {"quantile", quantile}});
        }
    }

    for (Real df : {3.0, 4.0, 5.0, 8.0, 15.0, 30.0, 200.0}) {
        const bm::students_t_distribution<Real> d(df);
        std::vector<Real> x = {0.0}, cdf, pdf, quantile;
        for (Real v : {1.0e-8, 0.01, 0.3, 1.0, 1.7, 2.5, 4.0, 7.0, 15.0, 60.0}) {
            x.push_back(v);
            x.push_back(-v);
        }
        for (Real v : x) {
            cdf.push_back(bm::cdf(d, v));
            pdf.push_back(bm::pdf(d, v));
        }
        for (Real v : probabilities)
            quantile.push_back(bm::quantile(d, v));
        out.addCase("student/" + std::to_string(df), json{{"kind", "student"}, {"df", df}, {"x", x}, {"u", probabilities}},
                    json{{"cdf", cdf}, {"pdf", pdf}, {"quantile", quantile}});
    }

    out.write();
    return 0;
}
