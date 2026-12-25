// migration-harness/cpp/probes/legacy/libormarketmodels/lm_fixed_volatility_probe.cpp
// LmFixedVolatilityModel: volatilities at, between and outside the start times, and the constructor's checks.

#include <ql/version.hpp>
#include <ql/legacy/libormarketmodels/lmfixedvolmodel.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("legacy/libormarketmodels/lm_fixed_volatility", QL_VERSION, "lm_fixed_volatility_probe");

    struct Case { std::string name; std::vector<Real> vols; std::vector<Time> starts; };
    for (const Case& c : std::vector<Case>{
             {"four", {0.21, 0.18, 0.16, 0.13}, {0.0, 0.5, 1.0, 2.0}},
             {"two", {0.30, 0.25}, {0.25, 0.75}},
             {"late_start", {0.21, 0.18, 0.16}, {1.0, 1.5, 3.0}},
             {"one", {0.21}, {0.5}},
             {"sizes_differ", {0.21, 0.18, 0.16}, {0.0, 0.5}},
             {"times_repeat", {0.21, 0.18, 0.16}, {0.0, 0.5, 0.5}},
             {"times_fall", {0.21, 0.18, 0.16}, {0.0, 0.5, 0.25}}}) {
        const json inputs{{"volatilities", c.vols}, {"start_times", c.starts}};
        ext::shared_ptr<LmFixedVolatilityModel> model;
        std::string error;
        try {
            model = ext::make_shared<LmFixedVolatilityModel>(Array(c.vols.begin(), c.vols.end()), c.starts);
        } catch (const std::exception& e) {
            error = e.what();
        }
        json points = json::array();
        if (model != nullptr) {
            std::vector<Time> times;
            for (Size i = 0; i < c.starts.size(); ++i) {
                times.push_back(c.starts[i]);
                if (i > 0) {
                    times.push_back(0.5 * (c.starts[i - 1] + c.starts[i]));
                    times.push_back(std::nextafter(c.starts[i], 0.0));
                }
            }
            times.push_back(c.starts.front() - 0.01);
            times.push_back(c.starts.back() + 0.01);
            for (Time t : times) {
                json p{{"t", t}, {"error", ""}};
                try {
                    const Array v = model->volatility(t);
                    p["volatilities"] = std::vector<Real>(v.begin(), v.end());
                    // the single volatility of a rate that has already started is not defined in C++
                    json single = json::array();
                    for (Size i = 0; i < v.size(); ++i)
                        single.push_back(v[i] == 0.0 ? json(nullptr) : json(model->volatility(i, t, Array())));
                    p["single"] = single;
                } catch (const std::exception& e) {
                    p["error"] = e.what();
                }
                points.push_back(p);
            }
        }
        out.addCase(c.name, inputs,
                    json{{"error", error}, {"size", model != nullptr ? model->size() : 0}, {"points", points}});
    }
    out.write();
    return 0;
}
