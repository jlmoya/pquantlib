// migration-harness/cpp/probes/v143_models_calibration/probe.cpp
//
// CalibratedModel::calibrate with LevenbergMarquardt (ql/models/model.cpp,
// v1.43), end to end:
//
//   toy      a model whose sum of parameters has to meet given targets, so the
//            solution is known: the (weighted) mean of the targets. Runs
//            without weights, with weights, with a fixed parameter and with an
//            additional constraint that keeps the model away from the mean.
//   vasicek  a Vasicek model that has to meet six zero bond prices. No engine
//            and no instrument is involved, so a difference comes from the
//            model, from calibrate() or from the optimizer.
//
// Emits JSON on stdout, stored as references/v143/models/calibration.json.

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/math/optimization/constraint.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/models/model.hpp>
#include <ql/models/shortrate/onefactormodels/vasicek.hpp>

using namespace QuantLib;

namespace {

typedef std::vector<ext::shared_ptr<CalibrationHelper>> Helpers;

template <class C>
std::string list(const C& v) {
    std::ostringstream o;
    o << std::setprecision(17) << "[";
    for (Size i = 0; i < v.size(); ++i)
        o << (i == 0 ? "" : ", ") << v[i];
    o << "]";
    return o.str();
}

class ToyModel : public CalibratedModel {
  public:
    explicit ToyModel(const std::vector<Real>& start) : CalibratedModel(start.size()) {
        for (Size i = 0; i < start.size(); ++i)
            arguments_[i] = ConstantParameter(start[i], NoConstraint());
    }
    Real sum() const {
        Real s = 0.0;
        for (const auto& a : arguments_)
            s += a(0.0);
        return s;
    }
};

class ToyHelper : public CalibrationHelper {
  public:
    ToyHelper(ext::shared_ptr<ToyModel> model, Real target)
    : model_(std::move(model)), target_(target) {}
    Real calibrationError() override { return target_ - model_->sum(); }

  private:
    ext::shared_ptr<ToyModel> model_;
    Real target_;
};

std::string outcome(CalibratedModel& model, const Helpers& helpers) {
    std::ostringstream o;
    const Array params = model.params();
    o << std::setprecision(17) << "\"params\": " << list(params)
      << ", \"end_criteria\": " << static_cast<int>(model.endCriteria())
      << ", \"function_evaluation\": " << model.functionEvaluation()
      << ",\n     \"problem_values\": " << list(model.problemValues())
      << ", \"value\": " << model.value(params, helpers);
    return o.str();
}

void toy(const std::string& name,
         const std::vector<Real>& start,
         const std::vector<Real>& targets,
         const std::vector<Real>& weights,
         const std::vector<bool>& fixed,
         Real upper,
         bool last) {
    auto model = ext::make_shared<ToyModel>(start);
    Helpers helpers;
    for (Real t : targets)
        helpers.push_back(ext::make_shared<ToyHelper>(model, t));
    LevenbergMarquardt method;
    const EndCriteria endCriteria(1000, 100, 1e-12, 1e-12, 1e-12);
    const Constraint constraint =
        upper == Null<Real>() ? Constraint() : Constraint(BoundaryConstraint(-1.0, upper));
    model->calibrate(helpers, method, endCriteria, constraint, weights, fixed);

    std::cout << "    {\"name\": \"" << name << "\", \"start\": " << list(start)
              << ", \"targets\": " << list(targets) << ", \"weights\": " << list(weights)
              << ", \"fixed\": " << list(fixed) << ", \"upper\": ";
    if (upper == Null<Real>())
        std::cout << "null";
    else
        std::cout << upper;
    std::cout << ",\n     " << outcome(*model, helpers) << "}" << (last ? "" : ",") << "\n";
}

class BondHelper : public CalibrationHelper {
  public:
    BondHelper(ext::shared_ptr<Vasicek> model, Time maturity, Real price)
    : model_(std::move(model)), maturity_(maturity), price_(price) {}
    Real calibrationError() override {
        return model_->discountBond(0.0, maturity_, model_->r0()) / price_ - 1.0;
    }

  private:
    ext::shared_ptr<Vasicek> model_;
    Time maturity_;
    Real price_;
};

void vasicek(const std::string& name,
             const std::vector<Real>& weights,
             const std::vector<bool>& fixed,
             bool last) {
    const std::vector<Time> maturities = {1.0, 2.0, 3.0, 5.0, 7.0, 10.0};
    const std::vector<Real> prices = {0.978, 0.951, 0.921, 0.857, 0.792, 0.701};
    auto model = ext::make_shared<Vasicek>(0.02, 0.1, 0.05, 0.01, 0.0);
    Helpers helpers;
    for (Size i = 0; i < prices.size(); ++i)
        helpers.push_back(ext::make_shared<BondHelper>(model, maturities[i], prices[i]));
    const Array start = model->params();
    const Real startValue = model->value(start, helpers);
    LevenbergMarquardt method;
    const EndCriteria endCriteria(1000, 500, 1e-8, 1e-8, 1e-8);
    model->calibrate(helpers, method, endCriteria, Constraint(), weights, fixed);

    std::cout << "    {\"name\": \"" << name << "\", \"weights\": " << list(weights)
              << ", \"fixed\": " << list(fixed) << ",\n     \"r0\": " << model->r0()
              << ", \"start\": " << list(start) << ", \"start_value\": " << std::setprecision(17)
              << startValue << ",\n     \"maturities\": " << list(maturities)
              << ", \"prices\": " << list(prices) << ",\n     " << outcome(*model, helpers) << "}"
              << (last ? "" : ",") << "\n";
}

} // namespace

int main() {
    const Real none = Null<Real>();

    std::cout << "{\n  \"toy\": [\n";
    toy("mean", {0.0}, {0.10, 0.20, 0.30}, {}, {}, none, false);
    toy("two targets", {0.0}, {0.10, 0.20}, {}, {}, none, false);
    toy("weights", {0.0}, {0.10, 0.30}, {3.0, 1.0}, {}, none, false);
    toy("fixed parameter", {0.10, 0.0}, {0.20, 0.20}, {}, {true, false}, none, false);
    toy("mean outside the constraint", {0.0}, {0.10, 0.20, 0.30}, {}, {}, 0.15, true);
    std::cout << "  ],\n  \"vasicek\": [\n";
    vasicek("speed and level", {}, {false, false, true, true}, false);
    vasicek("weights", {5.0, 1.0, 1.0, 1.0, 1.0, 0.0}, {false, false, true, true}, false);
    vasicek("speed, level and volatility", {}, {false, false, false, true}, false);
    vasicek("level", {}, {true, false, true, true}, true);
    std::cout << "  ]\n}" << std::endl;
    return 0;
}
