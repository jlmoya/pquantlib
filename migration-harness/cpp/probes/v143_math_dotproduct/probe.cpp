// migration-harness/cpp/probes/v143_math_dotproduct/probe.cpp
//
// DotProduct and Norm2 (ql/math/array.hpp) on vectors of many lengths, and the
// classes that use them: BiCGstab, GMRES and HouseholderReflection. The sum
// runs from the first element to the last. A library that adds in blocks gives
// other last bits as soon as the vectors have more than a few elements.
//
// Element i of the two vectors is sin(1.7 i + 0.3) / (i + 1) and
// cos(0.9 i) * (i % 7 + 1); the matrix of the solvers has the diagonal
// 4 + sin(i), -1.3 below it, -0.9 above it and 0.05 at a distance of 7.
//
// Emits JSON on stdout; redirect to references/v143/math/dotproduct.json.

#include <ql/math/matrixutilities/bicgstab.hpp>
#include <ql/math/matrixutilities/gmres.hpp>
#include <ql/math/matrixutilities/householder.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>

using namespace QuantLib;

namespace {

    Array first(Size n) {
        Array v(n);
        for (Size i = 0; i < n; ++i)
            v[i] = std::sin(1.7 * i + 0.3) / (i + 1.0);
        return v;
    }

    Array second(Size n) {
        Array v(n);
        for (Size i = 0; i < n; ++i)
            v[i] = std::cos(0.9 * i) * (i % 7 + 1.0);
        return v;
    }

    Array apply(const Array& x) {
        const Size n = x.size();
        Array y(n);
        for (Size i = 0; i < n; ++i) {
            Real s = (4.0 + std::sin(Real(i))) * x[i];
            if (i > 0)
                s += -1.3 * x[i - 1];
            if (i + 1 < n)
                s += -0.9 * x[i + 1];
            if (i >= 7)
                s += 0.05 * x[i - 7];
            if (i + 7 < n)
                s += 0.05 * x[i + 7];
            y[i] = s;
        }
        return y;
    }

    template <class V>
    void print(const char* name, const V& v) {
        std::cout << "\"" << name << "\": [";
        bool isFirst = true;
        for (Real x : v) {
            std::cout << (isFirst ? "" : ", ") << x;
            isFirst = false;
        }
        std::cout << "]";
    }

}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"products\": [";
    for (Size n = 1; n <= 200; n += (n < 40 ? 1 : 16)) {
        const Array a = first(n), b = second(n);
        std::cout << (n == 1 ? "" : ",") << "\n    {\"n\": " << n << ", ";
        print("a", a);
        std::cout << ", ";
        print("b", b);
        std::cout << ", \"dot\": " << DotProduct(a, b) << ", \"norm_a\": " << Norm2(a)
                  << ", \"norm_b\": " << Norm2(b) << "}";
    }
    std::cout << "\n  ],\n  \"solvers\": [";
    for (Size n : {20, 60, 150}) {
        const Array b = second(n);
        const auto bicg = BiCGstab(apply, 200, 1e-8).solve(b);
        const auto gmres = GMRES(apply, 100, 1e-8).solve(b);
        const Array e = [&] { Array v(n, 0.0); v[0] = 1.0; return v; }();
        const Array reflected = HouseholderReflection(e)(b);
        const Array transformed = HouseholderTransformation(first(n))(b);
        // the inputs too: the sine and cosine of another system can have another last bit
        Array sines(n);
        for (Size i = 0; i < n; ++i)
            sines[i] = std::sin(Real(i));
        std::cout << (n == 20 ? "" : ",") << "\n    {\"n\": " << n << ", ";
        print("sines", sines);
        std::cout << ", ";
        print("a", first(n));
        std::cout << ", ";
        print("b", b);
        std::cout << ", \"bicgstab_iterations\": " << bicg.iterations
                  << ", \"bicgstab_error\": " << bicg.error << ", ";
        print("bicgstab", bicg.x);
        std::cout << ", ";
        print("gmres_errors", gmres.errors);
        std::cout << ", ";
        print("gmres", gmres.x);
        std::cout << ", ";
        print("reflected", reflected);
        std::cout << ", ";
        print("transformed", transformed);
        std::cout << "}";
    }
    std::cout << "\n  ]\n}\n";
}
