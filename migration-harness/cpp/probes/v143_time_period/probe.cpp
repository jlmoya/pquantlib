// migration-harness/cpp/probes/v143_time_period/probe.cpp
//
// Pins the Period relations and arithmetic on every ordered pair of a set of
// periods, including the pairs C++ refuses.
//
// operator== is !(p1 < p2 || p2 < p1), so 60M == 5Y and any two zero-length
// periods are equal, while 1M == 30D throws because the comparison cannot be
// decided. The negative periods are here on purpose: for them the day limits
// are the wrong way round (min > max), so v1.43 answers "less" in both
// directions for -1M and -29D instead of throwing.
//
// A relation is 0, 1 or the message of the exception. A Period is
// [length, unit], or the message.
//
// Emits JSON on stdout; stored as references/v143/time/period.json.

#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <ql/errors.hpp>
#include <ql/time/period.hpp>

using namespace QuantLib;

namespace {

std::string json(const Period& p) {
    std::ostringstream out;
    out << "[" << p.length() << ", " << Integer(p.units()) << "]";
    return out.str();
}

std::string relation(const std::function<bool()>& f) {
    try {
        return f() ? "1" : "0";
    } catch (const std::exception& e) {
        return "\"" + std::string(e.what()) + "\"";
    }
}

std::string period(const std::function<Period()>& f) {
    try {
        return json(f());
    } catch (const std::exception& e) {
        return "\"" + std::string(e.what()) + "\"";
    }
}

template <class Holder>
std::string text(const std::function<Holder()>& f) {
    try {
        std::ostringstream out;
        out << f();
        return "\"" + out.str() + "\"";
    } catch (const std::exception& e) {
        return "\"error: " + std::string(e.what()) + "\"";
    }
}

} // namespace

int main() {
    const std::vector<Period> ps = {
        {0, Days},    {0, Weeks},    {0, Months},  {0, Years},   {1, Days},    {7, Days},
        {14, Days},   {29, Days},    {32, Days},   {365, Days},  {367, Days},  {-7, Days},
        {-29, Days},  {-40, Days},   {1, Weeks},   {2, Weeks},   {60, Weeks},  {-1, Weeks},
        {1, Months},  {12, Months},  {13, Months}, {60, Months}, {-1, Months}, {-12, Months},
        {1, Years},   {2, Years},    {5, Years},   {-1, Years},  {1, Hours},   {24, Hours}};

    std::cout << "{\n  \"pairs\": [\n";
    bool first = true;
    for (const auto& a : ps) {
        for (const auto& b : ps) {
            std::cout << (first ? "" : ",\n") << "    {\"a\": " << json(a) << ", \"b\": " << json(b)
                      << ", \"lt\": " << relation([&] { return a < b; })
                      << ", \"eq\": " << relation([&] { return a == b; })
                      << ", \"ne\": " << relation([&] { return a != b; })
                      << ", \"gt\": " << relation([&] { return a > b; })
                      << ", \"le\": " << relation([&] { return a <= b; })
                      << ", \"ge\": " << relation([&] { return a >= b; })
                      << ", \"add\": " << period([&] { return a + b; })
                      << ", \"sub\": " << period([&] { return a - b; }) << "}";
            first = false;
        }
    }

    std::cout << "\n  ],\n  \"divisions\": [\n";
    first = true;
    for (const auto& a : ps) {
        for (Integer n : {-3, 0, 1, 2, 5, 7, 12}) {
            std::cout << (first ? "" : ",\n") << "    {\"a\": " << json(a) << ", \"n\": " << n
                      << ", \"value\": " << period([&] { return a / n; }) << "}";
            first = false;
        }
    }

    std::cout << "\n  ],\n  \"single\": [\n";
    first = true;
    std::vector<Period> singles = ps;
    singles.emplace_back(3, Minutes);
    singles.emplace_back(4, Seconds);
    singles.emplace_back(5, Milliseconds);
    for (const auto& a : singles) {
        std::cout << (first ? "" : ",\n") << "    {\"a\": " << json(a)
                  << ", \"normalized\": " << period([&] { return a.normalized(); })
                  << ", \"short\": "
                  << text<detail::short_period_holder>([&] { return io::short_period(a); })
                  << ", \"long\": "
                  << text<detail::long_period_holder>([&] { return io::long_period(a); }) << "}";
        first = false;
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
