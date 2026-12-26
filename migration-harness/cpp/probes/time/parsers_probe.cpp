// Emit reference outputs for PeriodParser.parse and DateParser.parseISO.
// DateParser.parseFormatted is not probed: the C++ implementation delegates
// to boost::date_time's locale-driven facets, which we deliberately diverge
// from in the Python port (Python uses strptime-style format codes).

#include <ql/errors.hpp>
#include <ql/utilities/dataparsers.hpp>
#include <ql/time/period.hpp>
#include <ql/time/date.hpp>
#include <ql/time/timeunit.hpp>

#include <iostream>
#include <stdexcept>

using namespace QuantLib;

namespace {

const char* uname(TimeUnit u) {
    switch (u) {
      case Days:   return "Days";
      case Weeks:  return "Weeks";
      case Months: return "Months";
      case Years:  return "Years";
      default:     return "?";
    }
}

}  // namespace

int main() {
    std::cout << "{\n";

    // --- PeriodParser.parse: single + composite + signed + case-insensitive
    const std::string period_inputs[] = {
        "1D", "1d",       // case-insensitive
        "7D",  "30D",
        "1W",  "2W",
        "1M",  "6M", "12M",
        "1Y",  "2Y",
        "1Y6M",           // composite: 1Y + 6M = 18M
        "2Y3M",           // 2Y + 3M = 27M
        "1W3D",           // 1W + 3D = 10D
        "-3M",            // negative
        "+5D",            // explicit positive
    };
    std::cout << "  \"period_parse\": [\n";
    {
        bool first = true;
        for (const auto& s : period_inputs) {
            if (!first) std::cout << ",\n";
            Period p = PeriodParser::parse(s);
            std::cout << "    {\"input\": \"" << s
                      << "\", \"length\": " << p.length()
                      << ", \"units\": \"" << uname(p.units()) << "\"}";
            first = false;
        }
        std::cout << "\n  ],\n";
    }

    // --- PeriodParser.parse: what it refuses, and odd texts that it accepts
    const std::string odd_inputs[] = {
        "", "M", "5", "DD", "12", "123", "x1", "1Y6", "1Y6M3", "1Mx", "xM", "xDM", "+M", "-D", "1+M", "--1M",
        "+-1M", "YM", "1YM", "1DD", "1.5M", "1 M", " 1M", "1M ", "x12Y", "1x2Y", "1_0D", "3-5W", "0Y", "0D0M",
        "007D", "1Y1D", "1M1W", "0Y1W", "1y-6m", "2147483647D", "2147483648D", "-2147483648D",
        "99999999999999999999Y", "1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D",
        "1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D1D10D",
        "00000000000000000000000000000000000000000000000001", "000000000000000000000000000000000000000000000000001"};
    std::cout << "  \"period_parse_odd\": [\n";
    {
        bool first = true;
        for (const auto& s : odd_inputs) {
            if (!first) std::cout << ",\n";
            std::cout << "    {\"input\": \"" << s << "\", ";
            try {
                const Period p = PeriodParser::parse(s);
                std::cout << "\"length\": " << p.length() << ", \"units\": \"" << uname(p.units()) << "\"}";
            } catch (const std::exception& e) {
                std::cout << "\"message\": \"" << e.what() << "\"}";
            }
            first = false;
        }
        std::cout << "\n  ],\n";
    }

    // --- DateParser.parseISO
    const std::string date_inputs[] = {
        "1901-01-01",
        "2024-01-15",
        "2024-02-29",     // leap day
        "2024-12-31",
        "2025-05-23",     // today
        "2199-12-31",     // max
    };
    std::cout << "  \"date_parse_iso\": [\n";
    {
        bool first = true;
        for (const auto& s : date_inputs) {
            if (!first) std::cout << ",\n";
            Date d = DateParser::parseISO(s);
            std::cout << "    {\"input\": \"" << s
                      << "\", \"serial\": " << d.serialNumber()
                      << ", \"y\": " << d.year()
                      << ", \"m\": " << static_cast<int>(d.month())
                      << ", \"d\": " << d.dayOfMonth() << "}";
            first = false;
        }
        std::cout << "\n  ],\n";
    }

    // --- DateParser.parseISO: what it refuses, and odd texts that it accepts. A number that cannot be read is
    //     reported by std::stoi itself, everything else by the library.
    const std::string odd_dates[] = {
        "", "2024-1-1", "2024-01-01 ", "2024/01/01", "2024-0101-", "xxxx-xx-xx", "2024-xx-01", "2024-01-xx", "    -01-01",
        "2024-  -01", "2024---01", "2024-00-15", "2024-13-15", "1900-01-01", "2200-01-01", "1900-13-32", "0024-01-01",
        "2024-02-30", "2023-02-29", "2024-01-00", "2024-01-32", "-999-01-01", "+999-01-01", "2024-+1-+2", "2024--1-01",
        "2024-01--1", " 999-01-01", "2024- 1- 2", "2024-1x-2x", "20x4-01-01", "2024-01-1 "};
    std::cout << "  \"date_parse_iso_odd\": [\n";
    {
        bool first = true;
        for (const auto& s : odd_dates) {
            if (!first) std::cout << ",\n";
            std::cout << "    {\"input\": \"" << s << "\", ";
            try {
                const Date d = DateParser::parseISO(s);
                std::cout << "\"serial\": " << d.serialNumber() << "}";
            } catch (const Error& e) {
                std::cout << "\"message\": \"" << e.what() << "\"}";
            } catch (const std::invalid_argument&) {
                std::cout << "\"invalid_argument\": true}";
            }
            first = false;
        }
        std::cout << "\n  ]\n";
    }

    std::cout << "}\n";
    return 0;
}
