#include <ql/version.hpp>
#include <ql/utilities/dataparsers.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("time/formatted_dates", QL_VERSION, "formatted_dates_probe");
    const auto check = [&](const std::string& input, const std::string& format) {
        const json inputs = {{"input", input}, {"format", format}};
        try {
            out.addCase(input, inputs, DateParser::parseFormatted(input, format).serialNumber());
        } catch (const std::exception& e) {
            out.addCase(input, inputs, e.what());
        }
    };
    check("16-Sep-2015", "%d-%b-%Y");
    check("Wednesday, September 16 2015", "%A, %B %d %Y");
    check("Wed Sep 16 15", "%a %b %d %y");
    check("Jan  9 99", "%b %e %y");
    check(" 9 Jan 99", "%e %b %y");
    check("2016-060", "%Y-%j");
    check("2015-366", "%Y-%j");
    check("2015-09-16", "%Y-%m-%d");
    check("20150916", "%Y%m%d");
    check("2015%09%16", "%Y%%%m%%%d");
    check("2015/09/16", "%Y-%m-%d");
    check("Tue, 16 Sep 2015", "%a, %d %b %Y");
    check("2015 Sep", "%Y %b");
    check("2015", "%Y");

    // Exercise the entire century, including both sides of the strptime pivot.
    for (int y = 0; y < 100; ++y)
        check(std::to_string(100 + y).substr(1) + "-12-31", "%y-%m-%d");
    for (const auto& input : {"00", "01", "68", "69", "70", "99", "7", "xx", "not-a-year"})
        check(input, "%y");
    for (const auto& input : {"29/02/00", "29/02/68", "29/02/69", "29/02/72", "29/02/99", "01/01/9", "01/01/xx"})
        check(input, "%d/%m/%y");
    check("max-12-31", "%y-%m-%d");
    check("not-a-date-12-31", "%y-%m-%d");
    check("9-12-31", "%y-%m-%d");
    check("xx-12-31", "%y-%m-%d");
    check("9x-12-31", "%y-%m-%d");
    check("NOT-A-DATE-TIME", "%y");
    check("991231", "%y%m%d");
    check("99/12/31", "%y-%m-%d");
    check("2015 69", "%Y %y");
    check("69 2015", "%y %Y");

    // Named fields, padding, and separators.
    check("mON, 16 sEP 69", "%a, %d %b %y");
    check("THURSDAY, december 31 99", "%A, %B %d %y");
    check("Foo, 16 Sep 2015", "%a, %d %b %Y");
    check("Funday 2015", "%A %Y");
    check("16-Xxx-2015", "%d-%b-%Y");
    check("16-Sep-2016", "%d-%B-%Y");
    check("16September2015", "%d%B%Y");
    check("16Sep2015", "%d%b%Y");
    check("Jan 09 99", "%b %e %y");
    check("Jan 1  99", "%b %e %y");
    check("2015-01- 9", "%Y-%m-%d");
    check("2016-01- 9", "%Y-%m-%e");
    check("2015/09/17", "%Y%%%m%%%d");
    check("2015é09é16", "%Y-%m-%d");
    check("2015é09é17", "%Yé%mé%d");
    check("2015xy09zz16", "%Y--%m--%d");
    check("2015-09-16extra", "%Y-%m-%d");
    check("  \t2015-09-16", "%Y-%m-%d");
    check("2015-09-16%", "%Y-%m-%d%");
    check("2015-09-16 13", "%Y-%m-%d %Q");
    check("2015-09-16 12", "%Y-%m-%d %H");

    for (const auto& input : {"2015-000", "2015-001", "2015-060", "2015-365", "2016-366", "2016-367",
                              "2016-60", "2199-366", "1900-366", "1400-001"})
        check(input, "%Y-%j");
    check("060-00", "%j-%y");
    check("99-366", "%y-%j");
    check("2015-02-31-060", "%Y-%m-%d-%j");
    check("2015-13-01-060", "%Y-%m-%d-%j");
    check("060", "%j");
    check("9999-366", "%Y-%j");

    // Missing fields, failed extraction, invalid Gregorian dates and QuantLib limits.
    for (const auto& input : {"", "   ", "not-a-date", "201", "2016", "2015-", "2015-09", "2015-09-",
                              "2015-9-16", "2015-09-1", "2015-0x-16", "2015-09-xx", "2015-00-16", "2015-13-16",
                              "2015-09-00", "2015-09-31", "2015-09-32", "2015-02-29", "2016-02-29", "2100-02-29",
                              "1399-12-31", "1400-01-01", "1899-12-30", "1900-12-31", "1901-01-01", "2199-12-31",
                              "2200-01-01", "9999-12-31", "not-a-date-time", "+infinity", "-infinity",
                              "minimum-date-time", "maximum-date-time"})
        check(input, "%Y-%m-%d");
    check("2015-Jan-01", "");
    check("12-31", "%m-%d");
    check("2015-13-09", "%Y-%m-%m");
    check("2015-09-10", "%Y-%m-%m");
    // A later field cannot replace an out-of-range component.
    check("1399-2015", "%Y-%Y");
    check("2015-32-16", "%Y-%d-%d");
    check("2015-00-17", "%Y-%e-%d");
    check("2015-367-001", "%Y-%j-%j");
    check("2015-02-29-28", "%Y-%m-%d-%d");
    check("1899-364", "%Y-%j");

    // Failed fields can consume a prefix or identify a special date.
    check("1-infinity", "%y");
    check("min-03-04", "%y-%m-%d");
    check("2015--INFINITY", "%Y-%m");
    check("2015-+Infinity", "%Y-%B");
    check("-Infinity!", "%a");
    check("2015-09-minimum-date-time", "%Y-%m-%d");
    check("2015-maximum-date-time", "%Y-%j");
    check("2015-01-2 ", "%Y-%m-%e");
    check("2015-01-  ", "%Y-%m-%e");

    // Literals consume stream bytes, even across a multibyte separator.
    check("2015é09/18", "%Y--%m/%d");
    check("2015xy09/19", "%Yé%m/%d");
    check("2015🌐09/20", "%Y----%m/%d");
    check("2015/09/21", "%Y%é%m/%d");
    out.write();
}
