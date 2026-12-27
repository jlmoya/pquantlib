"""Find T+2 when both Kuala Lumpur and Manila must be open."""

from pquantlib.time.calendars.joint_calendar import JointCalendar, JointCalendarRule
from pquantlib.time.calendars.malaysia import Malaysia
from pquantlib.time.calendars.philippines import Philippines
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_unit import TimeUnit
from pquantlib.utilities.data_formatters import iso_date


def compute(trade: Date) -> tuple[Date, Date, Date]:
    klse, pse = Malaysia(), Philippines()
    both = JointCalendar([klse, pse], JointCalendarRule.JoinHolidays)
    return (
        klse.advance(trade, 2, TimeUnit.Days),
        pse.advance(trade, 2, TimeUnit.Days),
        both.advance(trade, 2, TimeUnit.Days),
    )


def run() -> None:
    print("T+2 business days. Count a joint day only when both markets open.")
    print("Trade       KLSE        PSE         Joint")
    # Philippine Independence Day (June 12) and Malaysia Day (September 16).
    for trade in (Date.from_ymd(10, Month.June, 2026), Date.from_ymd(14, Month.September, 2026)):
        print("  ".join(iso_date(d) for d in (trade, *compute(trade))))


if __name__ == "__main__":
    run()
