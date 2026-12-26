"""Bonds whose notional goes down, and up.

# C++ parity: test-suite/amortizingbond.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.daycounters.business_252 import Business252
from pquantlib.instruments.bond import Bond
from pquantlib.instruments.bonds.amortizing_fixed_rate_bond import (
    AmortizingFixedRateBond,
    sinking_notionals,
    sinking_schedule,
)
from pquantlib.interest_rate import InterestRate
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.brazil import Brazil
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.compounding import Compounding
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, date

# A rate, and the payment of Excel's function pmt with Nper = 360 and PV = 100.0.
_PAYMENTS = (
    (0.0, 0.277777778),
    (0.01, 0.321639520),
    (0.02, 0.369619473),
    (0.03, 0.421604034),
    (0.04, 0.477415295),
    (0.05, 0.536821623),
    (0.06, 0.599550525),
    (0.07, 0.665302495),
    (0.08, 0.733764574),
    (0.09, 0.804622617),
    (0.10, 0.877571570),
    (0.11, 0.952323396),
    (0.12, 1.028612597),
)


def test_amortizing_fixed_rate_bond() -> None:
    reference_date = ObservableSettings().evaluation_date_or_today()
    length, frequency = Period(30, TimeUnit.Years), Frequency.Monthly
    tolerance = 1.0e-6

    with Checks() as checks:
        for rate, payment in _PAYMENTS:
            schedule = sinking_schedule(reference_date, length, frequency, NullCalendar())
            notionals = sinking_notionals(length, frequency, rate, 100.0)
            bond = AmortizingFixedRateBond(0, notionals, schedule, [rate], ActualActual(Convention.ISMA))

            cashflows = bond.cashflows()
            checks.equal(len(cashflows), 720, f"number of payments for {rate}")
            for k in range(len(cashflows) // 2):
                coupon, principal = cashflows[2 * k].amount(), cashflows[2 * k + 1].amount()
                checks.close(coupon + principal, payment, tolerance, f"payment {k} for {rate}")
                expected_coupon = notionals[k] * rate / int(frequency)
                checks.close(coupon, expected_coupon, tolerance, f"coupon {k} for {rate}")


# The Brazilian corporate bond RISF11 (ISIN BRRISFDBS005), from the site of its fiduciary agent
# (pentagonotrustee.com.br): notional, amortization and coupon of each month. The coupon paid in December 2024
# is not the one of the site, which does not have the new holiday "Black Awareness Day" of November.
_RISF11 = (
    (1000.0, 16.667, 5.97950399),
    (983.333, 16.66651102, 4.85474255),
    (966.66648898, 16.66629694, 5.27619136),
    (950.00019204, 16.66680337, 5.18522454),
    (933.33338867, 16.66653432, 5.33753111),
    (916.66685434, 16.66683675, 5.24221882),
    (900.00001759, 16.66710033, 4.91231709),
    (883.33291726, 16.66672548, 4.59116258),
    (866.66619177, 16.66685753, 4.73037674),
    (849.99933423, 16.66678695, 4.63940686),
    (833.33254728, 16.66665095, 4.54843737),
    (816.66589633, 16.66651761, 3.81920094),
    (799.99937871, 16.66638706, 4.78359948),
    (783.33299165, 16.66697606, 3.86733691),
    (766.66601558, 16.66655251, 4.38439657),
    (749.99946306, 16.66648807, 4.09359456),
    (733.33297499, 16.66645852, 4.00262671),
    (716.66651646, 16.66679651, 4.2853103),
    (699.99971995, 16.66699333, 3.82068947),
    (683.33272661, 16.6664852, 3.55165259),
    (666.6662414, 16.66665604, 3.46502778),
    (649.99958536, 16.66663937, 3.71720657),
    (633.33294599, 16.66678981, 3.62189368),
    (616.66615618, 16.6666362, 2.88388676),
    (599.99951997, 16.66678667, 3.58769952),
    (583.3327333, 16.66639952, 2.72800044),
    (566.66633377, 16.66679021, 3.3883836),
    (549.99954356, 16.66663617, 3.001969),
    (533.33290739, 16.66665336, 2.91100034),
    (516.66625403, 16.66662002, 3.08940793),
    (499.999634, 16.6664878, 2.59877059),
    (483.33314619, 16.66677688, 2.63809514),
    (466.6663693, 16.66652271, 2.42551945),
    (449.99984658, 16.66664432, 2.45615766),
    (433.33320226, 16.66686163, 2.59111761),
    (416.66634063, 16.66665363, 1.94857222),
    (399.999687, 16.66678696, 2.28751141),
    (383.33290004, 16.66654783, 1.79268582),
    (366.66635221, 16.66681904, 2.19248291),
    (349.99953317, 16.66662777, 1.81913832),
    (333.33290539, 16.66664527, 1.90625855),
    (316.66626012, 16.6667786, 1.89350716),
    (299.99948151, 16.66677119, 1.48110584),
    (283.33271031, 16.66676335, 1.62031828),
    (266.66594695, 16.66662168, 1.38600825),
    (249.99932526, 16.66670502, 1.23425366),
    (233.33262024, 16.66671573, 1.39521333),
    (216.6659045, 16.66659137, 1.06968563),
    (199.99931312, 16.66654276, 1.03950542),
    (183.33277035, 16.66659882, 1.00065409),
    (166.66617153, 16.66661715, 0.90968563),
    (149.99955437, 16.66660049, 0.81871706),
    (133.33295388, 16.66661924, 0.79726493),
    (116.66633464, 16.66660257, 0.63678002),
    (99.99973207, 16.66665534, 0.57187676),
    (83.33307672, 16.66661534, 0.49829046),
    (66.66646137, 16.66661534, 0.31177086),
    (49.99984602, 16.66659867, 0.27290565),
    (33.33324734, 16.66662367, 0.1906256),
    (16.66662367, 16.66662367, 0.08662552),
)


def test_brazilian_amortizing_fixed_rate_bond() -> None:
    issue_date = date(2, Month.March, 2020)
    schedule = Schedule.from_rule(
        issue_date,
        date(2, Month.March, 2025),
        Period.from_frequency(Frequency.Monthly),
        Brazil(Brazil.Market.Settlement),
        BusinessDayConvention.Unadjusted,
        BusinessDayConvention.Unadjusted,
        DateGeneration.Backward,
        False,
    )
    coupons = (
        FixedRateLeg(schedule)
        .with_notionals([notional for notional, _, _ in _RISF11])
        .with_coupon_rates(
            [InterestRate(0.0675, Business252(Brazil()), Compounding.Compounded, Frequency.Annual)]
        )
        .with_payment_adjustment(BusinessDayConvention.Following)
        .build()
    )
    cashflows = Bond(0, schedule.calendar, issue_date, coupons).cashflows()

    with Checks() as checks:
        checks.equal(len(cashflows), 2 * len(_RISF11), "number of payments")
        for k in range(len(cashflows) // 2):
            _, amortization, coupon = _RISF11[k]
            checks.close(cashflows[2 * k].amount(), coupon, 1.0e-6, f"coupon {k}")
            checks.close(cashflows[2 * k + 1].amount(), amortization, 1.0e-6, f"amortization {k}")


def test_amortizing_fixed_rate_bond_with_draw_down() -> None:
    issue_date = date(19, Month.May, 2012)
    calendar = UnitedStates(UnitedStates.Market.GovernmentBond)
    schedule = Schedule.from_rule(
        issue_date,
        date(25, Month.May, 2017),
        Period.from_frequency(Frequency.Semiannual),
        calendar,
        BusinessDayConvention.Unadjusted,
        BusinessDayConvention.Unadjusted,
        DateGeneration.Backward,
        False,
    )
    nominals = [100.0, 100.0, 100.5, 100.5, 101.5, 101.5, 90.0, 80.0, 70.0, 60.0]
    leg = (
        FixedRateLeg(schedule)
        .with_notionals(nominals)
        .with_coupon_rates([0.042], Actual360())
        .with_payment_adjustment(BusinessDayConvention.Unadjusted)
        .with_payment_calendar(calendar)
        .build()
    )
    cashflows = Bond(3, calendar, issue_date, leg).cashflows()

    with Checks() as checks:
        checks.close(cashflows[2].amount(), nominals[1] - nominals[2], 1e-8, "first draw-down")
        checks.close(cashflows[5].amount(), nominals[3] - nominals[4], 1e-8, "second draw-down")
        checks.close(cashflows[8].amount(), nominals[5] - nominals[6], 1e-8, "first amortization")
