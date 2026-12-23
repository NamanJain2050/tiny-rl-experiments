import pytest

from expense.rules import broken_rules


def claim(category, amount, **fields):
    """A claim with safe defaults, so each test only states what matters."""
    base = dict(category=category, amount=amount, receipt=True, days_to_file=5,
                weekday="Tuesday", on_trip=False)
    return {**base, **fields}


# The 10 claims labelled by hand on 23 Dec 2026.
HAND_LABELLED = [
    (claim("taxi", 1850, days=1, days_to_file=4), []),
    (claim("meal", 7200, people=3, days=2, alcohol=False, weekday="Monday"), []),
    (claim("meal", 5000, people=3, days=1, alcohol=False, weekday="Wednesday"), ["R3"]),
    (claim("hotel", 22000, city="Mumbai", nights=2, weekday="Monday"), []),
    (claim("flight", 38000, flight_class="business", flight_hours=5), ["R5"]),
    (claim("team_event", 12000, pre_approved=True, alcohol=False), []),
    (claim("taxi", 450, days=1, receipt=False, days_to_file=1), []),
    (claim("meal", 900, people=1, days=1, alcohol=False, days_to_file=34), ["R2"]),
    (claim("taxi", 700, days=1, weekday="Saturday"), ["R10"]),
    (claim("team_event", 8500, pre_approved=False, alcohol=True, weekday="Friday"), ["R7"]),
]

# Rules the hand-labelled claims don't break, exact limits, and several rules at once.
EXTRA = [
    (claim("other", 501, item="notebook", receipt=False), ["R1"]),
    (claim("other", 500, item="notebook", receipt=False), []),
    (claim("hotel", 27000, city="Jaipur", nights=3), ["R4"]),
    (claim("hotel", 24000, city="Jaipur", nights=3), []),
    (claim("taxi", 2001, days=1), ["R6"]),
    (claim("taxi", 2000, days=1), []),
    (claim("team_event", 10001, pre_approved=False, alcohol=False), ["R8"]),
    (claim("other", 300, item="gift"), ["R9"]),
    (claim("flight", 90000, flight_class="business", flight_hours=7), []),
    (claim("flight", 90000, flight_class="business", flight_hours=6), ["R5"]),
    (claim("meal", 900, people=1, days=1, alcohol=False, days_to_file=30), []),
    (claim("taxi", 700, days=1, weekday="Sunday", on_trip=True), []),
    (claim("meal", 4000, people=1, days=1, alcohol=True, receipt=False), ["R1", "R3", "R7"]),
]


@pytest.mark.parametrize("c, expected", HAND_LABELLED + EXTRA)
def test_broken_rules(c, expected):
    assert broken_rules(c) == expected
