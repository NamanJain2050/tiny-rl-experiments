from collections import Counter

import pytest

from expense.generate import HELD_BACK
from expense.policy import EXAMPLES
from expense.rules import broken_rules
from expense.taskset import build_test, build_train, full_reply, parse_checks, parse_rules, score_reply


@pytest.mark.parametrize(
    "reply, rules, expected",
    [
        ("RULES: NONE", [], 1),
        ("RULES: R1, R3", ["R1", "R3"], 1),
        ("RULES: R3,R1", ["R1", "R3"], 1),  # order and spacing don't matter
        ("rules: r1", ["R1"], 1),  # nor do capitals
        ("\n\nRULES: R4\n", ["R4"], 1),  # blank lines around it are fine
        ("R4: 9,000 a night, over 8,000, BROKEN\nRULES: R4", ["R4"], 1),  # working comes first
        ("RULES: R4\nThe hotel is over the limit.", ["R4"], 0),  # but nothing comes after
        ("R4: 9,000 a night, over 8,000, BROKEN", ["R4"], 0),  # working alone is not an answer
        ("R4: OK\nRULES: R4", ["R4"], 1),  # only the last line is scored, not the working
        ("RULES: R1", ["R1", "R3"], 0),  # missed one
        ("RULES: R1, R3, R7", ["R1", "R3"], 0),  # one too many
        ("RULES: NONE", ["R1"], 0),
        ("RULES: NONE.", [], 0),
        ("RULES: NONE, R1", ["R1"], 0),
        ("RULES: R11", ["R1"], 0),
        ("RULES: R1\nRULES: NONE", ["R1"], 0),  # one answer only
        ("RULES: R1\nRULES: R1", ["R1"], 0),
        ("REJECT R1", ["R1"], 0),
        ("", [], 0),  # no reply is not an approval
    ],
)
def test_score_reply(reply, rules, expected):
    assert score_reply(reply, rules) == expected


def test_wrong_format_is_not_the_same_as_none():
    assert parse_rules("RULES: NONE") == set()
    assert parse_rules("nothing broken") is None


def test_parse_checks():
    reply = "R1: receipt attached, OK\n- **R3:** 16,160 / 9 = 1,796, over 1,500, BROKEN\nRULES: R3"
    assert parse_checks(reply) == {"R1": False, "R3": True}
    assert parse_checks("RULES: R3") == {}
    assert sum(parse_checks(full_reply(["R1", "R3"])).values()) == 2


def test_examples_in_the_instructions():
    # the same two claims as data, so rules.py decides the right answers
    common = {"receipt": True, "alcohol": False}
    meal = {**common, "category": "meal", "people": 3, "days": 2, "weekday": "Tuesday", "amount": 10200,
            "days_to_file": 12, "on_trip": False}
    hotel = {**common, "category": "hotel", "city": "Mumbai", "nights": 2, "weekday": "Saturday", "amount": 21000,
             "days_to_file": 25, "on_trip": True}
    for (claim, reply), data in zip(EXAMPLES, [meal, hotel], strict=True):
        rules = broken_rules(data)
        assert score_reply(reply, rules) == 1
        checks = parse_checks(reply)
        assert len(checks) == 10 and {rule for rule, broken in checks.items() if broken} == set(rules)
        assert not HELD_BACK & set(rules)
        assert claim not in {r["text"] for r in build_test()}


def test_the_test_set():
    rows = build_test()
    assert rows == build_test()
    assert Counter(r["group"] for r in rows) == {
        "approve": 50, "one": 50, "two": 30, "three_plus": 20, "held_back": 50,
    }
    # held-back rules are broken only in the held_back group
    assert all(bool(HELD_BACK & set(r["rules"])) == (r["group"] == "held_back") for r in rows)


@pytest.mark.parametrize("stage, most", [(1, 1), (2, 2), (3, 4)])
def test_training_stages(stage, most):
    rows = build_train(stage, 500, seed=1)
    assert len(rows) == len({r["text"] for r in rows}) == 500
    assert max(len(r["rules"]) for r in rows) == most
    assert sum(not r["rules"] for r in rows) == 200  # 40% approve
    assert not any(HELD_BACK & set(r["rules"]) for r in rows)
    assert not {r["text"] for r in rows} & {r["text"] for r in build_test()}
