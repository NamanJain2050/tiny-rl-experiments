from collections import Counter

import pytest

from expense.generate import HELD_BACK
from expense.taskset import build_test, build_train, parse_rules, score_reply


@pytest.mark.parametrize(
    "reply, rules, expected",
    [
        ("RULES: NONE", [], 1),
        ("RULES: R1, R3", ["R1", "R3"], 1),
        ("RULES: R3,R1", ["R1", "R3"], 1),  # order and spacing don't matter
        ("rules: r1", ["R1"], 1),  # nor do capitals
        ("\n\nRULES: R4\n", ["R4"], 1),  # blank lines around it are fine
        ("The hotel is over the limit.\n\nRULES: R4", ["R4"], 0),  # anything extra is not
        ("RULES: R1", ["R1", "R3"], 0),  # missed one
        ("RULES: R1, R3, R7", ["R1", "R3"], 0),  # one too many
        ("RULES: NONE", ["R1"], 0),
        ("RULES: NONE.", [], 0),
        ("RULES: NONE, R1", ["R1"], 0),
        ("RULES: R11", ["R1"], 0),
        ("RULES: R1\nRULES: NONE", ["R1"], 0),  # one answer only
        ("REJECT R1", ["R1"], 0),
        ("", [], 0),  # no reply is not an approval
    ],
)
def test_score_reply(reply, rules, expected):
    assert score_reply(reply, rules) == expected


def test_wrong_format_is_not_the_same_as_none():
    assert parse_rules("RULES: NONE") == set()
    assert parse_rules("nothing broken") is None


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
