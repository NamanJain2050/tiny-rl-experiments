from collections import Counter

from expense.generate import ALL_RULES, HELD_BACK, TRAIN_RULES, make_dataset, touches_weekend
from expense.rules import broken_rules

COUNTS = {0: 400, 1: 300, 2: 200, 3: 100}


def test_same_seed_gives_same_claims():
    assert make_dataset(1, COUNTS, TRAIN_RULES) == make_dataset(1, COUNTS, TRAIN_RULES)
    assert make_dataset(1, COUNTS, TRAIN_RULES) != make_dataset(2, COUNTS, TRAIN_RULES)


def test_counts_labels_and_no_duplicates():
    rows = make_dataset(1, COUNTS, ALL_RULES)
    assert Counter(min(len(r["rules"]), 3) for r in rows) == COUNTS
    assert all(r["rules"] == broken_rules(r["claim"]) for r in rows)
    assert len({r["text"] for r in rows}) == len(rows)


def test_training_never_breaks_held_back_rules():
    rows = make_dataset(1, COUNTS, TRAIN_RULES)
    assert not any(HELD_BACK & set(r["rules"]) for r in rows)
    # but it does include allowed weekend claims and allowed "other" items
    clean = [r["claim"] for r in rows if not r["rules"]]
    assert any(touches_weekend(c) for c in clean)
    assert any(c["category"] == "other" for c in clean)


def test_every_rule_appears_about_equally_often():
    rows = make_dataset(1, {1: 1000}, ALL_RULES)
    seen = Counter(r["rules"][0] for r in rows)
    assert set(seen) == set(ALL_RULES)
    assert min(seen.values()) > 60 and max(seen.values()) < 140


def test_weekend_is_never_ambiguous():
    # A claim that runs into a weekend is on a trip, unless it is meant to break R10.
    for r in make_dataset(1, COUNTS, ALL_RULES):
        if touches_weekend(r["claim"]) and not r["claim"]["on_trip"]:
            assert "R10" in r["rules"]


def test_exclude_keeps_two_sets_apart():
    train = {r["text"] for r in make_dataset(1, COUNTS, TRAIN_RULES)}
    test = {r["text"] for r in make_dataset(1, COUNTS, TRAIN_RULES, exclude=train)}
    assert not train & test
