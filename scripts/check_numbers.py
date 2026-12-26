"""Recount the blog's main numbers straight from the replies.

    python3 scripts/check_numbers.py <folder with the two .jsonl.gz files>

It scores every reply again from its text, so it does not rely on the saved scores.
"""

import gzip
import json
import re
import sys
from pathlib import Path

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
ANSWER = re.compile(r"RULES: *(NONE|R\d+(?: *, *R\d+)*)", re.IGNORECASE)
failed = 0


def load(name):
    with gzip.open(folder / name, "rt") as f:
        return [json.loads(line) for line in f]


def named(row):
    """The rules in the answer, or None if the format is wrong."""
    lines = [x.strip() for x in row["reply"].strip().splitlines()]
    answers = [x for x in lines if x.upper().startswith("RULES:")]
    if len(answers) != 1 or lines[-1] != answers[0] or not (m := ANSWER.fullmatch(answers[0])):
        return None
    found = set(re.findall(r"R\d+", m[1].upper()))
    return found if found <= {f"R{i}" for i in range(1, 11)} else None


def right(row):
    return named(row) == set(row["broken_rules"])


def check(what, expected, actual):
    global failed
    ok = expected == actual
    failed += not ok
    print(f"{'ok   ' if ok else 'WRONG'} {what}: blog {expected}, recount {actual}")


def line_for(row, rule):
    return next((x for x in row["reply"].splitlines() if re.match(rf"\W*{rule}\b", x.strip())), "")


paid, laptop = load("training_run_replies.jsonl.gz"), load("laptop_replies.jsonl.gz")
print(f"{len(paid)} replies from the paid run, {len(laptop)} from the laptop\n")
check("saved scores that differ from this recount", 0, sum(right(r) != (r["score"] == 1) for r in paid))

tests = {(t, s): [r for r in paid if r["kind"] == "test" and r["temperature"] == t and r["step"] == s]
         for t in (1.0, 0.0) for s in (0, 10, 20)}
for (t, s), n in {(1.0, 0): 97, (1.0, 10): 116, (1.0, 20): 163, (0.0, 0): 142, (0.0, 10): 153, (0.0, 20): 173}.items():
    check(f"right of 200, temperature {t:g}, step {s}", n, sum(map(right, tests[t, s])))

groups = {"approve": ["approve"], "one rule": ["one"], "two or more": ["two", "three_plus"], "hidden rules": ["held_back"]}
for t, table in {0.0: {"approve": (38, 49), "one rule": (32, 45), "two or more": (28, 40), "hidden rules": (44, 39)},
                 1.0: {"hidden rules": (21, 29)}}.items():
    for name, pair in table.items():
        check(f"{name} of 50, temperature {t:g}, before and after", pair,
              tuple(sum(right(r) for r in tests[t, s] if r["group"] in groups[name]) for s in (0, 20)))

for t, caught, trips in ((0.0, (26, 18), (0, 8)), (1.0, None, (4, 8))):
    weekend = {s: [r for r in tests[t, s] if "R10" in r["broken_rules"]] for s in (0, 20)}
    if caught:
        check("weekend problem caught of 26, temperature 0, before and after", caught,
              tuple(sum("R10" in (named(r) or ()) for r in weekend[s]) for s in (0, 20)))
    # A made-up trip: R10 not named, and the check says "during an approved work trip" with no "not".
    made_up = lambda r: ("R10" not in (named(r) or ()) and "during an approved work trip" in line_for(r, "R10").lower()
                         and not re.search(r"\bnot\b", line_for(r, "R10").lower()))
    check(f"made-up trips, temperature {t:g}, before and after", trips,
          tuple(sum(map(made_up, weekend[s])) for s in (0, 20)))

meals = {s: [r for r in tests[0.0, s] if "meal" in r["claim"].lower()] for s in (0, 20)}
check("right call on the meal rule of 44, before and after", (31, 44),
      tuple(sum(("R3" in (named(r) or ())) == ("R3" in r["broken_rules"]) for r in meals[s]) for s in (0, 20)))
short = {s: [r for r in tests[0.0, s] if "R5" in r["broken_rules"]] for s in (0, 20)}
check("short business flights caught of 13, before and after", (0, 4),
      tuple(sum("R5" in (named(r) or ()) for r in short[s]) for s in (0, 20)))

practice = {r["claim"]: r for r in paid if r["kind"] == "practice"}
weekend = [c for c in practice if re.search("Saturday|Sunday", c)]
check("weekend practice claims", 157, len(weekend))
check("weekend practice claims not on a trip", 0, sum("Not on a work trip" in c for c in weekend))
check("practice claims that break R9 or R10, or two rules", 0,
      sum(bool({"R9", "R10"} & set(r["broken_rules"])) or len(r["broken_rules"]) > 1 for r in practice.values()))
check("claims in both practice and test", 0, len(set(practice) & {r["claim"] for r in paid if r["kind"] == "test"}))

print()
for run, want in {"5f53f605": (0, 20), "d008b704": (2, 200), "13b5a98f": (2, 5), "36b47d92": (12, 200),
                  "ad1849ac": (30, 400), "5b1c9914": (8, 50), "d48ce104": (21, 50), "771d91fc": (75, 200),
                  "31780d1e": (129, 200)}.items():
    rows = [r for r in laptop if r["run"] == run]
    check(f"laptop run {run}, right of all", want, (sum(r["score"] == 1 for r in rows), len(rows)))

print("\nAll numbers match." if not failed else f"\n{failed} do not match.")
