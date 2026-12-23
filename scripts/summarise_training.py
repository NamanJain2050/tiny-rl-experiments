"""Turn a downloaded Prime expense run into small tables that can be committed to git.

    uv run python scripts/summarise_training.py <run-id>

Reads   outputs/run-<run-id>/raw/*.json      (from scripts/fetch_run.py; never changed)
Writes  results/training-<first 8>-tests.csv  the 200 test claims, at each test and temperature
        results/training-<first 8>-rules.csv  how often each rule was named, when broken and when not
        results/training-<first 8>-steps.csv  the training attempts at each step
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from summarise_runs import ANSWER_LINE, GROUPS, ROOT, RULE_TYPE, expense_type


def load(run):
    attempts = []
    for path in sorted((ROOT / f"outputs/run-{run}/raw").glob("*.json")):
        doc = json.loads(path.read_text())
        work, data = doc["run"]["work"], doc["task"]["data"]
        call = (doc.get("calls") or [{}])[0]
        reply = (doc.get("last_reply") or "").strip()
        last = ANSWER_LINE.fullmatch(reply.splitlines()[-1].strip()) if reply else None
        attempts.append({
            "kind": work["type"], "step": work["step"],
            "temperature": (call.get("sampling") or {}).get("temperature"),
            "task": data["idx"], "prompt": data["prompt"], "rules": set(data["rules"]), "group": data["group"],
            "named": set(re.findall(r"R\d+", last[1].upper())) if last else None,
            "score": doc["reward"], "cut_off": call.get("finish_reason") == "length",
        })
    return attempts


def right(attempts):
    return int(sum(a["score"] for a in attempts))


def test_rows(tests):
    for (temperature, step), rows in sorted(tests.items(), reverse=False):
        out = {"temperature": temperature, "step": step, "right": right(rows), "total": len(rows),
               "score": round(right(rows) / len(rows), 4), "cut_off": sum(a["cut_off"] for a in rows),
               "said_none": sum(a["named"] == set() for a in rows)}
        for group in GROUPS:
            some = [a for a in rows if a["group"] == group]
            out[f"{group}_right"], out[f"{group}_total"] = right(some), len(some)
        for rule in ("R9", "R10"):
            some = [a for a in rows if a["rules"] == {rule}]
            out[f"only_{rule}_right"], out[f"only_{rule}_total"] = right(some), len(some)
        yield out


def rule_rows(tests):
    for (temperature, step), rows in sorted(tests.items()):
        for i in range(1, 11):
            rule, kind = f"R{i}", RULE_TYPE.get(f"R{i}")
            pool = [a for a in rows if kind is None or expense_type(a["prompt"]) == kind]
            broken = [a for a in pool if rule in a["rules"]]
            fine = [a for a in pool if rule not in a["rules"]]
            yield {"temperature": temperature, "step": step, "rule": rule, "compared_within": kind or "all claims",
                   "broken_named": sum(rule in (a["named"] or ()) for a in broken), "broken_total": len(broken),
                   "fine_named": sum(rule in (a["named"] or ()) for a in fine), "fine_total": len(fine)}


def step_rows(train):
    by_step = defaultdict(list)
    for a in train:
        by_step[a["step"]].append(a)
    for step, rows in sorted(by_step.items()):
        claims = defaultdict(list)
        for a in rows:
            claims[a["task"]].append(a["score"])
        weekend = {a["task"]: a["prompt"] for a in rows if re.search("Saturday|Sunday", a["prompt"])}
        yield {"step": step, "attempts": len(rows), "right": right(rows), "score": round(right(rows) / len(rows), 4),
               "claims": len(claims), "all_wrong": sum(not any(s) for s in claims.values()),
               "mixed": sum(len(set(s)) > 1 for s in claims.values()), "all_right": sum(all(s) for s in claims.values()),
               "weekend_claims": len(weekend),
               "weekend_not_on_trip": sum("Not on a work trip" in p for p in weekend.values())}


def write(path, rows):
    rows = list(rows)
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path.relative_to(ROOT)}")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: uv run python scripts/summarise_training.py <run-id>")
    run = sys.argv[1]
    attempts = load(run)
    tests = defaultdict(list)
    for a in attempts:
        if a["kind"] == "eval":
            tests[a["temperature"], a["step"]].append(a)
    base = ROOT / "results" / f"training-{run[:8]}"
    write(Path(f"{base}-tests.csv"), test_rows(tests))
    write(Path(f"{base}-rules.csv"), rule_rows(tests))
    write(Path(f"{base}-steps.csv"), step_rows([a for a in attempts if a["kind"] == "train"]))


if __name__ == "__main__":
    main()
