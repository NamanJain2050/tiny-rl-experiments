"""Turn the raw vf-run files into small tables that can be committed to git.

    uv run python scripts/summarise_runs.py

Reads   outputs/<run>/traces.jsonl   (never changes them)
Writes  results/runs.csv             one row per local run
        results/rules.csv            expense runs: how often each rule was named
        results/instructions/*.txt   the instructions each run used

Every number is recounted from the saved replies each time.
Prime training runs (outputs/run-*) are not covered; scripts/fetch_run.py handles those.
"""

import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IST = timezone(timedelta(hours=5, minutes=30))
GROUPS = ["approve", "one", "two", "three_plus", "held_back"]
ANSWER_LINE = re.compile(r"RULES: *(NONE|R\d+(?: *, *R\d+)*)", re.IGNORECASE)

# Rules that only apply to one kind of expense. They are compared within that kind,
# so naming R5 on every flight does not look like skill.
RULE_TYPE = {"R3": "meal", "R4": "hotel", "R5": "flight", "R6": "taxi", "R8": "team event", "R9": "item"}


def expense_type(prompt):
    text = prompt.lower()
    for word in ("flight", "hotel", "taxi", "team event", "meal"):
        if word in text:
            return word
    return "item"


def answer_part(reply, instructions):
    """The part of the reply that is the answer: all of it, or the last line if working was asked for."""
    if "BROKEN" not in instructions:
        return reply
    last = reply.splitlines()[-1].strip() if reply else ""
    return last if last.upper().startswith("RULES:") else ""


def read_run(folder):
    """One dict per attempt."""
    attempts = []
    for line in (folder / "traces.jsonl").read_text().splitlines():
        try:
            trace = json.loads(line)["traces"][0]
        except json.JSONDecodeError:  # half-written last line of a run still going
            continue
        data = trace["task"]["data"]
        call = (trace.get("calls") or [{}])[0]
        instructions = data.get("system_prompt") or ""
        reply = (trace.get("last_reply") or "").strip()
        attempts.append({
            "instructions": instructions,
            "answer": answer_part(reply, instructions),
            "task": data.get("idx"),
            "prompt": data.get("prompt") or "",
            "group": data.get("group"),
            "rules": set(data.get("rules") or []),
            "reply": reply,
            "score": sum(r["score"] for r in (trace.get("rewards") or {}).values()),
            "metrics": trace.get("metrics") or {},
            "cut_off": call.get("finish_reason") == "length",
            "tokens": (call.get("usage") or {}).get("completion_tokens") or 0,
        })
    return attempts


def right_by_topic_alone(attempts):
    """Right answers expected if replies were dealt out at random within each expense type.

    Worked out exactly: the average over every possible shuffle.
    """
    by_type = defaultdict(list)
    for a in attempts:
        match = ANSWER_LINE.fullmatch(a["answer"])
        answer = frozenset(re.findall(r"R\d+", match[1].upper())) if match else None
        by_type[expense_type(a["prompt"])].append((frozenset(a["rules"]), answer))
    total = 0
    for pairs in by_type.values():
        total += sum(true == answer for true, _ in pairs for _, answer in pairs) / len(pairs)
    return total


def instructions_id(text):
    """A short name for the exact wording, so runs with different instructions are never mixed up."""
    return hashlib.sha256(text.encode()).hexdigest()[:6] if text else ""


def summarise(folder, config, attempts):
    n = len(attempts)
    right = sum(a["score"] for a in attempts)
    sampling, taskset = config["sampling"], config["env"]["taskset"]
    limit, repeats = config["select"].get("limit"), config.get("num_rollouts", 1)
    by_task = defaultdict(set)
    for a in attempts:
        by_task[a["task"]].add(a["score"])
    is_expense = taskset["id"] == "expense"
    # A run where the model wrote nothing at all is a crash, not a score of 0.
    if not any(a["tokens"] or a["reply"] for a in attempts):
        status = "failed"
    elif limit and n < limit * repeats:
        status = "incomplete"
    else:
        status = "ok"
    split = taskset.get("split", "")
    row = {
        "run_id": folder.name.rsplit("--", 1)[-1],
        "date": datetime.fromtimestamp((folder / "traces.jsonl").stat().st_mtime, IST).date().isoformat(),
        "task": taskset["id"],
        "model": config["model"],
        "thinking": "off" if sampling.get("reasoning_effort") == "none" else "default",
        "max_tokens": sampling.get("max_tokens") or "",
        "temperature": "" if sampling.get("temperature") is None else sampling["temperature"],
        "instructions": instructions_id(attempts[0]["instructions"]),
        "split": split,
        "stage": taskset.get("stage", "") if split == "train" else "",
        "status": status,
        "tasks": len(by_task),
        "attempts_per_task": repeats,
        "attempts": n,
        "right": "" if status == "failed" else round(right),
        "score": "" if status == "failed" else round(right / n, 4),
        "cut_off": sum(a["cut_off"] for a in attempts),
        "avg_tokens": round(sum(a["tokens"] for a in attempts) / n, 1),
        "mixed_tasks": sum(len(s) > 1 for s in by_task.values()) if repeats > 1 else "",
    }
    if is_expense:
        row["format_ok"] = int(sum(a["metrics"].get("format_ok", 0) for a in attempts))
        row["decision_ok"] = int(sum(a["metrics"].get("decision_ok", 0) for a in attempts))
        row["said_none"] = sum(a["answer"].upper().replace(" ", "") == "RULES:NONE" for a in attempts)
        for name in ("all_checked", "answer_matches_checks"):
            if name in attempts[0]["metrics"]:
                row[name] = int(sum(a["metrics"].get(name, 0) for a in attempts))
        row["right_by_topic_alone"] = round(right_by_topic_alone(attempts), 1)
        for g in GROUPS:
            group = [a for a in attempts if a["group"] == g]
            row[f"{g}_right"] = int(sum(a["score"] for a in group))
            row[f"{g}_total"] = len(group)
    return row


def rule_rows(run_id, attempts):
    for i in range(1, 11):
        rule = f"R{i}"
        kind = RULE_TYPE.get(rule)
        pool = [a for a in attempts if a["answer"] and (kind is None or expense_type(a["prompt"]) == kind)]
        named = [(rule in a["rules"], rule in re.findall(r"R\d+", a["answer"].upper())) for a in pool]
        broken = [said for is_broken, said in named if is_broken]
        fine = [said for is_broken, said in named if not is_broken]
        yield {
            "run_id": run_id, "rule": rule, "compared_within": kind or "all claims",
            "broken_named": sum(broken), "broken_total": len(broken),
            "fine_named": sum(fine), "fine_total": len(fine),
        }


def write(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, columns, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path.relative_to(ROOT)}")


def main():
    runs, rules, skipped = [], [], []
    folders = [p.parent for p in ROOT.glob("outputs/*/traces.jsonl") if not p.parent.name.startswith("run-")]
    for folder in sorted(folders, key=lambda p: (p / "traces.jsonl").stat().st_mtime):
        config_file = folder / "configs/resolved/run.json"
        attempts = read_run(folder) if config_file.exists() else []
        if not attempts:
            skipped.append(folder.name)
            continue
        row = summarise(folder, json.loads(config_file.read_text()), attempts)
        runs.append(row)
        if row["instructions"]:
            path = ROOT / "results/instructions" / f"{row['instructions']}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(attempts[0]["instructions"])
        if row["task"] == "expense" and any(a["reply"] for a in attempts):
            rules.extend(rule_rows(row["run_id"], attempts))
    write(ROOT / "results/runs.csv", runs)
    write(ROOT / "results/rules.csv", rules)
    for name in skipped:
        print("skipped (no settings file or no replies):", name)


if __name__ == "__main__":
    main()
