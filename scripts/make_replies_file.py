"""Collect every reply behind the blog post into two small files a reviewer can read.

Run on the Mac that holds the raw files, from ~/rl-poc/lab:

    python3 scripts/make_replies_file.py

Writes to ~/Desktop/blog-replies/ and changes nothing else:
    training_run_replies.jsonl.gz   every reply from the paid run (tests and practice)
    laptop_replies.jsonl.gz         every reply from the laptop runs, with the thinking text
Only the claim, the right answer, the reply and the score are copied. Account and run-storage IDs are not.
"""

import gzip
import json
import sys
from pathlib import Path

LAB = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.cwd()
OUT = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else Path.home() / "Desktop/blog-replies"
RUN = "bpfhu89xjkrewsqftpp8sk3n"


def common(trace, data, call, score):
    return {
        "claim_id": data["idx"], "group": data["group"], "claim": data["prompt"], "broken_rules": data["rules"],
        "temperature": (call.get("sampling") or {}).get("temperature"),
        "reply": trace.get("last_reply") or "", "score": score, "cut_off": call.get("finish_reason") == "length",
        "tokens": (call.get("usage") or {}).get("completion_tokens"),
    }


def main():
    raw = sorted((LAB / f"outputs/run-{RUN}/raw").glob("*.json"))
    laptop = sorted(LAB.glob("outputs/expense--*/traces.jsonl"))
    if not raw or not laptop:
        sys.exit(f"Can't find the raw files under {LAB}/outputs. Run this from ~/rl-poc/lab.")
    OUT.mkdir(parents=True, exist_ok=True)

    with gzip.open(OUT / "training_run_replies.jsonl.gz", "wt") as f:
        for path in raw:
            doc = json.loads(path.read_text())
            work = doc["run"]["work"]
            row = {"kind": "test" if work["type"] == "eval" else "practice", "step": work["step"]}
            row |= common(doc, doc["task"]["data"], (doc.get("calls") or [{}])[0], doc["reward"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(raw)} replies from the paid run")

    count = 0
    with gzip.open(OUT / "laptop_replies.jsonl.gz", "wt") as f:
        for path in laptop:
            config = json.loads((path.parent / "configs/resolved/run.json").read_text())
            for line in path.read_text().splitlines():
                trace = json.loads(line)["traces"][0]
                score = trace["rewards"]["exact_rules"]["score"]
                row = {"run": path.parent.name.rsplit("--", 1)[-1], "model": config["model"]}
                row |= common(trace, trace["task"]["data"], (trace.get("calls") or [{}])[0], score)
                row["temperature"] = config["sampling"].get("temperature")
                nodes = trace.get("nodes") or [{}]
                row["thinking"] = (nodes[-1].get("message") or {}).get("reasoning_content") or ""
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    print(f"wrote {count} replies from {len(laptop)} laptop runs")
    print(f"done: {OUT}")


if __name__ == "__main__":
    main()
