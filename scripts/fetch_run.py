"""Download everything Prime keeps about one Hosted Training run, for offline analysis.

Usage (from ~/rl-poc/lab):
    uv run python scripts/fetch_run.py <run-id>

Read-only: it only calls `prime train ...` and `prime traces ...` commands that fetch data.
Writes to outputs/run-<run-id>/:
    run.json            run details            (prime train get -o json)
    run-steps.json      traces per step        (prime traces get --runs -o json)
    metrics.json        per-step metrics       (prime train metrics)
    components.txt      the run's pods         (prime train components)
    logs-<part>.txt     orchestrator / trainer / inference logs (prime train logs --all)
    summaries.jsonl     one summary per trace  (prime traces list, every page)
    raw/<trace-id>.json the full stored trace  (prime traces get --raw)
    traces.jsonl        one compact line per trace: step, model version, number, answer, reply,
                        reward, confidence
"""

import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ENV = dict(os.environ, PRIME_DISABLE_VERSION_CHECK="1", COLUMNS="200")


def prime(*args, check=True):
    """Run one prime CLI command and return its stdout."""
    result = subprocess.run(["prime", *args], capture_output=True, text=True, env=ENV)
    if check and result.returncode != 0:
        raise RuntimeError(f"prime {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout


def save(path, text):
    path.write_text(text)
    print(f"  saved {path}")


def fetch_basics(run, out):
    print("1/4 run details, steps, metrics")
    save(out / "run.json", prime("train", "get", run, "-o", "json"))
    save(out / "run-steps.json", prime("traces", "get", run, "--runs", "-o", "json"))
    save(out / "metrics.json", prime("train", "metrics", run, "-n", "1000"))


def fetch_logs(run, out):
    print("2/4 logs (Prime keeps them for 24 hours)")
    save(out / "components.txt", prime("train", "components", run, "--plain", check=False))
    for part in ("orchestrator", "trainer", "inference"):
        text = prime("train", "logs", run, "-c", part, "--all", "--tail", "5000", check=False)
        save(out / f"logs-{part}.txt", text or "(no logs returned)\n")


def fetch_summaries(run, out):
    print("3/4 trace summaries, 100 per page")
    items, cursor = [], None
    while True:
        args = ["traces", "list", "--run-id", run, "-o", "json", "--limit", "100"]
        if cursor:
            args += ["--cursor", cursor]
        page = json.loads(prime(*args))
        items += page.get("items", [])
        cursor = page.get("next_cursor")
        print(f"  {len(items)} summaries so far")
        if not cursor:
            break
    with open(out / "summaries.jsonl", "w") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")
    print(f"  saved {out / 'summaries.jsonl'}")
    return [item["trace_id"] for item in items]


def fetch_raw(trace_id, raw_dir):
    dest = raw_dir / f"{trace_id}.json"
    if dest.exists() and dest.stat().st_size > 0:
        return trace_id
    for attempt in range(3):
        try:
            text = prime("traces", "get", trace_id, "--raw")
            json.loads(text)  # make sure it is a whole document
            dest.write_text(text)
            return trace_id
        except Exception:
            if attempt == 2:
                raise
    return trace_id


def compact(doc):
    """The fields we analyse, from one full trace."""
    work = (doc.get("run") or {}).get("work") or {}
    policy = work.get("policy") or {}
    data = (doc.get("task") or {}).get("data") or {}
    reply_node = next((n for n in reversed(doc.get("nodes") or []) if n.get("sampled")), {})
    logprobs = reply_node.get("logprobs") or []
    # Which version of the model wrote this reply (0 = before training). The model can be
    # updated while a reply is being written, so keep the first and last version.
    versions = [int(v["version"]) for v in reply_node.get("weight_versions") or []]
    call = (doc.get("calls") or [{}])[0]
    timing = doc.get("timing") or {}
    agent = timing.get("agent") or {}
    prompt = data.get("prompt", "")
    number = next((int(w) for w in prompt.replace("?", " ").split() if w.isdigit()), None)
    return {
        "trace_id": doc.get("id"),
        "kind": ((doc.get("info") or {}).get("kind")) or work.get("type"),
        "step": work.get("step"),
        # Training replies only. Test replies don't record a version, so use "step" for those.
        "model_version": min(versions) if versions else None,
        "model_version_end": max(versions) if versions else None,
        # Don't group by these two: a reply labelled 0 can come from a later version of the model.
        "policy_start": policy.get("start"),
        "policy_end": policy.get("end"),
        "task_idx": data.get("idx"),
        "number": number,
        "answer": data.get("answer"),
        "reply": doc.get("last_reply"),
        "reward": doc.get("reward"),
        "first_token_prob": round(math.exp(logprobs[0]), 4) if logprobs else None,
        "output_tokens": doc.get("num_output_tokens"),
        "finish_reason": call.get("finish_reason"),
        "truncated": doc.get("is_truncated"),
        "error": doc.get("has_error"),
        "model_seconds": (agent.get("model") or {}).get("duration"),
        "agent_seconds": agent.get("duration"),
        "dispatched_at": ((doc.get("info") or {}).get("dispatch") or {}).get("time"),
    }


def fetch_traces(trace_ids, out):
    print(f"4/4 full traces: {len(trace_ids)} to fetch, 8 at a time (a few minutes)")
    raw_dir = out / "raw"
    raw_dir.mkdir(exist_ok=True)
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch_raw, t, raw_dir) for t in trace_ids]
        for future in as_completed(futures):
            future.result()
            done += 1
            if done % 100 == 0 or done == len(trace_ids):
                print(f"  {done}/{len(trace_ids)}")
    with open(out / "traces.jsonl", "w") as f:
        for t in trace_ids:
            doc = json.loads((raw_dir / f"{t}.json").read_text())
            f.write(json.dumps(compact(doc)) + "\n")
    print(f"  saved {out / 'traces.jsonl'}")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: uv run python scripts/fetch_run.py <run-id>")
    run = sys.argv[1]
    out = Path("outputs") / f"run-{run}"
    out.mkdir(parents=True, exist_ok=True)
    fetch_basics(run, out)
    fetch_logs(run, out)
    trace_ids = fetch_summaries(run, out)
    fetch_traces(trace_ids, out)
    print(f"done: everything is in {out}/")


if __name__ == "__main__":
    main()
