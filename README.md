# Tiny RL experiments

Small reinforcement learning (RL) experiments, built to learn how language models are trained.

| | Experiment | What happened |
| --- | --- | --- |
| 1 | **Even or odd** (Qwen3.5-0.8B) | Right answers went from 38% to 94%. RL taught the model to finish its reasoning, not a new skill |
| 2 | **Expense claims** (Qwen3.5-2B) | Right answers went from 48.5% to 81.5%. It got better at the rules it practised, and picked up a bad habit on one it didn't |

Ideas for what comes next are in [`FUTURE.md`](FUTURE.md).

## Experiment 1: even or odd

The model answers questions like "Is 865 even or odd?" with exactly one word.

**Write-up:** [My first RL training run](https://www.namanj.me/blog/first-rl-training-run)

Ten steps of GRPO on Prime Intellect's Hosted Training, tested on the same 100 questions each time:

| | Before training | After 5 steps | After 10 steps |
| --- | --- | --- | --- |
| Score (share of replies that were right) | 0.38 | 0.86 | **0.94** |
| Right on even / odd numbers (out of 50 each) | 22 / 16 | 49 / 37 | **47 / 47** |
| Replies cut off at the 2,048-token limit | 59 | 1 | **0** |
| Median reply length (tokens) | 2,048 | 318 | **199** |

Training didn't teach the model to tell even from odd. It could mostly do that already. It taught the model to finish its reasoning within the limit. This is one run with one seed, so read it that way.

Two earlier runs with thinking switched off collapsed into answering EVEN to every question. The write-up covers why.

## Experiment 2: expense claims

The model reads a 10-rule company policy and one made-up claim, then lists every rule the claim breaks. Two rules, R9 and R10, are never broken in training. They only come up in the test, to see whether the model reads the policy or just learns the rules it practised.

**Write-up:** [I Paid $8 to RL-Train a 2B Model on Expense Claims](https://www.namanj.me/blog/expense-claims-rl)

Twenty steps of GRPO on Prime Intellect, tested on the same 200 claims each time:

| | Before training | After 10 steps | After 20 steps |
| --- | --- | --- | --- |
| All claims, temperature 1.0 | 48.5% | 58.0% | **81.5%** |
| All claims, temperature 0 | 71.0% | 76.5% | **86.5%** |
| Claims that break no hidden rule, temperature 0 | 98 of 150 | 114 of 150 | **134 of 150** |
| Claims that break a hidden rule, temperature 0 | 44 of 50 | 39 of 50 | **39 of 50** |

After training, the model started making up work trips on some weekend claims. For a claim that says "Not on a work trip", it wrote "Saturday, during an approved work trip, OK". The likely cause is the training data: because no training claim could break the weekend rule, every weekend claim it practised on was during a trip. No second run has tested that. This is one run with one seed.

The run cost $8.01 for about 50 minutes on two H100s.

## What's here

| Path | What it is |
| --- | --- |
| `environments/tiny_even_odd` | Experiment 1's taskset: creates the questions and scores the replies. Also on the Environments Hub as `namanjain2050/tiny-even-odd` |
| `environments/expense` | Experiment 2's taskset: the policy, the claim generator, the scorer and the tests. Also on the Hub as `namanjain2050/expense` |
| `configs/expense-rl-stage1.toml` | Experiment 2's training run |
| `configs/even-odd-rl-thinking.toml` | Thinking on. The run that worked (run 5 in the write-up) |
| `configs/even-odd-rl.toml` | Thinking off. The run that collapsed (run 4 in the write-up) |
| `scripts/fetch_run.py` | Downloads a training run's metrics and every reply, for analysis |
| `scripts/summarise_runs.py`, `scripts/summarise_training.py` | Turn the raw replies into the tables in `results/` |
| `scripts/make_replies_file.py`, `scripts/check_numbers.py` | Collect the expense replies into two small files, then recount the main numbers from them |
| `results/` | Scores for every expense run and the local even-odd runs, and the exact instructions each one used |
| `notes/` | The prompt wording I tested, and a copy of the `vf-run` help text |

## Run it

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

Install it, then check the scorers. No model is involved yet:

```bash
uv sync
uv run vf-validate tiny-even-odd -n 100 --runtime.type subprocess
uv run vf-validate expense -n 200 --runtime.type subprocess
uv run pytest environments/expense -q
```

The rest of this section is for experiment 1. For experiment 2, see [`environments/expense/README.md`](environments/expense/README.md).

Test a model on your own machine with [Ollama](https://ollama.com). With thinking on, this took more than 40 minutes on a MacBook Air. The API key can be any value:

```bash
ollama pull qwen3.5:0.8b
export OLLAMA_API_KEY=ollama

uv run vf-run tiny-even-odd -m qwen3.5:0.8b -n 100 \
  --client.base-url http://localhost:11434/v1 --client.api-key-var OLLAMA_API_KEY \
  --env.agent.harness.id null --env.agent.runtime.type subprocess \
  --sampling.temperature 1.0 --sampling.top-p 1.0 --sampling.max-tokens 2048
```

Train it on Prime Intellect. **This costs money.** My run cost $2.55 on two H100s:

```bash
prime login
prime train validate configs/even-odd-rl-thinking.toml
prime train configs/even-odd-rl-thinking.toml --gpu-type H100_80GB
```

I found no spending cap in the CLI. In a second terminal, start a timer that stops the run after 45 minutes no matter what:

```bash
sleep 2700 && prime train stop <run-id> -f
```

I trained on an earlier private upload of the same taskset code, named `even-odd`. The configs here point to the public copy so that you can run them.
