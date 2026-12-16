# Tiny RL experiments

Small reinforcement learning (RL) experiments, built to learn how language models are trained.

The first one trains Qwen3.5-0.8B, a small language model, to answer questions like "Is 865 even or odd?" with exactly one word.

**Write-up:** [My first RL training run](https://www.namanj.me/blog/first-rl-training-run)

## Result

Ten steps of GRPO on Prime Intellect's Hosted Training, tested on the same 100 questions each time:

| | Before training | After 5 steps | After 10 steps |
| --- | --- | --- | --- |
| Score (share of replies that were right) | 0.38 | 0.86 | **0.94** |
| Right on even / odd numbers (out of 50 each) | 22 / 16 | 49 / 37 | **47 / 47** |
| Replies cut off at the 2,048-token limit | 59 | 1 | **0** |
| Median reply length (tokens) | 2,048 | 318 | **199** |

Training didn't teach the model to tell even from odd. It could mostly do that already. It taught the model to finish its reasoning within the limit. This is one run with one seed, so read it that way.

Two earlier runs with thinking switched off collapsed into answering EVEN to every question. The write-up covers why.

## What's here

| Path | What it is |
| --- | --- |
| `environments/tiny_even_odd` | The taskset: creates the questions and scores the replies. Also on the Environments Hub as `namanjain2050/tiny-even-odd` |
| `configs/even-odd-rl-thinking.toml` | Thinking on. The run that worked (run 5 in the write-up) |
| `configs/even-odd-rl.toml` | Thinking off. The run that collapsed (run 4 in the write-up) |
| `scripts/fetch_run.py` | Downloads a training run's metrics and every reply, for analysis |
| `notes/` | The prompt wording I tested, and a copy of the `vf-run` help text |

## Run it

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

Install it, then check the scorer. No model is involved yet:

```bash
uv sync
uv run vf-validate tiny-even-odd -n 100 --runtime.type subprocess
```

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
