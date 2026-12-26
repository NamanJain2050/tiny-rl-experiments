# expense

Asks a model to check an expense claim against a 10-rule company policy and list every rule it breaks.

- **Prompt:** one made-up claim, such as "Bought a laptop stand on a Saturday, Rs 110. Filed 22 days after the expense. Not on a work trip. Receipt attached."
- **System prompt:** the 10 rules, how to reply, and two solved examples
- **Reply:** one short check per rule, then a last line such as `RULES: R10`, or `RULES: NONE` if the claim is fine
- **Turns:** one
- **Reward:** 1 if the last line names exactly the broken rules, in any order. 0 otherwise. The checks above it are recorded but not scored

Code makes the claims and works out the right answers, so every claim has one right answer.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `split` | `test` | `test` is a fixed set of 200 claims. `train` makes new ones, and none of them appear in the test |
| `stage` | 1 | For training only. 1: at most one broken rule. 2: up to two. 3: three or more as well |
| `num_tasks` | 200 | How many claims to load |
| `seed` | 1 | For training only. Which claims to make. 0 is kept for the test |

## The test set

| Group | Claims |
| --- | --- |
| Nothing wrong | 50 |
| Breaks one rule | 50 |
| Breaks two rules | 30 |
| Breaks three or more | 20 |
| Breaks R9 or R10, which training never does | 50 |

## Watch out for

- **Always answering `RULES: NONE` scores 25% on the test, and 40% on stage 1 training claims.** Look at each group separately.
- **The weekend shortcut.** No training claim can break R10 (weekend expenses need an approved work trip), so every weekend claim in training is during a trip. In my run, the trained model then made up trips on weekend claims that had none. If you train on this, check R10 on its own.
- **Test at temperature 0 as well as 1.0.** The untrained Qwen3.5-2B scored 48.5% at 1.0 and 71% at 0. A rise at 1.0 alone may only mean the model became more consistent.

## Run it

With [Ollama](https://ollama.com), from the repo:

```bash
ollama pull qwen3.5:2b
export OLLAMA_API_KEY=ollama

uv run vf-run expense -m qwen3.5:2b -n 200 \
  --client.base-url http://localhost:11434/v1 --client.api-key-var OLLAMA_API_KEY \
  --env.agent.harness.id null --env.agent.runtime.type subprocess \
  --sampling.temperature 1.0 --sampling.top-p 1.0 --sampling.max-tokens 800 --sampling.reasoning-effort none
```

The training config is `configs/expense-rl-stage1.toml`. **Training costs money:** my run cost $8.01. It used version 0.1.0; version 0.1.1 only adds this page.

## Links

- Code, configs and results: [NamanJain2050/tiny-rl-experiments](https://github.com/NamanJain2050/tiny-rl-experiments)
