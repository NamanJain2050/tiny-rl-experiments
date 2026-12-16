# tiny-even-odd

Asks a model whether a number is even or odd, and gives full marks only for the exact word.

- **Prompt:** "Is 865 even or odd?"
- **System prompt:** "Reply with exactly one word, EVEN or ODD, with no punctuation."
- **Turns:** one
- **Reward:** 1 if the reply is the right word, 0 otherwise. Spaces around the word and capital letters don't matter. Punctuation does: "ODD." scores 0.

It's small on purpose, so that every failure can be read in full.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `num_tasks` | 100 | How many questions to create. Half are even and half are odd |
| `seed` | 0 | Which numbers are drawn, from 1 to 1,000 with no repeats |

Use different seeds for training and testing. With seeds 1 and 0, only 8 of the 100 numbers appear in both.

## Watch out for

Always answering EVEN scores 0.50. Count accuracy on even and odd numbers separately, or a model that has collapsed to one word will look like it's guessing well.

## Links

- Code and training configs: [NamanJain2050/tiny-rl-experiments](https://github.com/NamanJain2050/tiny-rl-experiments)
- Write-up: [My first RL training run](https://www.namanj.me/blog/first-rl-training-run)
