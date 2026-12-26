# Ideas for the next experiments

None of these has been started or costed. The order is a suggestion.

| | Experiment | Question it answers | Size |
| --- | --- | --- | --- |
| 1 | Repeat the expense run with another seed | Is the result real, or partly luck? There is only one run | Small |
| 2 | Train on all 10 rules, including R9 and R10 | Do the made-up work trips go away? | Small |
| 3 | **A different policy for each claim** | Can the model apply rules it has never seen? | Large |
| 4 | Score the working as well as the last line | Are there fewer wrong sums and made-up facts? | Medium |
| 5 | Supervised fine-tuning on worked answers written by code, compared with RL | Is RL needed at all? | Medium |
| 6 | Let the model use tools for sums and looking up facts | Does it do better when it doesn't do the maths itself? | Large |

If there is time for only two, 3 and 5 look the most useful.

## The main idea: a different policy for each claim

With one fixed policy, the model can memorise "meals over 1,500 are bad". If the limit is 1,500 in one claim and 2,000 in the next, it can't do well by memorising.

- Change the numbers, which rules appear, and their order and wording.
- Leave the weekend rule out of some policies. Weekend claims without a trip can then appear in training, and are fine there. That removes the shortcut while the weekend rule stays hidden.
- Test on rules that never appear in training.
- This changes the instructions, so the "before" scores must be measured again.

## Things to keep

- Compare before and after on the same machine. The same untrained model scored 37.5% on a laptop and 48.5% on Prime.
- Test at temperature 1.0 and at 0, with the same bar for both.
- Agree what each result will mean before running it.
- Put a stop timer on every paid run, and on every deployed model. After deleting a deployment, list deployments to check it is gone.

## Smaller loose ends

- Check the expense claims with a much stronger model, to confirm that they are fair and clear.
- Compare against the untrained model with no solved examples, or only one.
- Suggest a duplicate-question check for `vf-validate`. It would have caught the crash in experiment 1.
