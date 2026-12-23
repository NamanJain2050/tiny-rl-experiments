import random
import re

import verifiers.v1 as vf

from expense.generate import ALL_RULES, TRAIN_RULES, make_dataset
from expense.policy import EXAMPLES, SYSTEM

# The model checks each rule first, one line per rule. Only its last line is the answer,
# and it must have this shape: "RULES: NONE" or "RULES: R1, R3".
ANSWER_LINE = re.compile(r"RULES: *(NONE|R\d+(?: *, *R\d+)*)", re.IGNORECASE)

# One check, such as "R3: 16,160 / 9 = 1,796, over 1,500, BROKEN". Used for metrics only.
CHECK_LINE = re.compile(r"\W*(R\d+)\b.*\b(OK|BROKEN)\W*", re.IGNORECASE)

# Share of claims by how many rules they break (3 means "3 or more").
STAGE_MIX = {
    1: {0: 0.40, 1: 0.60},
    2: {0: 0.40, 1: 0.30, 2: 0.30},
    3: {0: 0.40, 1: 0.25, 2: 0.20, 3: 0.15},
}
# The test covers every level, plus claims that break a rule never broken in training.
# Those make up the remaining quarter.
TEST_MIX = {0: 0.25, 1: 0.25, 2: 0.15, 3: 0.10}
TEST_SIZE, TEST_SEED = 200, 0


def parse_rules(reply: str) -> set[str] | None:
    """The rules named in the last line, or None if the format is wrong."""
    lines = [line.strip() for line in reply.strip().splitlines()]
    answers = [line for line in lines if line.upper().startswith("RULES:")]
    # exactly one answer, and nothing after it
    if len(answers) != 1 or lines[-1] != answers[0]:
        return None
    match = ANSWER_LINE.fullmatch(answers[0])
    if match is None:
        return None
    answer = match.group(1).upper()
    if answer == "NONE":
        return set()
    rules = {part.strip() for part in answer.split(",")}
    return rules if rules <= set(ALL_RULES) else None


def parse_checks(reply: str) -> dict[str, bool]:
    """What the model decided for each rule it checked: True means it said BROKEN."""
    matches = [CHECK_LINE.fullmatch(line.strip()) for line in reply.splitlines()]
    return {m.group(1).upper(): m.group(2).upper() == "BROKEN" for m in matches if m}


def score_reply(reply: str, rules: list[str]) -> float:
    """1 if the last line names exactly the broken rules, in any order. Otherwise 0."""
    return 1.0 if parse_rules(reply) == set(rules) else 0.0


def answer_line(rules: list[str]) -> str:
    return "RULES: " + (", ".join(rules) or "NONE")


def full_reply(rules: list[str]) -> str:
    """A perfect reply: a line for each rule, then the answer."""
    checks = [f"{rule}: {'BROKEN' if rule in rules else 'OK'}" for rule in ALL_RULES]
    return "\n".join([*checks, answer_line(rules)])


class ExpenseData(vf.TaskData):
    rules: list[str]
    """Every rule the claim breaks. Empty means approve."""
    group: str
    """For reporting: approve, one, two, three_plus or held_back."""


class ExpenseTask(vf.Task[ExpenseData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.reward(weight=1.0)
    async def exact_rules(self, trace: vf.Trace) -> float:
        return score_reply(trace.last_reply or "", self.data.rules)

    # Metrics are recorded but never change the reward.
    @vf.metric
    async def format_ok(self, trace: vf.Trace) -> float:
        return float(parse_rules(trace.last_reply or "") is not None)

    @vf.metric
    async def decision_ok(self, trace: vf.Trace) -> float:
        """Was approve or reject right, even if the list of rules was not?"""
        found = parse_rules(trace.last_reply or "")
        return float(found is not None and bool(found) == bool(self.data.rules))

    @vf.metric
    async def all_checked(self, trace: vf.Trace) -> float:
        """Did it write a check for all 10 rules?"""
        return float(set(parse_checks(trace.last_reply or "")) == set(ALL_RULES))

    @vf.metric
    async def answer_matches_checks(self, trace: vf.Trace) -> float:
        """Does the answer list exactly the rules it marked BROKEN?"""
        reply = trace.last_reply or ""
        checks = parse_checks(reply)
        return float(bool(checks) and parse_rules(reply) == {rule for rule, broken in checks.items() if broken})

    async def validate(self, runtime: vf.Runtime) -> bool:
        """A perfect reply scores 1. Replies that only look right score 0."""
        rules = self.data.rules
        good = full_reply(rules)
        wrong = [
            answer_line([] if rules else ["R1"]),  # the opposite decision
            answer_line(ALL_RULES),  # name everything
            good + ".",  # a full stop breaks the format
            good + "\nHope that helps",  # so does anything after the answer
            good.rsplit("\n", 1)[0],  # right checks but no answer
            good + "\n" + answer_line(["R1"]),  # two answers
        ]
        return score_reply(good, rules) == 1.0 and not any(score_reply(w, rules) for w in wrong)


class ExpenseConfig(vf.TasksetConfig):
    split: str = "test"
    """"test" or "train"."""
    stage: int = 1
    """Training difficulty, 1 to 3. The test ignores it."""
    num_tasks: int = 200
    """How many claims to load. The test always takes them from the same 200."""
    seed: int = 1
    """Which training claims to make. The test ignores it."""


def counts_for(mix: dict[int, float], total: int) -> dict[int, int]:
    """Turn shares into whole numbers. Rounding differences go to the approve claims."""
    counts = {level: round(share * total) for level, share in mix.items() if level != 0}
    return {0: total - sum(counts.values()), **counts}


GROUPS = {0: "approve", 1: "one", 2: "two"}


def build_test() -> list[dict]:
    """The fixed test set: the same 200 claims before and after every stage."""
    counts = {level: round(share * TEST_SIZE) for level, share in TEST_MIX.items()}
    held_back = TEST_SIZE - sum(counts.values())
    main = make_dataset(TEST_SEED, counts, TRAIN_RULES)
    extra = make_dataset(TEST_SEED, {1: held_back}, ["R9", "R10"], exclude={row["text"] for row in main})
    rows = [{**row, "group": GROUPS.get(len(row["rules"]), "three_plus")} for row in main]
    rows += [{**row, "group": "held_back"} for row in extra]
    random.Random(TEST_SEED).shuffle(rows)
    return rows


def build_train(stage: int, total: int, seed: int) -> list[dict]:
    """Training claims for one stage. None of them appears in the test."""
    if seed == TEST_SEED:
        raise ValueError(f"seed {TEST_SEED} is kept for the test")
    rows = make_dataset(
        seed,
        counts_for(STAGE_MIX[stage], total),
        TRAIN_RULES,
        exclude={row["text"] for row in build_test()} | {claim for claim, _ in EXAMPLES},
    )
    return [{**row, "group": GROUPS.get(len(row["rules"]), "three_plus")} for row in rows]


class ExpenseTaskset(vf.Taskset[ExpenseTask, ExpenseConfig]):
    def load(self) -> list[ExpenseTask]:
        cfg = self.config
        if cfg.split == "test":
            rows = build_test()[: cfg.num_tasks]
        elif cfg.split == "train":
            rows = build_train(cfg.stage, cfg.num_tasks, cfg.seed)
        else:
            raise ValueError(f'split must be "test" or "train", not {cfg.split!r}')
        return [
            ExpenseTask(
                ExpenseData(prompt=row["text"], system_prompt=SYSTEM, rules=row["rules"], group=row["group"]),
                cfg.task,
            )
            for row in rows
        ]
