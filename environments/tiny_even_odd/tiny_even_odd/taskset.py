import random

import verifiers.v1 as vf

SYSTEM = (
    "Reply with exactly one word, EVEN or ODD, with no punctuation."
)

def score_reply(reply: str, answer: str) -> float:
    if reply.strip().upper() == answer:
        return 1.0
    return 0.0

class EvenOddData(vf.TaskData):
    answer: str
    """Whether a number is odd or even"""

class EvenOddTask(vf.Task[EvenOddData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        # even-odd is single-turn: refuse a second turn so the model answers once.
        return trace.num_turns >= 1

    @vf.reward(weight=1.0)
    async def exact_match(self, trace: vf.Trace) -> float:
        # Lenient: ignore surrounding spaces and letter case, ' even ' and 'EVEN' mean the same answer.
        return score_reply(trace.last_reply or "", self.data.answer)

    async def validate(self, runtime: vf.Runtime) -> bool:
        # Gold check: a perfect reply must get full marks.
        # A perfect model would reply with just the answer word, e.g. "EVEN".
        perfect_reply = self.data.answer
        return score_reply(perfect_reply, self.data.answer) == 1.0

class EvenOddConfig(vf.TasksetConfig):
    num_tasks: int = 100
    seed: int = 0


class EvenOddTaskset(vf.Taskset[EvenOddTask, EvenOddConfig]):
    def load(self) -> list[EvenOddTask]:
        
        tasks = []
        rng = random.Random(self.config.seed)
        half = self.config.num_tasks // 2
        for _k in rng.sample(range(1, 501), half):
            x = _k * 2
            pmpt = f"Is {x} even or odd?"
            ans = "EVEN"

            data = EvenOddData(prompt=pmpt, system_prompt=SYSTEM, answer=ans)
            task = EvenOddTask(data, self.config.task)
            tasks.append(task)

        for _k in rng.sample(range(1, 501), half):
            x = _k * 2 - 1
            pmpt = f"Is {x} even or odd?"
            ans = "ODD"

            data = EvenOddData(prompt=pmpt, system_prompt=SYSTEM, answer=ans)
            task = EvenOddTask(data, self.config.task)
            tasks.append(task)

        rng.shuffle(tasks)
        return tasks