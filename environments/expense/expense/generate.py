"""Makes random expense claims whose right answers are known exactly.

make_clean -> break_rule -> make_claim (checks itself) -> render -> make_dataset
"""

import random

from expense.rules import METROS, PERSONAL, WEEKEND, broken_rules

ALL_RULES = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10"]
HELD_BACK = {"R9", "R10"}  # never broken in training claims
TRAIN_RULES = [r for r in ALL_RULES if r not in HELD_BACK]

# Which rules each category can break.
CAN_BREAK = {
    "meal": {"R1", "R2", "R3", "R7", "R10"},
    "hotel": {"R1", "R2", "R4", "R10"},
    "flight": {"R1", "R2", "R5", "R10"},
    "taxi": {"R1", "R2", "R6", "R10"},
    "team_event": {"R1", "R2", "R7", "R8", "R10"},
    "other": {"R1", "R2", "R9", "R10"},
}

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CITIES = sorted(METROS) + ["Chennai", "Hyderabad", "Jaipur", "Kolkata", "Pune"]
WORK_ITEMS = ["notebook", "keyboard", "laptop stand", "mouse", "webcam", "desk lamp"]


# ---------- small helpers ----------

def amount_between(rng: random.Random, low: int, high: int) -> int:
    """A random amount in steps of Rs 10. Both ends are possible."""
    return rng.randint(low // 10, high // 10) * 10


def under(rng: random.Random, limit: int) -> int:
    """An allowed amount. 3 in 10 sit just under the limit, or exactly on it."""
    low = int(limit * 0.9) if rng.random() < 0.3 else min(200, limit // 4)
    return amount_between(rng, low, limit)


def over(rng: random.Random, limit: int) -> int:
    """An amount above the limit. 3 in 10 are only just above it."""
    high = int(limit * 1.1) if rng.random() < 0.3 else limit * 2
    return amount_between(rng, limit + 10, high)


def spending_limit(c: dict) -> int:
    """The most this claim may cost under R3, R4, R6 or R8."""
    if c["category"] == "meal":
        return 1500 * c["people"] * c["days"]
    if c["category"] == "hotel":
        return (12000 if c["city"] in METROS else 8000) * c["nights"]
    if c["category"] == "taxi":
        return 2000 * c["days"]
    if c["category"] == "team_event":
        return 10000
    raise ValueError(f"{c['category']} has no spending limit")


def touches_weekend(c: dict) -> bool:
    """True if any day of the claim is a Saturday or Sunday."""
    length = c.get("days") or c.get("nights") or 1
    return WEEKDAYS.index(c["weekday"]) + length - 1 >= 5


# ---------- making claims ----------

def make_clean(rng: random.Random, category: str) -> dict:
    """A claim that breaks no rule."""
    c = {"category": category, "days_to_file": rng.randint(1, 30), "weekday": rng.choice(WEEKDAYS)}

    if category == "meal":
        c.update(people=rng.randint(1, 5), days=rng.randint(1, 3), alcohol=False)
        c["amount"] = under(rng, spending_limit(c))
    elif category == "hotel":
        c.update(city=rng.choice(CITIES), nights=rng.randint(1, 4))
        # at least Rs 2,000 a night, so the price is believable
        c["amount"] = max(under(rng, spending_limit(c)), 2000 * c["nights"])
    elif category == "flight":
        c["flight_hours"] = rng.randint(1, 14)
        # business class is only clean on flights longer than 6 hours
        business = c["flight_hours"] > 6 and rng.random() < 0.6
        c["flight_class"] = "business" if business else "economy"
        c["amount"] = amount_between(rng, 40000, 95000) if business else amount_between(rng, 3000, 30000)
    elif category == "taxi":
        c.update(city=rng.choice(CITIES), days=rng.randint(1, 4))
        c["amount"] = under(rng, spending_limit(c))
    elif category == "team_event":
        c.update(pre_approved=rng.random() < 0.5, alcohol=False)
        big = c["pre_approved"] and rng.random() < 0.6
        c["amount"] = over(rng, 10000) if big else max(under(rng, 10000), 2000)
    elif category == "other":
        c["item"] = rng.choice(WORK_ITEMS)
        c["amount"] = amount_between(rng, 100, 5000)
    else:
        raise ValueError(f"unknown category: {category}")

    # a small claim may go without a receipt
    c["receipt"] = c["amount"] > 500 or rng.random() < 0.5
    # a claim that touches a weekend is only clean on an approved trip
    c["on_trip"] = touches_weekend(c) or rng.random() < 0.3
    return c


def break_rule(rng: random.Random, c: dict, rule: str) -> None:
    """Change the claim just enough to break one rule."""
    if rule == "R1":
        c["receipt"] = False
        if c["amount"] <= 500:
            c["amount"] = amount_between(rng, 510, 1500)
    elif rule == "R2":
        c["days_to_file"] = rng.randint(31, 33) if rng.random() < 0.3 else rng.randint(34, 90)
    elif rule in ("R3", "R4", "R6"):
        c["amount"] = over(rng, spending_limit(c))
    elif rule == "R5":
        c["flight_class"] = "business"
        c["flight_hours"] = rng.randint(1, 6)
        c["amount"] = amount_between(rng, 15000, 60000)
    elif rule == "R7":
        c["alcohol"] = True
    elif rule == "R8":
        c["pre_approved"] = False
        c["amount"] = over(rng, 10000)
    elif rule == "R9":
        c["item"] = rng.choice(sorted(PERSONAL))
    elif rule == "R10":
        c["weekday"] = rng.choice(sorted(WEEKEND))
        c["on_trip"] = False


def make_claim(rng: random.Random, n_broken: int, allowed_rules: list[str]) -> dict:
    """A claim that breaks exactly n_broken rules, all from allowed_rules."""
    allowed = set(allowed_rules)
    if n_broken == 0:
        category, rules = rng.choice(sorted(CAN_BREAK)), []
    else:
        # Pick a rule first, then a category that fits. Picking the category first
        # would give far too many R1s and R2s, because every category can break those.
        options = [
            (rule, category)
            for rule in ALL_RULES
            for category in sorted(CAN_BREAK)
            if rule in CAN_BREAK[category] & allowed and len(CAN_BREAK[category] & allowed) >= n_broken
        ]
        if not options:
            raise ValueError(f"no category can break {n_broken} of {sorted(allowed)}")
        first = rng.choice(sorted({rule for rule, _ in options}))
        category = rng.choice([cat for rule, cat in options if rule == first])
        others = sorted(CAN_BREAK[category] & allowed - {first})
        rules = [first] + rng.sample(others, n_broken - 1)

    wanted = [r for r in ALL_RULES if r in rules]
    for _ in range(1000):
        c = make_clean(rng, category)
        for rule in wanted:
            break_rule(rng, c, rule)
        # Breaking one rule can break another by accident. Keep only exact matches.
        if broken_rules(c) == wanted:
            return c
    raise RuntimeError(f"could not make a {category} claim that breaks {wanted}")


# ---------- turning a claim into text ----------

def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def render(rng: random.Random, c: dict) -> str:
    """The claim as short text. It states every fact the policy could need."""
    rs = f"Rs {c['amount']:,}"
    day = c["weekday"]
    category = c["category"]

    if category == "meal":
        when = f"on a {day}" if c["days"] == 1 else f"over {c['days']} days starting on a {day}"
        who = "1 person" if c["people"] == 1 else f"{c['people']} people"
        lead = rng.choice([f"Meals for {who} {when}, {rs} in total.", f"{rs} in total for meals for {who} {when}."])
    elif category == "hotel":
        stay = plural(c["nights"], "night")
        lead = rng.choice([
            f"Hotel in {c['city']} for {stay} starting on a {day}, {rs} in total.",
            f"{rs} in total for {stay} at a hotel in {c['city']}, starting on a {day}.",
        ])
    elif category == "flight":
        hours = plural(c["flight_hours"], "hour")
        lead = rng.choice([
            f"{c['flight_class'].capitalize()}-class flight on a {day}, {hours} long, {rs}.",
            f"{rs} for a flight of {hours} in {c['flight_class']} class on a {day}.",
        ])
    elif category == "taxi":
        when = f"on a {day}" if c["days"] == 1 else f"over {c['days']} days starting on a {day}"
        lead = rng.choice([f"Taxis in {c['city']} {when}, {rs} in total.", f"{rs} in total for taxis in {c['city']} {when}."])
    elif category == "team_event":
        lead = rng.choice([f"Team event on a {day}, {rs}.", f"{rs} for a team event on a {day}."])
    else:
        item = c["item"] if c["item"] in ("clothing", "toiletries") else f"a {c['item']}"
        lead = rng.choice([f"Bought {item} on a {day}, {rs}.", f"{rs} for {item}, bought on a {day}."])

    facts = [
        "Receipt attached." if c["receipt"] else "No receipt.",
        f"Filed {plural(c['days_to_file'], 'day')} after the expense.",
        "During an approved work trip." if c["on_trip"] else "Not on a work trip.",
    ]
    if "alcohol" in c:
        facts.append(rng.choice(["Includes alcohol.", "Includes beer.", "Includes wine."]) if c["alcohol"] else "No alcohol.")
    if "pre_approved" in c:
        facts.append("Approved by the manager beforehand." if c["pre_approved"] else "No manager approval.")
    # Shuffled, so the model can't rely on where a fact sits.
    rng.shuffle(facts)
    return " ".join([lead, *facts])


# ---------- a whole set of claims ----------

def make_dataset(
    seed: int,
    counts: dict[int, int],
    allowed_rules: list[str],
    exclude: set[str] = frozenset(),
) -> list[dict]:
    """Distinct claims, shuffled. The same seed always gives the same claims.

    counts maps rules broken to how many claims, e.g. {0: 40, 1: 60}.
    The key 3 means "3 or more". No text in `exclude` is used.
    """
    rng = random.Random(seed)
    seen, rows = set(exclude), []
    for level, how_many in sorted(counts.items()):
        made = 0
        while made < how_many:
            n_broken = rng.choice([3, 3, 4]) if level == 3 else level
            c = make_claim(rng, n_broken, allowed_rules)
            text = render(rng, c)
            if text in seen:
                continue
            seen.add(text)
            rows.append({"text": text, "rules": broken_rules(c), "claim": c})
            made += 1
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    # Print a few claims to read by hand.
    for row in make_dataset(seed=1, counts={0: 4, 1: 4, 2: 3, 3: 2}, allowed_rules=ALL_RULES):
        print(f"{', '.join(row['rules']) or 'NONE':<16} {row['text']}")
