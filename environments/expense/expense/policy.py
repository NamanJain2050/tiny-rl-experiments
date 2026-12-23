"""The policy in plain English, and the instructions the model reads with every claim.

Keep POLICY and rules.py in step: rules.py decides the right answers.
"""

POLICY = """\
R1. Receipts: any claim above Rs 500 needs a receipt.
R2. Deadline: a claim must be filed within 30 days of the expense.
R3. Meals: at most Rs 1,500 per person per day.
R4. Hotels: at most Rs 8,000 per night. In Mumbai, Delhi and Bengaluru, at most Rs 12,000 per night.
R5. Flights: economy class only. Business class is allowed on flights longer than 6 hours.
R6. Taxis: at most Rs 2,000 per day.
R7. Alcohol: never paid for.
R8. Team events: a team event above Rs 10,000 needs a manager's approval beforehand.
R9. Personal items: gifts, clothing and toiletries are never paid for.
R10. Weekends: an expense on a Saturday or Sunday is paid only during an approved work trip."""

# Solved examples shown to the model (few-shot prompting): one claim to reject, one to approve.
# Neither breaks R9 or R10, because those two are held back for the test.
EXAMPLES = [
    (
        "Meals for 3 people over 2 days starting on a Tuesday, Rs 10,200 in total. Receipt attached. "
        "Filed 12 days after the expense. No alcohol. Not on a work trip.",
        """\
R1: Rs 10,200 is over 500, receipt attached, OK
R2: filed after 12 days, 12 is within 30, OK
R3: 10,200 / 3 people / 2 days = 1,700, over 1,500, BROKEN
R4: not a hotel, OK
R5: not a flight, OK
R6: not a taxi, OK
R7: no alcohol, OK
R8: not a team event, OK
R9: not a personal item, OK
R10: Tuesday is not a weekend, OK
RULES: R3""",
    ),
    (
        "Hotel in Mumbai for 2 nights starting on a Saturday, Rs 21,000 in total. During an approved work trip. "
        "Filed 25 days after the expense. Receipt attached.",
        """\
R1: Rs 21,000 is over 500, receipt attached, OK
R2: filed after 25 days, 25 is within 30, OK
R3: not a meal, OK
R4: 21,000 / 2 nights = 10,500, Mumbai limit is 12,000, OK
R5: not a flight, OK
R6: not a taxi, OK
R7: no alcohol, OK
R8: not a team event, OK
R9: not a personal item, OK
R10: Saturday, during an approved work trip, OK
RULES: NONE""",
    ),
]
EXAMPLE_TEXT = "\n\n".join(f"Claim: {claim}\n{reply}" for claim, reply in EXAMPLES)

SYSTEM = f"""\
You check expense claims against this company policy.

{POLICY}

Check the claim against every rule, in order from R1 to R10. Write one short line for each rule, ending in OK or BROKEN. If a rule needs a sum, write out the sum. If a rule does not apply to this claim, it is OK.

Then write your answer as the last line: RULES: followed by every rule you marked BROKEN. For example, if only R1 and R3 are BROKEN, the last line is:
RULES: R1, R3

If every rule is OK, the last line is:
RULES: NONE

Write nothing after that line.

Here are two solved examples.

{EXAMPLE_TEXT}"""
