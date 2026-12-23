"""The expense policy as code. Every right answer in the taskset comes from here."""

METROS = {"Mumbai", "Delhi", "Bengaluru"}
PERSONAL = {"gift", "clothing", "toiletries"}
WEEKEND = {"Saturday", "Sunday"}


def broken_rules(c: dict) -> list[str]:
    """Return every rule this claim breaks, in order. An empty list means APPROVE."""
    out = []
    category = c["category"]

    # R1: any claim above Rs 500 needs a receipt
    if c["amount"] > 500 and not c["receipt"]:
        out.append("R1")
    # R2: filed within 30 days of the expense
    if c["days_to_file"] > 30:
        out.append("R2")
    # R3: meals, at most Rs 1,500 per person per day
    if category == "meal" and c["amount"] > 1500 * c["people"] * c["days"]:
        out.append("R3")
    # R4: hotels, at most Rs 8,000 per night, or Rs 12,000 in a metro
    if category == "hotel":
        limit = 12000 if c["city"] in METROS else 8000
        if c["amount"] > limit * c["nights"]:
            out.append("R4")
    # R5: economy only, unless the flight is longer than 6 hours
    if category == "flight" and c["flight_class"] == "business" and c["flight_hours"] <= 6:
        out.append("R5")
    # R6: taxis, at most Rs 2,000 per day
    if category == "taxi" and c["amount"] > 2000 * c["days"]:
        out.append("R6")
    # R7: alcohol is never paid for (only meals and team events have this field)
    if c.get("alcohol", False):
        out.append("R7")
    # R8: team events above Rs 10,000 need approval beforehand
    if category == "team_event" and c["amount"] > 10000 and not c["pre_approved"]:
        out.append("R8")
    # R9: personal items are never paid for
    if category == "other" and c["item"] in PERSONAL:
        out.append("R9")
    # R10: weekend expenses are paid only during an approved work trip
    if c["weekday"] in WEEKEND and not c["on_trip"]:
        out.append("R10")
    return out
