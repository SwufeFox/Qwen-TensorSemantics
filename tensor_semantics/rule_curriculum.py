"""Frozen text-only intervention groups for the positive reciprocal trend rule."""
import json
from collections import Counter, defaultdict
from itertools import product

from .scoring import invalid_constant, unique_keys

DIRECTIONS = ("up", "down")
MAPPINGS = ("identity", "inverse")
ROLES = ("observed", "target")
STATES = tuple(product(DIRECTIONS, MAPPINGS, ROLES))

# Each group contains a matched pair of direction descriptions, a matched pair
# of definitions, and one yes/no question frame shared by both quantities.
TRAIN_TEMPLATES = (
    (
        ("The observed quantity x rose from first to last.", "The observed quantity x fell from first to last."),
        ("The target q equals x.", "The target q equals 1/x."),
        "Did {symbol} rise from first to last?",
    ),
    (
        ("x started lower and ended higher.", "x started higher and ended lower."),
        ("The value of q is exactly the value of x.", "The value of q is the reciprocal of x."),
        "Was the ending value of {symbol} higher than its starting value?",
    ),
    (
        ("The final value of x is greater than its first value.", "The final value of x is less than its first value."),
        ("Use x itself as q.", "Use one divided by x as q."),
        "Did {symbol} go up?",
    ),
    (
        ("x shows an increase across the two measurements.", "x shows a decrease across the two measurements."),
        ("Define q by the equation q=x.", "Define q by the equation q=1/x."),
        "Is {symbol} larger at the end than at the beginning?",
    ),
    (
        ("The later value of x is above the earlier value.", "The later value of x is below the earlier value."),
        ("q and x are equal at each observation.", "q and x multiply to one at each observation."),
        "Does {symbol} increase over the period?",
    ),
    (
        ("From the beginning to the end, x goes up.", "From the beginning to the end, x goes down."),
        ("Take q to be identical to x.", "Take q to be the multiplicative inverse of x."),
        "Is the last value of {symbol} greater than the first?",
    ),
    (
        ("x finishes at a greater value than it began.", "x finishes at a smaller value than it began."),
        ("To obtain q, copy x.", "To obtain q, put x in the denominator with one in the numerator."),
        "Did {symbol} end above its initial value?",
    ),
    (
        ("The first reading for x is smaller than the second.", "The first reading for x is bigger than the second."),
        ("At both times, q has the same magnitude as x.", "At both times, q is one over x."),
        "Is {symbol} higher at the second reading?",
    ),
)

DEV_TEMPLATES = (
    (
        ("Between the initial and final readings, x moved upward.", "Between the initial and final readings, x moved downward."),
        ("Assign the reading of x unchanged to q.", "Assign the reciprocal of the reading of x to q."),
        "Is there an upward trend in {symbol} between the readings?",
    ),
    (
        ("The terminal reading of x exceeded its starting level.", "The terminal reading of x fell below its starting level."),
        ("The two symbols x and q denote the same reading.", "The reading q is the number which multiplies x to give unity."),
        "Does the terminal reading for {symbol} exceed its baseline?",
    ),
    (
        ("x gained ground over the interval.", "x lost ground over the interval."),
        ("At each endpoint, obtain q by retaining the value of x.", "At each endpoint, obtain q by dividing unity by x."),
        "Can {symbol} be said to have gained over this span?",
    ),
    (
        ("x went from a smaller amount to a larger one.", "x went from a larger amount to a smaller one."),
        ("Give q the measurement recorded for x.", "Give q the result of reciprocating the measurement recorded for x."),
        "Did the amount represented by {symbol} become larger?",
    ),
    (
        ("The two endpoints of x give a positive net change.", "The two endpoints of x give a negative net change."),
        ("The conversion from x to q leaves its value intact.", "The conversion from x to q replaces it with its multiplicative reciprocal."),
        "Is the net change for {symbol} positive?",
    ),
    (
        ("The change in x across the interval had positive sign.", "The change in x across the interval had negative sign."),
        ("Read q as the number shown for x.", "Read q as the quotient of one by the number shown for x."),
        "Would the final-minus-initial change of {symbol} have positive sign?",
    ),
    (
        ("The beginning measurement of x was the lesser of the two.", "The beginning measurement of x was the greater of the two."),
        ("q reproduces the corresponding magnitude of x.", "q reproduces the inverse magnitude of x, with one as the numerator."),
        "Is the beginning measurement of {symbol} the lesser one?",
    ),
    (
        ("Relative to its initial level, x ended on the high side.", "Relative to its initial level, x ended on the low side."),
        ("For q, retain x with no transformation.", "For q, apply a reciprocal transformation to x."),
        "Compare the endpoints of {symbol}. Is the end higher?",
    ),
    (
        ("Subtract the first reading of x from the last and the result is positive.", "Subtract the first reading of x from the last and the result is negative."),
        ("Set q so its difference from x is zero.", "Set q so its product with x is one."),
        "When the first value is subtracted from the last, is the difference for {symbol} above zero?",
    ),
    (
        ("Over the measurement span, x registered a net gain.", "Over the measurement span, x registered a net loss."),
        ("For every measurement, q is a duplicate of x.", "For every measurement, q is one divided by the corresponding x."),
        "Did {symbol} register a gain by the final measurement?",
    ),
    (
        ("The last reading put x above its baseline.", "The last reading put x below its baseline."),
        ("For q, use the corresponding x reading as it stands.", "For q, invert the reading x by taking one over it."),
        "Does {symbol} finish above baseline?",
    ),
    (
        ("x advanced to a higher level by the final reading.", "x retreated to a lower level by the final reading."),
        ("On the same time index, the readings of x and q coincide.", "On the same time index, the readings of x and q are reciprocals."),
        "Has {symbol} advanced to a higher level by the final reading?",
    ),
    (
        ("Measured at the endpoints, x finished ahead of its initial value.", "Measured at the endpoints, x finished behind its initial value."),
        ("Let q take the numerical value recorded as x.", "Let q take the fraction with numerator one and denominator x."),
        "Does the ending {symbol} surpass the initial {symbol}?",
    ),
    (
        ("The entry reading of x ranks lower than the exit reading.", "The entry reading of x ranks higher than the exit reading."),
        ("For any paired readings, their equality q = x holds.", "For any paired readings, their product x times q is unity."),
        "Among the two readings for {symbol}, does the exit one rank higher?",
    ),
    (
        ("At closing, x outpaced its opening value.", "At closing, x trailed its opening value."),
        ("Treat q as an alternative name for the value x.", "Treat q as the inverse of the value x under multiplication."),
        "Was the closing value of {symbol} above its opening value?",
    ),
    (
        ("From the earlier observation to the later one, x increased in magnitude.", "From the earlier observation to the later one, x decreased in magnitude."),
        ("The map sending a reading x to q is the identity map.", "The map sending a reading x to q sends a positive number to its reciprocal."),
        "Across these observations, did the magnitude of the positive quantity {symbol} grow?",
    ),
)


def rule_answer(state):
    """Compose the observed direction with the rule only for a target question."""
    direction, mapping, role = (state[k] for k in ("direction", "mapping", "role"))
    if (direction, mapping, role) not in STATES:
        raise ValueError(f"unknown rule state: {state!r}")
    return (direction == "up") != (mapping == "inverse" and role == "target")


def _make_group(split, i, template):
    directions, mappings, question = template
    group = f"rule-{split}-{i:02}"
    rows = []
    for direction, mapping, role in STATES:
        condition = "_".join((direction, mapping, role))
        state = {"direction": direction, "mapping": mapping, "role": role}
        surface = {
            "direction": directions[DIRECTIONS.index(direction)],
            "mapping": mappings[MAPPINGS.index(mapping)],
            "question": question.format(symbol="x" if role == "observed" else "q"),
        }
        prompt = ("All values are positive. Return a JSON object with a Boolean key named answer.\n"
                  + "\n".join(surface.values()) + "\nJSON:")
        rows.append({"id": f"{group}/{condition}", "group": group,
                     "split": split, "condition": condition, "prompt": prompt,
                     "state": state, "surface": surface, "target": {"answer": rule_answer(state)}})
    return rows


def _groups(rows):
    grouped = defaultdict(dict)
    for row in rows:
        state = tuple(row["state"][k] for k in ("direction", "mapping", "role"))
        if state in grouped[row["group"]]:
            raise ValueError(f"repeated rule state in {row['group']}")
        grouped[row["group"]][state] = row
    if not grouped or any(set(group) != set(STATES) for group in grouped.values()):
        raise ValueError("need complete groups of all eight rule states")
    return grouped


def audit_rules(rows):
    """Check closure and the truth balance of the intended response views."""
    grouped = _groups(rows)
    # On target queries neither the direction nor the mapping alone predicts the
    # label. On observed queries a direction view is intentionally sufficient.
    views = defaultdict(list)
    for group in grouped.values():
        for row in group.values():
            answer = rule_answer(row["state"])
            if row["target"] != {"answer": answer} or type(row["target"]["answer"]) is not bool:
                raise ValueError(f"rule target disagrees with explicit state: {row['id']}")
            role = row["state"]["role"]
            surface = row["surface"]
            views[(row["group"], role, "mapping", surface["mapping"], surface["question"])].append(answer)
            if role == "target":
                views[(row["group"], role, "direction", surface["direction"], surface["question"])].append(answer)
    if any(Counter(answers) != {False: 1, True: 1} for answers in views.values()):
        raise ValueError("a rule group has an unbalanced condition view")
    return {"groups": len(grouped), "rows": sum(map(len, grouped.values())), "balanced_views": len(views)}


def rule_splits():
    """Return the canonical group, training groups, and wording-held-out groups."""
    splits = {
        split: [row for i, template in enumerate(templates) for row in _make_group(split, i, template)]
        for split, templates in (("train", TRAIN_TEMPLATES), ("dev", DEV_TEMPLATES))
    }
    for rows in splits.values():
        audit_rules(rows)
    for kind in ("direction", "mapping", "question"):
        train_words = {r["surface"][kind].casefold() for r in splits["train"]}
        dev_words = {r["surface"][kind].casefold() for r in splits["dev"]}
        if train_words & dev_words:
            raise ValueError(f"shared train/dev {kind} wording")
    return {"canonical": _make_group("train", 0, TRAIN_TEMPLATES[0]), **splits}


EXPLICIT_RULE = (
    "First identify the quantity named in the question. If it asks about observed x, "
    "use the stated direction of x and ignore the target definition. If it asks about q, "
    "a direct definition preserves the direction of x, and a reciprocal definition for "
    "positive quantities reverses it. The answer is true exactly when the asked quantity rises.\n"
)


def explicit_rule_splits():
    """Add the same public mathematical rule to every prompt in the frozen design."""
    return {split: [dict(row, prompt=EXPLICIT_RULE + row["prompt"]) for row in rows]
            for split, rows in rule_splits().items()}


def score_rule(row, decoded):
    try:
        obj = json.loads(decoded, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    except (TypeError, ValueError, RecursionError):
        return {"json": False, "answer": False}
    valid = isinstance(obj, dict) and set(obj) == {"answer"} and type(obj["answer"]) is bool
    return {"json": valid, "answer": valid and obj["answer"] is rule_answer(row["state"])}


def evaluate_rules(rows, predictions):
    rows, predictions = list(rows), list(predictions)
    grouped = _groups(rows)
    study_split = {r["split"] for r in rows}
    if study_split not in ({"train"}, {"dev"}):
        raise ValueError("rule evaluation must use a single known split")
    by_id = {p["id"]: p["decoded"] for p in predictions}
    expected = {r["id"] for r in rows}
    if len(by_id) != len(predictions) or len(expected) != len(rows) or by_id.keys() != expected:
        raise ValueError("need one prediction for each selected rule row")

    scored = {r["id"]: score_rule(r, by_id[r["id"]]) for r in rows}
    per_group = []
    flips = {
        "definition_flip": [((d, "identity", "target"), (d, "inverse", "target")) for d in DIRECTIONS],
        "numeric_flip": [(("up", m, "target"), ("down", m, "target")) for m in MAPPINGS],
        "question_flip": [((d, "inverse", "observed"), (d, "inverse", "target")) for d in DIRECTIONS],
    }
    counts = {key: {"n": 0, "correct": 0} for key in flips}
    for name, group in grouped.items():
        correct = {state: scored[row["id"]]["answer"] for state, row in group.items()}
        per_group.append({"group": name, "n": len(correct), "correct": sum(correct.values()),
                          "complete": all(correct.values())})
        for key, pairs in flips.items():
            counts[key]["n"] += len(pairs)
            counts[key]["correct"] += sum(correct[a] and correct[b] for a, b in pairs)

    n = len(rows)
    answers = sum(s["answer"] for s in scored.values())
    complete = sum(g["complete"] for g in per_group)
    accuracy = answers / n
    if study_split == {"dev"}:
        expected_groups = {f"rule-dev-{i:02}" for i in range(len(DEV_TEMPLATES))}
        passed = (grouped.keys() == expected_groups and accuracy >= .95 and
                  complete / len(grouped) >= .75 and
                  all(c["correct"] / c["n"] >= .75 for c in counts.values()))
    else:
        passed = answers == n
    return {
        "overall": {"n": n, "json": sum(s["json"] for s in scored.values()), "answer": answers},
        "accuracy": accuracy,
        "groups": {"n": len(grouped), "correct": complete},
        "group_results": per_group,
        "flips": counts,
        "passed": passed,
    }
