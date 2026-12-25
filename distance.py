"""Distance comparisons. Forms A, B, C and F follow Table 1 in order."""

import csv
import sys
from collections import Counter, defaultdict
from itertools import chain
from math import dist
from pathlib import Path

import numpy as np

from replay import iou, read


def classify(q, box):
    if box:
        pixels = [x * d / 1000 for x, d in zip(box, q["size"] * 2)]
        if iou(q["target"], pixels) >= 0.5:
            return "correct"
        if iou(q["other"], pixels) >= 0.5:
            return "other"
    return "miss"


def radius(q, box):
    return dist([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], [d / 2 for d in q["size"]])


def interval(delta):
    # One row per photo. Keep both seeds and all questions together.
    delta = delta.reshape(len(delta), -1).mean(1) * 100
    samples = np.random.default_rng(5051).choice(delta, size=(10000, len(delta)))
    lo, hi = np.percentile(samples.mean(1), [2.5, 97.5])
    return f"{delta.mean():+7.3f}  [{lo:.3f}, {hi:.3f}]"


def compare(label, a, b):
    print(f"{label:19} {a.sum():4}  {b.sum():4}  / {a.size:3}    {interval(b.astype(float) - a)}")


def scores(path):
    questions = {q["id"]: q for q in read("inputs/distance_test.jsonl")}
    outcomes = {}
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    for p in chain.from_iterable(map(read, files)):
        i = p["id"]
        for form in "ABCF":
            if form in p:
                outcomes[p["model"], i, form] = classify(questions[i], p[form])

    # Within each photo the slots are near/far for reference 1, then near/far for reference 2.
    def correct(model, forms):
        rows = []
        for i in sorted(questions):
            rows.append(
                [
                    [outcomes[model + seed, i, k] == "correct" for k in forms]
                    for seed in ("13", "42")
                ]
            )
        return np.array(rows).reshape(-1, 4, 2, len(forms)).swapaxes(1, 2)

    standard = correct("standard", "ABCF")
    varied = correct("varied", "ABCF")
    print("Tables 1 and 2     Std  Varied   Total    Change (pp) and 95% CI")
    for j, label in enumerate(["Direct", "Embedded", "Length-matched", "Separate rule"]):
        compare(label, standard[..., j], varied[..., j])

    def pairs(s):
        return s[:, :, 0:2, 1] & s[:, :, 2:4, 1]

    compare("Reference pairs", pairs(standard), pairs(varied))
    old = standard[..., :2].all((2, 3))
    new = varied[..., :2].all((2, 3))
    compare("Complete photos", old, new)
    compare("Reference first", new, correct("dual", "AB").all((2, 3)))
    print("Complete photos by seed:", old.sum(0), new.sum(0))
    gain = varied.astype(float) - standard
    print("Embedded gain minus matched gain (pp):", interval(gain[..., 1] - gain[..., 2]))
    if any(model == "sft" for model, _, _ in outcomes):
        shared = [i for i, q in questions.items() if q["transfer"]]
        print("Transfer to 29 photos (out of 232)")
        for model in ("base", "sft", "grpo", "varied13", "varied42"):
            hits = sum(outcomes[model, i, k] == "correct" for i in shared for k in "AB")
            print(model, hits)
    return questions, outcomes


def diagnostics(questions, outcomes):
    training = defaultdict(list)
    for q in read("inputs/distance_train.jsonl"):
        if q["kind"] == "one":
            training[q["photo"]].append(q)
    hits = 0
    for rows in training.values():
        near, far = sorted(rows, key=lambda q: q["relation"] == "far")
        hits += radius(near, near["target"]) < radius(far, far["target"])
    print("More central candidate correct during training:", hits, "/", len(training))
    for inner in (True, False):
        transitions = Counter()
        for i, q in questions.items():
            if q["relation"] != "near" or (radius(q, q["target"]) < radius(q, q["other"])) != inner:
                continue
            for model in ("standard13", "standard42"):
                transitions[outcomes[model, i, "A"], outcomes[model, i, "B"]] += 1
        print(
            "Figure 2",
            "more central" if inner else "less central",
            sum(n for (a, b), n in transitions.items() if a == "correct"),
            "to",
            sum(n for (a, b), n in transitions.items() if b == "correct"),
            "switched to other:",
            transitions["correct", "other"],
        )

    with open("predictions/attention.csv") as f:
        traces = list(csv.DictReader(f))
    for arm in ("standard", "varied"):
        rows = [r for r in traces if r["model"].startswith(arm)]
        errors = [r for r in rows if outcomes[r["model"], r["id"], "B"] == "other"]
        print(
            arm,
            "wrong object:",
            len(errors),
            "reference preferred:",
            sum(float(r["reference"]) > 0 for r in errors),
            "target preferred:",
            sum(float(r["target"]) > 0 for r in errors),
            "target preferred on all trials:",
            sum(float(r["target"]) > 0 for r in rows),
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        scores(Path(sys.argv[1]))
    else:
        diagnostics(*scores(Path("predictions/distance.jsonl")))
