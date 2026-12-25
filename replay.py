"""Score the MultihopSpatial predictions in Tables 4 and 5."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f]


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, right - left) * max(0, bottom - top)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def score(q, p):
    gold = "abcd"[("abcd".index(q["gold"]) - p["rotation"]) % 4]
    choice = p["letter"] == gold
    box = p["box"]
    hit = False
    if box and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1:
        x, y, w, h = q["box"]
        pixels = [a * b for a, b in zip(box, q["size"] * 2)]
        # The benchmark rounds IoU before applying its threshold.
        hit = round(iou([x, y, x + w, y + h], pixels), 4) >= 0.5
    return choice, hit, choice and hit


def evaluate(path, questions):
    results = {}
    rotated = defaultdict(dict)
    for p in read(path):
        i = p["id"]
        row = score(questions[i], p)
        if not p["rotation"]:
            results[i] = row
        if questions[i]["rotate"]:
            rotated[i][p["rotation"]] = row[2]
    assert results.keys() == questions.keys()
    assert len(rotated) == 11 and all(len(v) == 4 for v in rotated.values())
    return results, sum(all(v.values()) for v in rotated.values())


def change(ids, questions, before, after):
    # Resample whole photographs, retaining all questions about each.
    photos = defaultdict(list)
    for i in ids:
        photos[questions[i]["photo"]].append(int(after[i][2]) - int(before[i][2]))
    delta = np.array([d for group in photos.values() for d in group])
    counts = np.array([(sum(v), len(v)) for _, v in sorted(photos.items())])
    rng = np.random.default_rng(5051)
    rates = []
    for _ in range(50):
        take = rng.integers(len(counts), size=(100, len(counts)))
        gains, n = counts[take].sum(axis=1).T
        rates.extend(100 * gains / n)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    print(
        f"  fixed {(delta == 1).sum()}, lost {(delta == -1).sum()}, net {delta.sum():+d} "
        f"({100 * delta.mean():+.2f} pp, 95% CI [{lo:.2f}, {hi:.2f}])"
    )


def main(folder):
    questions = {q["id"]: q for q in read("inputs/multihop.jsonl")}
    held = [i for i, q in questions.items() if q["held_out"]]
    stages = []
    print("Table 4       Choice   Location      Joint   Both correct   Full test   All 4 orders")
    for stage in ("base", "sft", "grpo"):
        results, orders = evaluate(folder / f"{stage}.jsonl", questions)
        scores = np.array([results[i] for i in held])
        rates = " ".join(f"{x:9.2%}" for x in scores.mean(0))
        full = np.mean([r[2] for r in results.values()])
        print(
            f"{stage:10} {rates}    {scores[:, 2].sum():4}/{len(held)}       {full:.2%}     {orders}/11"
        )
        if stages:
            change(held, questions, stages[-1], results)
        stages.append(results)

    print("\nTable 5         n      Base       SFT      GRPO    SFT to GRPO")
    for key, group in [
        ("view", "ego"),
        ("view", "exo"),
        ("hop", "1hop"),
        ("hop", "2hop"),
        ("hop", "3hop"),
    ]:
        ids = [i for i in held if questions[i][key] == group]
        rates = [np.mean([stage[i][2] for i in ids]) for stage in stages]
        print(f"{group:12} {len(ids):4}", *(f"{x:9.2%}" for x in rates), end="")
        change(ids, questions, *stages[1:])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("predictions"))
