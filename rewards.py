"""Estimate the share of mixed choice rewards in each GRPO epoch (Figure 7)."""

import sys
from collections import defaultdict
from itertools import combinations_with_replacement

import numpy as np


def estimate(path):
    logs = np.loadtxt(path, delimiter=",", skiprows=1)
    mean, sd = logs[:, 1], logs[:, 2]
    # An update averages four microbatches, each containing 32 completions.
    wrong = np.rint(128 * (1 - mean)).astype(int)
    candidates = decode(wrong, sd)
    # Four updates admit multiple solutions. Leave them out of the fit.
    counts = np.array([c[0] if len(c) == 1 else [-1] * 4 for c in candidates])
    hist = np.array([np.bincount(x[x >= 0], minlength=33) for x in np.split(counts, 16)])
    rates = mle(hist).reshape(4, 4, 5).mean(axis=1)
    print("Epoch     All correct    Mixed    All wrong")
    for name, p in zip(["1", "2", "3", "4", "All"], np.vstack([rates, rates.mean(0)])):
        print(f"{name:5} {p[0]:14.1%} {p[1:4].sum():9.1%} {p[4]:11.1%}")


def decode(wrong, sd, tolerance=2e-7):
    # The MCQ reward is 0/1. A microbatch has 32 answers from eight groups.
    # TRL logs the mean of four sample standard deviations per optimizer step.
    # The order of the four microbatches is immaterial.
    sets = defaultdict(list)
    for items in combinations_with_replacement(range(33), 4):
        sets[sum(items)].append(items)
    sig = np.sqrt(np.arange(33) * (32 - np.arange(33)) / (32 * 31))
    arr = {k: np.asarray(v) for k, v in sets.items()}
    vals = {k: sig[v].mean(1) for k, v in arr.items()}
    out = [arr[n][abs(vals[n] - s) <= tolerance] for n, s in zip(wrong, sd)]
    assert all(len(c) for c in out)
    return out


def mle(counts, iterations=5500):
    # Each row is the histogram of 0..32 wrong letters per microbatch.
    # p[j] = probability of j wrong letters in one group of four.
    # For a microbatch, eight independently drawn question counts are added.
    # EM uses P(j | total=t) = p[j] * P(7 other groups sum to t-j) / P(total=t).
    observed = counts.sum(1)
    error_rate = (counts @ np.arange(33)) / observed / 32
    p = np.full((len(counts), 5), 0.02)
    p[:, 4] = np.maximum(0.03, error_rate - 0.03)
    p[:, 0] = 1 - p[:, 4] - 0.06
    for _ in range(iterations):
        z = np.fft.rfft(p, n=36, axis=1)
        other = np.maximum(0, np.fft.irfft(z**7, n=36, axis=1)[:, :29])
        sums = np.maximum(1e-30, np.fft.irfft(z**8, n=36, axis=1)[:, :33])
        ratio = counts / sums
        nxt = p * np.stack([np.sum(other * ratio[:, j : j + 29], axis=1) for j in range(5)], axis=1)
        nxt /= nxt.sum(axis=1, keepdims=True)
        change = np.max(abs(nxt - p))
        p = nxt
        if change < 1e-10:
            break
    return p


if __name__ == "__main__":
    estimate(sys.argv[1] if len(sys.argv) > 1 else "predictions/rewards.csv")
