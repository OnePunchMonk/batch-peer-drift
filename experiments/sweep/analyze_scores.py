"""ImageReward, CLIP score and latency tallies for the multi-step arms.

  python3 experiments/sweep/analyze_scores.py > experiments/sweep/results/scores_summary.txt
"""
import json
import os
import statistics as st

from analyze import interval

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SETUPS = "turbo8 hyper8 flux28 zimage krea2 ideogram ernie qwen".split()


def mean(v):
    return sum(v) / len(v)


def sets(setup):
    return ["two", "spread3", "run3"] + (["half"] if setup == "flux28" else [])


with open(f"{R}/scores.jsonl") as f:
    X = {(r["setup"], r["id"], r["tag"]): r for r in map(json.loads, f)}

for metric in ("reward", "clip"):
    for method, tag in (("cache", "S"), ("taylor", "To1")):
        tally = {"better": 0, "worse": 0, "unclear": 0}
        lines = []
        for setup in SETUPS:
            ids = sorted({k[1] for k in X if k[0] == setup})
            for s in sets(setup):
                a = [X[setup, i, f"{tag}{s}"][metric] for i in ids]
                b = [X[setup, i, f"D{s}"][metric] for i in ids]
                gap = [x - y for x, y in zip(a, b)]
                lo, hi = interval(mean, gap)
                verdict = "better" if lo > 0 else "worse" if hi < 0 else "unclear"
                tally[verdict] += 1
                lines.append(f"  {setup:9s} {s:8s} n={len(ids)} {method}={mean(a):.3f} drop={mean(b):.3f} "
                             f"gap={mean(gap):+.3f} [{lo:+.3f}, {hi:+.3f}] {verdict}")
        print(f"{metric}: {method} against drop (higher is better) {tally}")
        print("\n".join(lines))

ratios = {"cache": [], "taylor": []}
print("latency, median seconds per image (3 measured prompts per arm)")
for setup in SETUPS:
    with open(f"{R}/latency/{setup}.json") as f:
        d = json.load(f)
    t = {k: st.median(v) for k, v in d["seconds"].items()}
    for s in sets(setup):
        print(f"  {setup:9s} {s:8s} {d['gpu']} full={t['full/None']:.2f} cache={t['cache/' + s]:.2f} "
              f"taylor={t['taylor/' + s]:.2f} drop={t['drop/' + s]:.2f}")
        for m in ratios:
            ratios[m].append(t[f"{m}/{s}"] / t[f"drop/{s}"])
for m, v in ratios.items():
    print(f"{m} time / drop time: min {min(v):.3f} median {st.median(v):.3f} max {max(v):.3f}")
