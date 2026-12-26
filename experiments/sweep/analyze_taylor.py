"""Test of TAYLOR.md (stdlib only): python3 analyze_taylor.py  (run in this folder)."""
import json

from analyze import interval

mean = lambda v: sum(v) / len(v)
tally = {}
for m in "turbo8 hyper8 flux28 zimage krea2 ideogram ernie qwen".split():
    load = lambda d: {r["prompt_id"]: r for r in map(json.loads, open(f"results/{d}/samples.jsonl"))}
    T, M = load(f"taylor-{m}"), load(f"multi-{m}")
    ids = sorted(T)
    print(f"== {m} n={len(ids)} max_ref_check={max(T[i]['ref_check']['lpips'] for i in ids):.4f}")
    for key in T[ids[0]]["reuse"]:
        name, order = key.split("/")
        t = [T[i]["reuse"][key]["lpips"] for i in ids]
        d = [M[i]["drop"][name]["lpips"] for i in ids]
        c = [M[i]["reuse"][name]["lpips"] for i in ids]
        ci = interval(mean, [a - b for a, b in zip(t, d)])
        verdict = "helps" if ci[1] < 0 else "worse" if ci[0] > 0 else "no clear difference"
        gap = mean(t) - mean(d)
        v = tally.setdefault(order, {}).setdefault(verdict, [0, 0])
        v[0] += 1
        v[1] += abs(gap) >= 0.01
        print(f"  {name:8} {order} {verdict:20} taylor/drop/plain={mean(t):.3f}/{mean(d):.3f}/{mean(c):.3f} "
              f"ci=[{ci[0]:+.4f},{ci[1]:+.4f}]")
print("tally against drop (patterns, with gap >= 0.01):", tally)
