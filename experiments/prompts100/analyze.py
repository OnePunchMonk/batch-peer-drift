"""Test 7 verdict per PREREG.md. Usage: analyze.py <report.json> [--cutoff]"""
import json
import random
import sys

r = json.load(open(sys.argv[1]))
P = r["per_sample"]
assert len(P) == 100, len(P)


def losses(rows, k):
    n = len(rows)
    s = sorted(rows, key=lambda p: (p["score"], p["sample_id"]))
    lo = sum(p["cost"] for p in s[:k]) / n
    hi = sum(p["cost"] for p in s[-k:]) / n
    return lo, hi, k * sum(p["cost"] for p in rows) / n / n


def ranks(v):
    order = sorted(v)
    return [order.index(x) + (order.count(x) - 1) / 2 for x in v]


def pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return num / (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** .5


lo, hi, rnd = losses(P, 50)
rng = random.Random(0)
boot = sorted((lambda t: t[1] - t[0])(losses(rng.choices(P, k=100), 50)) for _ in range(2000))
out = {"run_valid": r.get("run_valid"), "low": lo, "high": hi, "random": rnd,
       "ci_high_minus_low": [boot[50], boot[1949]],
       "spearman": pearson(ranks([p["score"] for p in P]), ranks([p["cost"] for p in P])),
       "verdict": "PASS" if hi <= 0.85 * lo and hi <= 0.95 * rnd else "FAIL"}
if not r.get("run_valid"):
    out["verdict"] = "INVALID"
if "--cutoff" in sys.argv:
    o = [p for p in P if p["score"] < 0.12]
    f = [p for p in P if p["score"] > 0.118652]
    ko, kf = len(o), len(f)
    lof, hif = sum(p["cost"] for p in o) / 100, sum(p["cost"] for p in f) / 100
    rf = kf * sum(p["cost"] for p in P) / 100 / 100
    ok = ko and kf and kf >= 0.9 * ko and hif / kf <= 0.85 * lof / ko and hif <= 0.95 * rf
    out["cutoff"] = {"k_ord": ko, "k_flip": kf, "loss_ord": lof, "loss_flip": hif,
                     "random": rf, "verdict": "PASS" if ok else "FAIL"}
print(json.dumps(out, indent=1))
