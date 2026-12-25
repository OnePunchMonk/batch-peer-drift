"""Test 5 verdict per PREREG.md. Usage: analyze.py <cutoff report.json>"""
import json
import sys

CUT = 0.118652
r = json.load(open(sys.argv[1]))
P = r["per_sample"]
n = len(P)
mean_cost = sum(p["cost"] for p in P) / n
ordinary = [p for p in P if p["score"] < 0.12]
flipped = [p for p in P if p["score"] > CUT]
ko, kf = len(ordinary), len(flipped)
lo = sum(p["cost"] for p in ordinary) / n
lf = sum(p["cost"] for p in flipped) / n
checks = [kf >= 0.9 * ko, lf / kf <= 0.85 * lo / ko, lf <= 0.95 * kf * mean_cost / n]
print(json.dumps({"n": n, "k_ord": ko, "k_flip": kf, "loss_ord": lo, "loss_flip": lf,
                  "random_at_k_flip": kf * mean_cost / n,
                  "verdict": "PASS" if all(checks) else "FAIL"}, indent=1))
