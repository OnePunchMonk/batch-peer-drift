"""Primary tests of PREREG.md (stdlib only).

  python3 analyze.py results/<setup>/samples.jsonl [...]
"""
import json
import random
import sys

N_BOOT = 2000


def ranks(v):
    order = sorted(v)
    first = {}
    for i, x in enumerate(order):
        first.setdefault(x, [i, i])[1] = i
    return [sum(first[x]) / 2 for x in v]


def spearman(a, b):
    a, b = ranks(a), ranks(b)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** .5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / den if den else 0.0


def interval(stat, rows):
    rng = random.Random(0)
    values = sorted(stat(rng.choices(rows, k=len(rows))) for _ in range(N_BOOT))
    return [values[int(.025 * N_BOOT)], values[int(.975 * N_BOOT) - 1]]


def gain(pairs):
    """1 - loss(skip highest half) / loss(skip lowest half)."""
    k = len(pairs) // 2
    ordered = sorted(pairs, key=lambda t: t[0])
    low = sum(c for _, c in ordered[:k])
    high = sum(c for _, c in ordered[-k:])
    return 1 - high / low if low else 0.0


def score(row, step, block="block0", segment="all"):
    num, den = row["probe"][block][segment][str(step)]
    return num / den


def position(rows, p):
    pairs = [(score(r, p), r["reuse"][p]["lpips"]) for r in rows]
    rho = spearman(*map(list, zip(*pairs)))
    ci = interval(lambda s: spearman(*map(list, zip(*s))), pairs)
    diff = [r["drop"][p]["lpips"] - r["reuse"][p]["lpips"] for r in rows]
    mean = lambda v: sum(v) / len(v)
    return {
        "rho": rho, "rho_ci": ci,
        "verdict": "inverted" if ci[1] < 0 else "as_assumed" if ci[0] > 0
        else "inconclusive",
        "gain": gain(pairs),
        "reuse_lpips": mean([c for _, c in pairs]),
        "drop_lpips": mean([r["drop"][p]["lpips"] for r in rows]),
        "drop_minus_reuse_ci": interval(mean, diff),
    }


def exploratory(rows, p):
    """Spearman of other signals against the same cost. Hypotheses only."""
    cost = [r["reuse"][p]["lpips"] for r in rows]
    out = {}
    first = rows[0]["probe"]
    for block, segments in first.items():
        for segment in segments:
            for step, tag in ((int(p), "p"), (int(p) - 1, "p-1")):
                try:
                    v = [score(r, step, block, segment) for r in rows]
                except KeyError:
                    continue
                out[f"{block}/{segment}/{tag}"] = spearman(v, cost)
    for i, name in enumerate(("numerator", "denominator")):
        out[name] = spearman(
            [r["probe"]["block0"]["all"][str(p)][i] for r in rows], cost)
    return out


def main(path):
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.endswith("\n")]
    worst = max(r["check_C"]["lpips"] for r in rows)
    result = {"setup": rows[0]["setup"], "n": len(rows), "max_check_C": worst,
              "valid": worst <= 0.001, "positions": {}, "exploratory": {}}
    for p in sorted(rows[0]["reuse"], key=int):
        result["positions"][p] = position(rows, p)
        result["exploratory"][p] = exploratory(rows, p)
    with open(path.replace("samples.jsonl", "analysis.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(f"== {result['setup']} n={result['n']} valid={result['valid']}")
    for p, r in result["positions"].items():
        print(f"  p={p:>2} rho={r['rho']:+.2f} [{r['rho_ci'][0]:+.2f},"
              f"{r['rho_ci'][1]:+.2f}] {r['verdict']:<12} gain={r['gain']:+.0%} "
              f"reuse={r['reuse_lpips']:.4f} drop={r['drop_lpips']:.4f}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(arg)
