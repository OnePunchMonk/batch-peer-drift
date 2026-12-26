"""Test of MULTI.md (stdlib only): python3 analyze_multi.py <samples.jsonl> ..."""
import json
import sys

from analyze import interval

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path) if l.endswith("\n")]
    worst = max(r["check_C"]["lpips"] for r in rows)
    print(f"== {rows[0]['setup']} n={len(rows)} valid={worst <= 0.001}")
    mean = lambda v: sum(v) / len(v)
    for name in rows[0]["reuse"]:
        arms = {a: [r[a][name]["lpips"] for r in rows] for a in ("reuse", "drop", "fewer")}
        cis = {a: interval(mean, [c - o for c, o in zip(arms["reuse"], arms[a])])
               for a in ("drop", "fewer")}
        verdict = ("cache helps" if all(ci[1] < 0 for ci in cis.values())
                   else "cache worse" if any(ci[0] > 0 for ci in cis.values())
                   else "no clear difference")
        extra = " ".join(
            f"{m}=" + "/".join(f"{mean([r[a][name][m] for r in rows]):.3f}"
                               for a in ("reuse", "drop", "fewer"))
            for m in ("lpips", "psnr", "ssim"))
        ci_text = " ".join(f"ci-{a}=[{c[0]:+.4f},{c[1]:+.4f}]" for a, c in cis.items())
        print(f"  {name:8} {verdict:20} cache/drop/fewer {extra} {ci_text}")
