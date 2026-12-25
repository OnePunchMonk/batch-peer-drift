"""Test 2 verdict per PREREG.md. Usage: analyze.py <results dir>"""
import json, os, sys
import numpy as np, torch, lpips
from PIL import Image

base = sys.argv[1]
R = [json.loads(l) for l in open(os.path.join(base, "manifest.jsonl"))]
A = {r["sample_id"]: r for r in R if r["arm"] == "A"}
C = {r["sample_id"]: r for r in R if r["arm"] == "C"}
assert len(A) == len(C) == 100 and set(A) == set(C), (len(A), len(C))
assert len(R) == 200, len(R)
net = lpips.LPIPS(net="alex", verbose=False)
load = lambda r: torch.from_numpy(np.asarray(Image.open(os.path.join(base, r["image"])).convert("RGB"), dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
with torch.no_grad():
    v = np.array([net(load(C[s]), load(A[s])).item() for s in sorted(A)])
speed = np.median([r["wall_time_sec"] for r in A.values()]) / np.median([r["wall_time_sec"] for r in C.values()])
n = int((v > 0.15).sum())
out = dict(n=len(v), above_015=n, mean=float(v.mean()), p90=float(np.quantile(v, .9)), max=float(v.max()),
           speedup=float(speed), mean_skipped=float(np.mean([len(r["skipped_steps"]) for r in C.values()])),
           gpu=sorted({r["gpu_name"] for r in R}), passed=bool(n <= 4 and speed >= 1.35))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "report.json"), "w"), indent=1)
