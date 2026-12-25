# Bench analysis report

Allowed-missing arms: B. Sections needing an absent arm are marked *not evaluated* (never silently dropped).

## Variant `turbo8` (32 samples)

Absent arms (allowed missing): B

| metric | value |
| --- | --- |
| primary harm median [95% CI] | 0.000000 [-0.011446, 0.000261] |
| primary harm mean / p90 / max | -0.006920 / 0.015283 / 0.021152 |
| harm per composition (median) | c0=0.000000, c1=0.000000, c2=0.000000 |
| worst pair harm (sample x composition) | 0.057826 at `p10-s0/c2` (p90 0.007565, max 0.057826) |
| worst pair harm, tiled 4x4 (local) | 0.143156 at `p10-s0/c2` |
| actual disagreement (D vs C skipped steps) | 6.2500% (36/576 eligible row-steps, 96 rows) |
| shadow (in-batch trajectory) disagreement | 7.6389% (44/576 row-decisions) |
| peer dependence (schedule differs across compositions) | 20 of 32 samples |
| direct drift LPIPS(F,C), changed pairs: median / p90 / max | 0.036601 / 0.082484 / 0.101173 (n=32) |
| direct drift changed pairs >0.01 / >0.05 | 27 / 12 |
| direct drift tiled 4x4, changed pairs: median / p90 / max | 0.086435 / 0.151324 / 0.220393 (n=32) |
| direct drift tiled changed pairs >0.01 / >0.05 | 29 / 23 |
| matched static LPIPS(E,A)-LPIPS(D_c0,A), median signed | 0.000000 (n=32) |
| E vs C median signed dLPIPS | 0.004974 (n=32); mean computed steps E=7.00 D=7.33 |
| replay check max LPIPS(R,C) | 0.000000 (<= 0.005) - PASS |
| gate: shared decision is harmless (primary harm) | continue - median harm LPIPS=0.000000 (< 0.01) AND actual disagreement=6.2500% (< 0.05) |
| gate: static schedule matches independent decisions | STOP - median signed LPIPS(E,A)-LPIPS(C,A)=0.004974 (<= 0.01) AND mean computed steps E=7.00 <= D=7.33 |
| shadow-based gate verdict (superseded) | continue - median harm LPIPS=0.000000 AND shadow (in-batch trajectory) rate=7.6389% |

