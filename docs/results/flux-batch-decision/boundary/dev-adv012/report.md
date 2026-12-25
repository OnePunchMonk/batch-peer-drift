# Bench analysis report

Allowed-missing arms: B, E, R. Sections needing an absent arm are marked *not evaluated* (never silently dropped).

## Variant `dev` (32 samples)

Absent arms (allowed missing): B, E, R

| metric | value |
| --- | --- |
| primary harm median [95% CI] | 0.000000 [-0.001448, 0.000069] |
| primary harm mean / p90 / max | -0.002678 / 0.000315 / 0.001121 |
| harm per composition (median) | c0=0.000000, c1=0.000000, c2=0.000000 |
| worst pair harm (sample x composition) | 0.001681 at `p05-s1/c0` (p90 0.000615, max 0.001681) |
| worst pair harm, tiled 4x4 (local) | 0.005216 at `p03-s1/c1` |
| actual disagreement (D vs C skipped steps) | 12.1875% (234/1920 eligible row-steps, 96 rows) |
| shadow (in-batch trajectory) disagreement | 3.8542% (74/1920 row-decisions) |
| peer dependence (schedule differs across compositions) | 21 of 32 samples |
| direct drift LPIPS(F,C), changed pairs: median / p90 / max | 0.006108 / 0.020760 / 0.059068 (n=57) |
| direct drift changed pairs >0.01 / >0.05 | 21 / 3 |
| direct drift tiled 4x4, changed pairs: median / p90 / max | 0.012965 / 0.052133 / 0.119783 (n=57) |
| direct drift tiled changed pairs >0.01 / >0.05 | 34 / 8 |
| replay check | *not evaluated* (arm R absent (allowed missing)) |
| gate: shared decision is harmless (primary harm) | continue - median harm LPIPS=0.000000 (< 0.01) AND actual disagreement=12.1875% (< 0.05) |
| gate: static schedule matches independent decisions | not evaluated - not evaluated (arm E or computed-step counts missing) |
| shadow-based gate verdict (superseded) | STOP - median harm LPIPS=0.000000 AND shadow (in-batch trajectory) rate=3.8542% |

