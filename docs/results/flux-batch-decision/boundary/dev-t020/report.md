# Bench analysis report

## Variant `dev` (32 samples)

| metric | value |
| --- | --- |
| primary harm median [95% CI] | -0.008332 [-0.012444, 0.000192] |
| primary harm mean / p90 / max | -0.006856 / 0.005101 / 0.014769 |
| harm per composition (median) | c0=0.000000, c1=0.000000, c2=0.000000 |
| worst pair harm (sample x composition) | 0.015491 at `p09-s0/c1` (p90 0.006711, max 0.015491) |
| worst pair harm, tiled 4x4 (local) | 0.021158 at `p11-s1/c0` |
| actual disagreement (D vs C skipped steps) | 12.6042% (242/1920 eligible row-steps, 96 rows) |
| shadow (in-batch trajectory) disagreement | 3.1771% (61/1920 row-decisions) |
| peer dependence (schedule differs across compositions) | 25 of 32 samples |
| direct drift LPIPS(F,C), changed pairs: median / p90 / max | 0.020574 / 0.053833 / 0.065826 (n=47) |
| direct drift changed pairs >0.01 / >0.05 | 36 / 6 |
| direct drift tiled 4x4, changed pairs: median / p90 / max | 0.040097 / 0.097340 / 0.121100 (n=47) |
| direct drift tiled changed pairs >0.01 / >0.05 | 43 / 13 |
| matched static LPIPS(E,A)-LPIPS(D_c0,A), median signed | 0.021675 (n=32) |
| E vs C median signed dLPIPS | 0.018561 (n=32); mean computed steps E=12.00 D=12.62 |
| secondary excess (D-C-B) median [95% CI] | -0.023566 [-0.028082, -0.007910] |
| replay check max LPIPS(R,C) | 0.000000 (<= 0.005) - PASS |
| gate: shared decision is harmless (primary harm) | continue - median harm LPIPS=-0.008332 (< 0.01) AND actual disagreement=12.6042% (< 0.05) |
| gate: static schedule matches independent decisions | continue - median signed LPIPS(E,A)-LPIPS(C,A)=0.018561 (<= 0.01) AND mean computed steps E=12.00 <= D=12.62 |
| shadow-based gate verdict (superseded) | STOP - median harm LPIPS=-0.008332 AND shadow (in-batch trajectory) rate=3.1771% |

