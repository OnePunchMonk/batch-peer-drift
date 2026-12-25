# Bench analysis report

## Variant `dev` (32 samples)

| metric | value |
| --- | --- |
| primary harm median [95% CI] | 0.000000 [-0.001222, 0.000024] |
| primary harm mean / p90 / max | -0.002695 / 0.000533 / 0.001121 |
| harm per composition (median) | c0=0.000000, c1=0.000000, c2=0.000000 |
| worst pair harm (sample x composition) | 0.001681 at `p05-s1/c0` (p90 0.000615, max 0.001681) |
| worst pair harm, tiled 4x4 (local) | 0.005216 at `p03-s1/c0` |
| actual disagreement (D vs C skipped steps) | 11.5625% (222/1920 eligible row-steps, 96 rows) |
| shadow (in-batch trajectory) disagreement | 3.7500% (72/1920 row-decisions) |
| peer dependence (schedule differs across compositions) | 17 of 32 samples |
| direct drift LPIPS(F,C), changed pairs: median / p90 / max | 0.006108 / 0.021449 / 0.059068 (n=53) |
| direct drift changed pairs >0.01 / >0.05 | 21 / 3 |
| direct drift tiled 4x4, changed pairs: median / p90 / max | 0.014977 / 0.050549 / 0.119783 (n=53) |
| direct drift tiled changed pairs >0.01 / >0.05 | 33 / 6 |
| matched static LPIPS(E,A)-LPIPS(D_c0,A), median signed | -0.009224 (n=32) |
| E vs C median signed dLPIPS | -0.007001 (n=32); mean computed steps E=16.00 D=16.00 |
| secondary excess (D-C-B) median [95% CI] | -0.010814 [-0.020419, -0.006097] |
| replay check max LPIPS(R,C) | 0.000000 (<= 0.005) - PASS |
| gate: shared decision is harmless (primary harm) | continue - median harm LPIPS=0.000000 (< 0.01) AND actual disagreement=11.5625% (< 0.05) |
| gate: static schedule matches independent decisions | STOP - median signed LPIPS(E,A)-LPIPS(C,A)=-0.007001 (<= 0.01) AND mean computed steps E=16.00 <= D=16.00 |
| shadow-based gate verdict (superseded) | STOP - median harm LPIPS=0.000000 AND shadow (in-batch trajectory) rate=3.7500% |

