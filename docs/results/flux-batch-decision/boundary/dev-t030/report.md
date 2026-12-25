# Bench analysis report

## Variant `dev` (32 samples)

| metric | value |
| --- | --- |
| primary harm median [95% CI] | -0.004272 [-0.007252, 0.000000] |
| primary harm mean / p90 / max | -0.005840 / 0.002218 / 0.005791 |
| harm per composition (median) | c0=0.000000, c1=0.000000, c2=0.000000 |
| worst pair harm (sample x composition) | 0.017374 at `p05-s0/c2` (p90 0.000000, max 0.017374) |
| worst pair harm, tiled 4x4 (local) | 0.024385 at `p10-s1/c1` |
| actual disagreement (D vs C skipped steps) | 8.9583% (172/1920 eligible row-steps, 96 rows) |
| shadow (in-batch trajectory) disagreement | 3.4375% (66/1920 row-decisions) |
| peer dependence (schedule differs across compositions) | 18 of 32 samples |
| direct drift LPIPS(F,C), changed pairs: median / p90 / max | 0.017078 / 0.056206 / 0.061168 (n=43) |
| direct drift changed pairs >0.01 / >0.05 | 31 / 9 |
| direct drift tiled 4x4, changed pairs: median / p90 / max | 0.027602 / 0.106152 / 0.237530 (n=43) |
| direct drift tiled changed pairs >0.01 / >0.05 | 33 / 17 |
| matched static LPIPS(E,A)-LPIPS(D_c0,A), median signed | -0.015941 (n=32) |
| E vs C median signed dLPIPS | -0.025206 (n=32); mean computed steps E=11.00 D=11.00 |
| secondary excess (D-C-B) median [95% CI] | -0.016341 [-0.028884, -0.007586] |
| replay check max LPIPS(R,C) | 0.000000 (<= 0.005) - PASS |
| gate: shared decision is harmless (primary harm) | continue - median harm LPIPS=-0.004272 (< 0.01) AND actual disagreement=8.9583% (< 0.05) |
| gate: static schedule matches independent decisions | STOP - median signed LPIPS(E,A)-LPIPS(C,A)=-0.025206 (<= 0.01) AND mean computed steps E=11.00 <= D=11.00 |
| shadow-based gate verdict (superseded) | STOP - median harm LPIPS=-0.004272 AND shadow (in-batch trajectory) rate=3.4375% |

