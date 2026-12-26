# Models experiment report -- does the flipped rule hold on zimage-parti?

Preregistered in `experiments/models/PREREG.md` before any run; no
threshold, step, k or metric changes after seeing results.

## Configuration

- experiment: models-zimage-parti
- results dir: /cache/results/models-zimage-parti
- model: zimage-parti (Tongyi-MAI/Z-Image-Turbo, ZImagePipeline)
- revisions: {"model": {"repo": "Tongyi-MAI/Z-Image-Turbo", "revision": "f332072aa78be7aecdf3ee76d5c247082da564a6"}}
- steps: 8; tested step: 4 (0-based); warmup: 2; F1B0 (Fn=1, Bn=0)
- arm C residual_diff_threshold: 1e-12 (never skips); fixed k: 50 (no threshold dependence)
- guidance: passed {'guidance_scale': 0.0}; pipeline default 5.0
- 1024x1024, batch 1, seeds [0]; samples: 100
- blocks: pipe.transformer.layers (30 blocks), forward_pattern=Pattern_3, check_forward_pattern=False
- versions: {"python": "3.12.10", "torch": "2.8.0+cu128", "diffusers": "0.44.0.dev0", "transformers": "5.27.1", "cache_dit": "1.5.11"}

## Run validity (PREREG invalid-run conditions)

- run_valid: True (LPIPS(C, A) <= 0.001 for every sample; S skipped exactly [4] for every sample; no score missing)

## Verdict

**PASS**

- k = 50 (fixed), n = 100
- condition 1: high (0.012173) <= 0.85 * low (0.017540): True
- condition 2: high (0.012173) <= 0.95 * random (0.015584): True

## Policy losses (fixed k; loss = sum of cost over skipped / n)

| policy | loss |
|---|---|
| low (k lowest scores) | 0.020636 |
| high (k highest scores, flipped) | 0.012173 |
| random (exact expectation) | 0.016404 |
| mean cost over all samples | 0.032809 |

## Prompt-clustered bootstrap 95% CI of (high - low)

- point: -0.008462, CI: [-0.012241, -0.004889] (2000 replicates, seed 0, 100 prompt clusters, fixed k=50)

## Spearman correlation of score vs cost

- -0.618289

## Scores below 0.12

- 0 of 100 scores fall below 0.12

## Per-sample table

| sample | prompt | seed | score | below 0.12 | C skipped | S skipped | cost | LPIPS(C,A) | low | high |
|---|---|---|---|---|---|---|---|---|---|---|
| u001-s0 | u001 | 0 | 0.203008 | False | [] | [4] | 0.040253 | 0.000000 | True | False |
| u002-s0 | u002 | 0 | 0.203125 | False | [] | [4] | 0.049655 | 0.000000 | True | False |
| u003-s0 | u003 | 0 | 0.263554 | False | [] | [4] | 0.016956 | 0.000000 | False | True |
| u004-s0 | u004 | 0 | 0.221154 | False | [] | [4] | 0.020156 | 0.000000 | False | True |
| u005-s0 | u005 | 0 | 0.231788 | False | [] | [4] | 0.024186 | 0.000000 | False | True |
| u006-s0 | u006 | 0 | 0.215074 | False | [] | [4] | 0.027346 | 0.000000 | True | False |
| u007-s0 | u007 | 0 | 0.220126 | False | [] | [4] | 0.005993 | 0.000000 | False | True |
| u008-s0 | u008 | 0 | 0.230645 | False | [] | [4] | 0.011921 | 0.000000 | False | True |
| u009-s0 | u009 | 0 | 0.22007 | False | [] | [4] | 0.020550 | 0.000000 | False | True |
| u010-s0 | u010 | 0 | 0.213504 | False | [] | [4] | 0.034599 | 0.000000 | True | False |
| u011-s0 | u011 | 0 | 0.237931 | False | [] | [4] | 0.036747 | 0.000000 | False | True |
| u012-s0 | u012 | 0 | 0.209586 | False | [] | [4] | 0.039950 | 0.000000 | True | False |
| u013-s0 | u013 | 0 | 0.203704 | False | [] | [4] | 0.025551 | 0.000000 | True | False |
| u014-s0 | u014 | 0 | 0.215741 | False | [] | [4] | 0.048368 | 0.000000 | False | True |
| u015-s0 | u015 | 0 | 0.221507 | False | [] | [4] | 0.033786 | 0.000000 | False | True |
| u016-s0 | u016 | 0 | 0.325893 | False | [] | [4] | 0.003458 | 0.000000 | False | True |
| u017-s0 | u017 | 0 | 0.224138 | False | [] | [4] | 0.010114 | 0.000000 | False | True |
| u018-s0 | u018 | 0 | 0.205426 | False | [] | [4] | 0.042127 | 0.000000 | True | False |
| u019-s0 | u019 | 0 | 0.214286 | False | [] | [4] | 0.028215 | 0.000000 | True | False |
| u020-s0 | u020 | 0 | 0.216146 | False | [] | [4] | 0.028791 | 0.000000 | False | True |
| u021-s0 | u021 | 0 | 0.21661 | False | [] | [4] | 0.039050 | 0.000000 | False | True |
| u022-s0 | u022 | 0 | 0.215485 | False | [] | [4] | 0.032071 | 0.000000 | False | True |
| u023-s0 | u023 | 0 | 0.210478 | False | [] | [4] | 0.010122 | 0.000000 | True | False |
| u024-s0 | u024 | 0 | 0.203014 | False | [] | [4] | 0.018811 | 0.000000 | True | False |
| u025-s0 | u025 | 0 | 0.234277 | False | [] | [4] | 0.014882 | 0.000000 | False | True |
| u026-s0 | u026 | 0 | 0.215409 | False | [] | [4] | 0.018800 | 0.000000 | False | True |
| u027-s0 | u027 | 0 | 0.245098 | False | [] | [4] | 0.016262 | 0.000000 | False | True |
| u028-s0 | u028 | 0 | 0.25838 | False | [] | [4] | 0.021065 | 0.000000 | False | True |
| u029-s0 | u029 | 0 | 0.193097 | False | [] | [4] | 0.055180 | 0.000000 | True | False |
| u030-s0 | u030 | 0 | 0.196168 | False | [] | [4] | 0.027645 | 0.000000 | True | False |
| u031-s0 | u031 | 0 | 0.209184 | False | [] | [4] | 0.018045 | 0.000000 | True | False |
| u032-s0 | u032 | 0 | 0.20056 | False | [] | [4] | 0.046491 | 0.000000 | True | False |
| u033-s0 | u033 | 0 | 0.242647 | False | [] | [4] | 0.016673 | 0.000000 | False | True |
| u034-s0 | u034 | 0 | 0.220951 | False | [] | [4] | 0.022115 | 0.000000 | False | True |
| u035-s0 | u035 | 0 | 0.2 | False | [] | [4] | 0.049046 | 0.000000 | True | False |
| u036-s0 | u036 | 0 | 0.216667 | False | [] | [4] | 0.016992 | 0.000000 | False | True |
| u037-s0 | u037 | 0 | 0.198905 | False | [] | [4] | 0.036363 | 0.000000 | True | False |
| u038-s0 | u038 | 0 | 0.209888 | False | [] | [4] | 0.036326 | 0.000000 | True | False |
| u039-s0 | u039 | 0 | 0.203025 | False | [] | [4] | 0.006766 | 0.000000 | True | False |
| u040-s0 | u040 | 0 | 0.231544 | False | [] | [4] | 0.021203 | 0.000000 | False | True |
| u041-s0 | u041 | 0 | 0.196691 | False | [] | [4] | 0.084228 | 0.000000 | True | False |
| u042-s0 | u042 | 0 | 0.185115 | False | [] | [4] | 0.087823 | 0.000000 | True | False |
| u043-s0 | u043 | 0 | 0.202679 | False | [] | [4] | 0.025214 | 0.000000 | True | False |
| u044-s0 | u044 | 0 | 0.190741 | False | [] | [4] | 0.057165 | 0.000000 | True | False |
| u045-s0 | u045 | 0 | 0.202778 | False | [] | [4] | 0.030016 | 0.000000 | True | False |
| u046-s0 | u046 | 0 | 0.219643 | False | [] | [4] | 0.021193 | 0.000000 | False | True |
| u047-s0 | u047 | 0 | 0.206481 | False | [] | [4] | 0.032917 | 0.000000 | True | False |
| u048-s0 | u048 | 0 | 0.208022 | False | [] | [4] | 0.030102 | 0.000000 | True | False |
| u049-s0 | u049 | 0 | 0.203008 | False | [] | [4] | 0.044857 | 0.000000 | True | False |
| u050-s0 | u050 | 0 | 0.233577 | False | [] | [4] | 0.016209 | 0.000000 | False | True |
| u051-s0 | u051 | 0 | 0.269231 | False | [] | [4] | 0.018494 | 0.000000 | False | True |
| u052-s0 | u052 | 0 | 0.196043 | False | [] | [4] | 0.029904 | 0.000000 | True | False |
| u053-s0 | u053 | 0 | 0.219891 | False | [] | [4] | 0.033814 | 0.000000 | False | True |
| u054-s0 | u054 | 0 | 0.199427 | False | [] | [4] | 0.032995 | 0.000000 | True | False |
| u055-s0 | u055 | 0 | 0.223776 | False | [] | [4] | 0.013792 | 0.000000 | False | True |
| u056-s0 | u056 | 0 | 0.205292 | False | [] | [4] | 0.028220 | 0.000000 | True | False |
| u057-s0 | u057 | 0 | 0.185115 | False | [] | [4] | 0.080657 | 0.000000 | True | False |
| u058-s0 | u058 | 0 | 0.208942 | False | [] | [4] | 0.050315 | 0.000000 | True | False |
| u059-s0 | u059 | 0 | 0.237762 | False | [] | [4] | 0.007849 | 0.000000 | False | True |
| u060-s0 | u060 | 0 | 0.219858 | False | [] | [4] | 0.051007 | 0.000000 | False | True |
| u061-s0 | u061 | 0 | 0.204545 | False | [] | [4] | 0.068263 | 0.000000 | True | False |
| u062-s0 | u062 | 0 | 0.21919 | False | [] | [4] | 0.015410 | 0.000000 | False | True |
| u063-s0 | u063 | 0 | 0.171533 | False | [] | [4] | 0.036003 | 0.000000 | True | False |
| u064-s0 | u064 | 0 | 0.200862 | False | [] | [4] | 0.033915 | 0.000000 | True | False |
| u065-s0 | u065 | 0 | 0.193609 | False | [] | [4] | 0.078939 | 0.000000 | True | False |
| u066-s0 | u066 | 0 | 0.222222 | False | [] | [4] | 0.030168 | 0.000000 | False | True |
| u067-s0 | u067 | 0 | 0.206767 | False | [] | [4] | 0.019980 | 0.000000 | True | False |
| u068-s0 | u068 | 0 | 0.191729 | False | [] | [4] | 0.105304 | 0.000000 | True | False |
| u069-s0 | u069 | 0 | 0.19403 | False | [] | [4] | 0.042120 | 0.000000 | True | False |
| u070-s0 | u070 | 0 | 0.222222 | False | [] | [4] | 0.028610 | 0.000000 | False | True |
| u071-s0 | u071 | 0 | 0.220803 | False | [] | [4] | 0.040901 | 0.000000 | False | True |
| u072-s0 | u072 | 0 | 0.20438 | False | [] | [4] | 0.029426 | 0.000000 | True | False |
| u073-s0 | u073 | 0 | 0.229167 | False | [] | [4] | 0.023323 | 0.000000 | False | True |
| u074-s0 | u074 | 0 | 0.238782 | False | [] | [4] | 0.006433 | 0.000000 | False | True |
| u075-s0 | u075 | 0 | 0.2 | False | [] | [4] | 0.039833 | 0.000000 | True | False |
| u076-s0 | u076 | 0 | 0.208333 | False | [] | [4] | 0.052312 | 0.000000 | True | False |
| u077-s0 | u077 | 0 | 0.239286 | False | [] | [4] | 0.082292 | 0.000000 | False | True |
| u078-s0 | u078 | 0 | 0.254967 | False | [] | [4] | 0.019578 | 0.000000 | False | True |
| u079-s0 | u079 | 0 | 0.285311 | False | [] | [4] | 0.003251 | 0.000000 | False | True |
| u080-s0 | u080 | 0 | 0.214041 | False | [] | [4] | 0.011954 | 0.000000 | True | False |
| u081-s0 | u081 | 0 | 0.227273 | False | [] | [4] | 0.014577 | 0.000000 | False | True |
| u082-s0 | u082 | 0 | 0.216379 | False | [] | [4] | 0.019015 | 0.000000 | False | True |
| u083-s0 | u083 | 0 | 0.217882 | False | [] | [4] | 0.022286 | 0.000000 | False | True |
| u084-s0 | u084 | 0 | 0.211607 | False | [] | [4] | 0.022327 | 0.000000 | True | False |
| u085-s0 | u085 | 0 | 0.203598 | False | [] | [4] | 0.038026 | 0.000000 | True | False |
| u086-s0 | u086 | 0 | 0.198473 | False | [] | [4] | 0.071586 | 0.000000 | True | False |
| u087-s0 | u087 | 0 | 0.192096 | False | [] | [4] | 0.045656 | 0.000000 | True | False |
| u088-s0 | u088 | 0 | 0.212591 | False | [] | [4] | 0.029426 | 0.000000 | True | False |
| u089-s0 | u089 | 0 | 0.205827 | False | [] | [4] | 0.046476 | 0.000000 | True | False |
| u090-s0 | u090 | 0 | 0.218085 | False | [] | [4] | 0.024520 | 0.000000 | False | True |
| u091-s0 | u091 | 0 | 0.232759 | False | [] | [4] | 0.014225 | 0.000000 | False | True |
| u092-s0 | u092 | 0 | 0.204545 | False | [] | [4] | 0.046581 | 0.000000 | True | False |
| u093-s0 | u093 | 0 | 0.222321 | False | [] | [4] | 0.023023 | 0.000000 | False | True |
| u094-s0 | u094 | 0 | 0.219216 | False | [] | [4] | 0.047419 | 0.000000 | False | True |
| u095-s0 | u095 | 0 | 0.240798 | False | [] | [4] | 0.018826 | 0.000000 | False | True |
| u096-s0 | u096 | 0 | 0.22037 | False | [] | [4] | 0.065932 | 0.000000 | False | True |
| u097-s0 | u097 | 0 | 0.261236 | False | [] | [4] | 0.008547 | 0.000000 | False | True |
| u098-s0 | u098 | 0 | 0.223958 | False | [] | [4] | 0.042240 | 0.000000 | False | True |
| u099-s0 | u099 | 0 | 0.233333 | False | [] | [4] | 0.024240 | 0.000000 | False | True |
| u100-s0 | u100 | 0 | 0.20056 | False | [] | [4] | 0.038531 | 0.000000 | True | False |

Licences are restrictive: publish metrics only, no images (PREREG). The PNGs under results dir png/ are run artifacts, not for publication.
