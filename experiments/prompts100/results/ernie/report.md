# Models experiment report -- does the flipped rule hold on ernie-parti?

Preregistered in `experiments/models/PREREG.md` before any run; no
threshold, step, k or metric changes after seeing results.

## Configuration

- experiment: models-ernie-parti
- results dir: /cache/results/models-ernie-parti
- model: ernie-parti (baidu/ERNIE-Image-Turbo, ErnieImagePipeline)
- revisions: {"model": {"repo": "baidu/ERNIE-Image-Turbo", "revision": "bc68c81e2a1730a394d5fc9fae70713dee940140"}}
- steps: 8; tested step: 4 (0-based); warmup: 2; F1B0 (Fn=1, Bn=0)
- arm C residual_diff_threshold: 1e-12 (never skips); fixed k: 50 (no threshold dependence)
- guidance: passed {'guidance_scale': 1.0, 'use_pe': False}; pipeline default 4.0
- 1024x1024, batch 1, seeds [0]; samples: 100
- blocks: pipe.transformer.layers (36 blocks), forward_pattern=Pattern_3, check_forward_pattern=False
- versions: {"python": "3.12.10", "torch": "2.8.0+cu128", "diffusers": "0.44.0.dev0", "transformers": "5.27.1", "cache_dit": "1.5.11"}

## Run validity (PREREG invalid-run conditions)

- run_valid: True (LPIPS(C, A) <= 0.001 for every sample; S skipped exactly [4] for every sample; no score missing)

## Verdict

**FAIL**

- k = 50 (fixed), n = 100
- condition 1: high (0.006614) <= 0.85 * low (0.005149): False
- condition 2: high (0.006614) <= 0.95 * random (0.006002): False

## Policy losses (fixed k; loss = sum of cost over skipped / n)

| policy | loss |
|---|---|
| low (k lowest scores) | 0.006058 |
| high (k highest scores, flipped) | 0.006614 |
| random (exact expectation) | 0.006318 |
| mean cost over all samples | 0.012636 |

## Prompt-clustered bootstrap 95% CI of (high - low)

- point: 0.000556, CI: [-0.000507, 0.001811] (2000 replicates, seed 0, 100 prompt clusters, fixed k=50)

## Spearman correlation of score vs cost

- 0.173962

## Scores below 0.12

- 0 of 100 scores fall below 0.12

## Per-sample table

| sample | prompt | seed | score | below 0.12 | C skipped | S skipped | cost | LPIPS(C,A) | low | high |
|---|---|---|---|---|---|---|---|---|---|---|
| u001-s0 | u001 | 0 | 0.20927 | False | [] | [4] | 0.026609 | 0.000000 | True | False |
| u002-s0 | u002 | 0 | 0.20927 | False | [] | [4] | 0.015139 | 0.000000 | True | False |
| u003-s0 | u003 | 0 | 0.214072 | False | [] | [4] | 0.007503 | 0.000000 | True | False |
| u004-s0 | u004 | 0 | 0.212349 | False | [] | [4] | 0.010084 | 0.000000 | True | False |
| u005-s0 | u005 | 0 | 0.223684 | False | [] | [4] | 0.015566 | 0.000000 | False | True |
| u006-s0 | u006 | 0 | 0.217514 | False | [] | [4] | 0.010436 | 0.000000 | False | True |
| u007-s0 | u007 | 0 | 0.21408 | False | [] | [4] | 0.007366 | 0.000000 | True | False |
| u008-s0 | u008 | 0 | 0.220238 | False | [] | [4] | 0.002550 | 0.000000 | False | True |
| u009-s0 | u009 | 0 | 0.223054 | False | [] | [4] | 0.013686 | 0.000000 | False | True |
| u010-s0 | u010 | 0 | 0.218023 | False | [] | [4] | 0.008701 | 0.000000 | False | True |
| u011-s0 | u011 | 0 | 0.213277 | False | [] | [4] | 0.012762 | 0.000000 | True | False |
| u012-s0 | u012 | 0 | 0.214888 | False | [] | [4] | 0.012384 | 0.000000 | True | False |
| u013-s0 | u013 | 0 | 0.22076 | False | [] | [4] | 0.011901 | 0.000000 | False | True |
| u014-s0 | u014 | 0 | 0.216176 | False | [] | [4] | 0.016782 | 0.000000 | True | True |
| u015-s0 | u015 | 0 | 0.215909 | False | [] | [4] | 0.014993 | 0.000000 | True | False |
| u016-s0 | u016 | 0 | 0.237342 | False | [] | [4] | 0.009603 | 0.000000 | False | True |
| u017-s0 | u017 | 0 | 0.21371 | False | [] | [4] | 0.007521 | 0.000000 | True | False |
| u018-s0 | u018 | 0 | 0.210674 | False | [] | [4] | 0.012247 | 0.000000 | True | False |
| u019-s0 | u019 | 0 | 0.213483 | False | [] | [4] | 0.012635 | 0.000000 | True | False |
| u020-s0 | u020 | 0 | 0.213873 | False | [] | [4] | 0.014608 | 0.000000 | True | False |
| u021-s0 | u021 | 0 | 0.220679 | False | [] | [4] | 0.029094 | 0.000000 | False | True |
| u022-s0 | u022 | 0 | 0.208791 | False | [] | [4] | 0.014204 | 0.000000 | True | False |
| u023-s0 | u023 | 0 | 0.219298 | False | [] | [4] | 0.014721 | 0.000000 | False | True |
| u024-s0 | u024 | 0 | 0.212644 | False | [] | [4] | 0.007432 | 0.000000 | True | False |
| u025-s0 | u025 | 0 | 0.211648 | False | [] | [4] | 0.008373 | 0.000000 | True | False |
| u026-s0 | u026 | 0 | 0.218563 | False | [] | [4] | 0.009007 | 0.000000 | False | True |
| u027-s0 | u027 | 0 | 0.221037 | False | [] | [4] | 0.013121 | 0.000000 | False | True |
| u028-s0 | u028 | 0 | 0.208791 | False | [] | [4] | 0.005396 | 0.000000 | True | False |
| u029-s0 | u029 | 0 | 0.216954 | False | [] | [4] | 0.020134 | 0.000000 | False | True |
| u030-s0 | u030 | 0 | 0.207418 | False | [] | [4] | 0.017928 | 0.000000 | True | False |
| u031-s0 | u031 | 0 | 0.218935 | False | [] | [4] | 0.012466 | 0.000000 | False | True |
| u032-s0 | u032 | 0 | 0.217456 | False | [] | [4] | 0.005257 | 0.000000 | False | True |
| u033-s0 | u033 | 0 | 0.216867 | False | [] | [4] | 0.003557 | 0.000000 | False | True |
| u034-s0 | u034 | 0 | 0.202632 | False | [] | [4] | 0.009186 | 0.000000 | True | False |
| u035-s0 | u035 | 0 | 0.215116 | False | [] | [4] | 0.011556 | 0.000000 | True | False |
| u036-s0 | u036 | 0 | 0.237805 | False | [] | [4] | 0.009136 | 0.000000 | False | True |
| u037-s0 | u037 | 0 | 0.215318 | False | [] | [4] | 0.009495 | 0.000000 | True | False |
| u038-s0 | u038 | 0 | 0.223611 | False | [] | [4] | 0.020443 | 0.000000 | False | True |
| u039-s0 | u039 | 0 | 0.217262 | False | [] | [4] | 0.004096 | 0.000000 | False | True |
| u040-s0 | u040 | 0 | 0.221386 | False | [] | [4] | 0.011813 | 0.000000 | False | True |
| u041-s0 | u041 | 0 | 0.218373 | False | [] | [4] | 0.017125 | 0.000000 | False | True |
| u042-s0 | u042 | 0 | 0.211988 | False | [] | [4] | 0.018146 | 0.000000 | True | False |
| u043-s0 | u043 | 0 | 0.210894 | False | [] | [4] | 0.014754 | 0.000000 | True | False |
| u044-s0 | u044 | 0 | 0.206757 | False | [] | [4] | 0.012738 | 0.000000 | True | False |
| u045-s0 | u045 | 0 | 0.219653 | False | [] | [4] | 0.015357 | 0.000000 | False | True |
| u046-s0 | u046 | 0 | 0.229532 | False | [] | [4] | 0.009149 | 0.000000 | False | True |
| u047-s0 | u047 | 0 | 0.22006 | False | [] | [4] | 0.016000 | 0.000000 | False | True |
| u048-s0 | u048 | 0 | 0.211111 | False | [] | [4] | 0.013166 | 0.000000 | True | False |
| u049-s0 | u049 | 0 | 0.220994 | False | [] | [4] | 0.013383 | 0.000000 | False | True |
| u050-s0 | u050 | 0 | 0.216667 | False | [] | [4] | 0.013139 | 0.000000 | False | True |
| u051-s0 | u051 | 0 | 0.228528 | False | [] | [4] | 0.012526 | 0.000000 | False | True |
| u052-s0 | u052 | 0 | 0.214489 | False | [] | [4] | 0.009806 | 0.000000 | True | False |
| u053-s0 | u053 | 0 | 0.226744 | False | [] | [4] | 0.006230 | 0.000000 | False | True |
| u054-s0 | u054 | 0 | 0.217791 | False | [] | [4] | 0.016728 | 0.000000 | False | True |
| u055-s0 | u055 | 0 | 0.217456 | False | [] | [4] | 0.008959 | 0.000000 | False | True |
| u056-s0 | u056 | 0 | 0.209211 | False | [] | [4] | 0.015891 | 0.000000 | True | False |
| u057-s0 | u057 | 0 | 0.218354 | False | [] | [4] | 0.025590 | 0.000000 | False | True |
| u058-s0 | u058 | 0 | 0.216176 | False | [] | [4] | 0.013185 | 0.000000 | False | False |
| u059-s0 | u059 | 0 | 0.215569 | False | [] | [4] | 0.012072 | 0.000000 | True | False |
| u060-s0 | u060 | 0 | 0.212733 | False | [] | [4] | 0.031413 | 0.000000 | True | False |
| u061-s0 | u061 | 0 | 0.22006 | False | [] | [4] | 0.022988 | 0.000000 | False | True |
| u062-s0 | u062 | 0 | 0.226048 | False | [] | [4] | 0.008468 | 0.000000 | False | True |
| u063-s0 | u063 | 0 | 0.204301 | False | [] | [4] | 0.015832 | 0.000000 | True | False |
| u064-s0 | u064 | 0 | 0.218944 | False | [] | [4] | 0.014355 | 0.000000 | False | True |
| u065-s0 | u065 | 0 | 0.215152 | False | [] | [4] | 0.021362 | 0.000000 | True | False |
| u066-s0 | u066 | 0 | 0.210756 | False | [] | [4] | 0.010473 | 0.000000 | True | False |
| u067-s0 | u067 | 0 | 0.219118 | False | [] | [4] | 0.009221 | 0.000000 | False | True |
| u068-s0 | u068 | 0 | 0.213068 | False | [] | [4] | 0.015382 | 0.000000 | True | False |
| u069-s0 | u069 | 0 | 0.217066 | False | [] | [4] | 0.017468 | 0.000000 | False | True |
| u070-s0 | u070 | 0 | 0.2125 | False | [] | [4] | 0.007454 | 0.000000 | True | False |
| u071-s0 | u071 | 0 | 0.214286 | False | [] | [4] | 0.012100 | 0.000000 | True | False |
| u072-s0 | u072 | 0 | 0.208101 | False | [] | [4] | 0.005114 | 0.000000 | True | False |
| u073-s0 | u073 | 0 | 0.21408 | False | [] | [4] | 0.006540 | 0.000000 | True | False |
| u074-s0 | u074 | 0 | 0.209497 | False | [] | [4] | 0.004637 | 0.000000 | True | False |
| u075-s0 | u075 | 0 | 0.219828 | False | [] | [4] | 0.016537 | 0.000000 | False | True |
| u076-s0 | u076 | 0 | 0.216667 | False | [] | [4] | 0.014602 | 0.000000 | False | True |
| u077-s0 | u077 | 0 | 0.226115 | False | [] | [4] | 0.020189 | 0.000000 | False | True |
| u078-s0 | u078 | 0 | 0.225962 | False | [] | [4] | 0.017388 | 0.000000 | False | True |
| u079-s0 | u079 | 0 | 0.214481 | False | [] | [4] | 0.003365 | 0.000000 | True | False |
| u080-s0 | u080 | 0 | 0.208333 | False | [] | [4] | 0.005717 | 0.000000 | True | False |
| u081-s0 | u081 | 0 | 0.217514 | False | [] | [4] | 0.006714 | 0.000000 | False | True |
| u082-s0 | u082 | 0 | 0.206757 | False | [] | [4] | 0.007316 | 0.000000 | True | False |
| u083-s0 | u083 | 0 | 0.211648 | False | [] | [4] | 0.003899 | 0.000000 | True | False |
| u084-s0 | u084 | 0 | 0.21733 | False | [] | [4] | 0.011554 | 0.000000 | False | True |
| u085-s0 | u085 | 0 | 0.215152 | False | [] | [4] | 0.020755 | 0.000000 | True | False |
| u086-s0 | u086 | 0 | 0.214689 | False | [] | [4] | 0.029314 | 0.000000 | True | False |
| u087-s0 | u087 | 0 | 0.217514 | False | [] | [4] | 0.016801 | 0.000000 | False | True |
| u088-s0 | u088 | 0 | 0.212857 | False | [] | [4] | 0.009576 | 0.000000 | True | False |
| u089-s0 | u089 | 0 | 0.219118 | False | [] | [4] | 0.015897 | 0.000000 | False | True |
| u090-s0 | u090 | 0 | 0.211648 | False | [] | [4] | 0.012413 | 0.000000 | True | False |
| u091-s0 | u091 | 0 | 0.2125 | False | [] | [4] | 0.011178 | 0.000000 | True | False |
| u092-s0 | u092 | 0 | 0.235937 | False | [] | [4] | 0.016538 | 0.000000 | False | True |
| u093-s0 | u093 | 0 | 0.215084 | False | [] | [4] | 0.011671 | 0.000000 | True | False |
| u094-s0 | u094 | 0 | 0.22067 | False | [] | [4] | 0.012326 | 0.000000 | False | True |
| u095-s0 | u095 | 0 | 0.210452 | False | [] | [4] | 0.005081 | 0.000000 | True | False |
| u096-s0 | u096 | 0 | 0.22067 | False | [] | [4] | 0.011774 | 0.000000 | False | True |
| u097-s0 | u097 | 0 | 0.224359 | False | [] | [4] | 0.013198 | 0.000000 | False | True |
| u098-s0 | u098 | 0 | 0.224398 | False | [] | [4] | 0.012967 | 0.000000 | False | True |
| u099-s0 | u099 | 0 | 0.219298 | False | [] | [4] | 0.006153 | 0.000000 | False | True |
| u100-s0 | u100 | 0 | 0.209821 | False | [] | [4] | 0.004405 | 0.000000 | True | False |

Licences are restrictive: publish metrics only, no images (PREREG). The PNGs under results dir png/ are run artifacts, not for publication.
