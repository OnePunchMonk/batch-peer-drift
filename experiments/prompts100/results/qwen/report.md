# Models experiment report -- does the flipped rule hold on qwen-parti?

Preregistered in `experiments/models/PREREG.md` before any run; no
threshold, step, k or metric changes after seeing results.

## Configuration

- experiment: models-qwen-parti
- results dir: /cache/results/models-qwen-parti
- model: qwen-parti (Qwen/Qwen-Image-2512, QwenImagePipeline)
- revisions: {"model": {"repo": "Qwen/Qwen-Image-2512", "revision": "25468b98e3276ca6700de15c6628e51b7de54a26"}}
- steps: 8; tested step: 4 (0-based); warmup: 2; F1B0 (Fn=1, Bn=0)
- arm C residual_diff_threshold: 1e-12 (never skips); fixed k: 50 (no threshold dependence)
- guidance: passed {'true_cfg_scale': 1.0}; pipeline default None
- 1024x1024, batch 1, seeds [0]; samples: 100
- blocks: pipe.transformer.transformer_blocks (60 blocks), forward_pattern=Pattern_1, check_forward_pattern=False
- versions: {"python": "3.12.10", "torch": "2.8.0+cu128", "diffusers": "0.44.0.dev0", "transformers": "5.27.1", "cache_dit": "1.5.11"}

## Run validity (PREREG invalid-run conditions)

- run_valid: True (LPIPS(C, A) <= 0.001 for every sample; S skipped exactly [4] for every sample; no score missing)

## Verdict

**FAIL**

- k = 50 (fixed), n = 100
- condition 1: high (0.026270) <= 0.85 * low (0.026035): False
- condition 2: high (0.026270) <= 0.95 * random (0.027027): True

## Policy losses (fixed k; loss = sum of cost over skipped / n)

| policy | loss |
|---|---|
| low (k lowest scores) | 0.030629 |
| high (k highest scores, flipped) | 0.026270 |
| random (exact expectation) | 0.028450 |
| mean cost over all samples | 0.056899 |

## Prompt-clustered bootstrap 95% CI of (high - low)

- point: -0.004359, CI: [-0.011267, 0.000840] (2000 replicates, seed 0, 100 prompt clusters, fixed k=50)

## Spearman correlation of score vs cost

- -0.223069

## Scores below 0.12

- 0 of 100 scores fall below 0.12

## Per-sample table

| sample | prompt | seed | score | below 0.12 | C skipped | S skipped | cost | LPIPS(C,A) | low | high |
|---|---|---|---|---|---|---|---|---|---|---|
| u001-s0 | u001 | 0 | 0.273284 | False | [] | [4] | 0.045147 | 0.000000 | False | True |
| u002-s0 | u002 | 0 | 0.277228 | False | [] | [4] | 0.099410 | 0.000000 | False | True |
| u003-s0 | u003 | 0 | 0.275862 | False | [] | [4] | 0.030123 | 0.000000 | False | True |
| u004-s0 | u004 | 0 | 0.305838 | False | [] | [4] | 0.060691 | 0.000000 | False | True |
| u005-s0 | u005 | 0 | 0.27561 | False | [] | [4] | 0.022203 | 0.000000 | False | True |
| u006-s0 | u006 | 0 | 0.267157 | False | [] | [4] | 0.046294 | 0.000000 | True | False |
| u007-s0 | u007 | 0 | 0.289801 | False | [] | [4] | 0.023075 | 0.000000 | False | True |
| u008-s0 | u008 | 0 | 0.267241 | False | [] | [4] | 0.039664 | 0.000000 | True | False |
| u009-s0 | u009 | 0 | 0.264706 | False | [] | [4] | 0.051974 | 0.000000 | True | False |
| u010-s0 | u010 | 0 | 0.27104 | False | [] | [4] | 0.059705 | 0.000000 | False | True |
| u011-s0 | u011 | 0 | 0.272277 | False | [] | [4] | 0.065889 | 0.000000 | False | True |
| u012-s0 | u012 | 0 | 0.258578 | False | [] | [4] | 0.060898 | 0.000000 | True | False |
| u013-s0 | u013 | 0 | 0.27104 | False | [] | [4] | 0.048966 | 0.000000 | False | True |
| u014-s0 | u014 | 0 | 0.268382 | False | [] | [4] | 0.077138 | 0.000000 | True | False |
| u015-s0 | u015 | 0 | 0.270833 | False | [] | [4] | 0.082031 | 0.000000 | False | True |
| u016-s0 | u016 | 0 | 0.269036 | False | [] | [4] | 0.071100 | 0.000000 | True | False |
| u017-s0 | u017 | 0 | 0.268657 | False | [] | [4] | 0.015141 | 0.000000 | True | False |
| u018-s0 | u018 | 0 | 0.258621 | False | [] | [4] | 0.067876 | 0.000000 | True | False |
| u019-s0 | u019 | 0 | 0.262376 | False | [] | [4] | 0.034430 | 0.000000 | True | False |
| u020-s0 | u020 | 0 | 0.267241 | False | [] | [4] | 0.045696 | 0.000000 | True | False |
| u021-s0 | u021 | 0 | 0.269512 | False | [] | [4] | 0.062943 | 0.000000 | True | False |
| u022-s0 | u022 | 0 | 0.266169 | False | [] | [4] | 0.058105 | 0.000000 | True | False |
| u023-s0 | u023 | 0 | 0.270936 | False | [] | [4] | 0.038192 | 0.000000 | False | True |
| u024-s0 | u024 | 0 | 0.267157 | False | [] | [4] | 0.038368 | 0.000000 | True | False |
| u025-s0 | u025 | 0 | 0.272277 | False | [] | [4] | 0.046612 | 0.000000 | False | True |
| u026-s0 | u026 | 0 | 0.269608 | False | [] | [4] | 0.024868 | 0.000000 | True | False |
| u027-s0 | u027 | 0 | 0.293532 | False | [] | [4] | 0.036695 | 0.000000 | False | True |
| u028-s0 | u028 | 0 | 0.268473 | False | [] | [4] | 0.025054 | 0.000000 | True | False |
| u029-s0 | u029 | 0 | 0.2699 | False | [] | [4] | 0.080973 | 0.000000 | False | True |
| u030-s0 | u030 | 0 | 0.267241 | False | [] | [4] | 0.084155 | 0.000000 | True | False |
| u031-s0 | u031 | 0 | 0.269512 | False | [] | [4] | 0.060715 | 0.000000 | True | False |
| u032-s0 | u032 | 0 | 0.272277 | False | [] | [4] | 0.048246 | 0.000000 | False | True |
| u033-s0 | u033 | 0 | 0.326633 | False | [] | [4] | 0.001394 | 0.000000 | False | True |
| u034-s0 | u034 | 0 | 0.265931 | False | [] | [4] | 0.043580 | 0.000000 | True | False |
| u035-s0 | u035 | 0 | 0.280637 | False | [] | [4] | 0.019559 | 0.000000 | False | True |
| u036-s0 | u036 | 0 | 0.265931 | False | [] | [4] | 0.054450 | 0.000000 | True | False |
| u037-s0 | u037 | 0 | 0.266089 | False | [] | [4] | 0.064046 | 0.000000 | True | False |
| u038-s0 | u038 | 0 | 0.267073 | False | [] | [4] | 0.084839 | 0.000000 | True | False |
| u039-s0 | u039 | 0 | 0.290842 | False | [] | [4] | 0.073230 | 0.000000 | False | True |
| u040-s0 | u040 | 0 | 0.270732 | False | [] | [4] | 0.026593 | 0.000000 | False | True |
| u041-s0 | u041 | 0 | 0.270732 | False | [] | [4] | 0.078951 | 0.000000 | False | True |
| u042-s0 | u042 | 0 | 0.28375 | False | [] | [4] | 0.081109 | 0.000000 | False | True |
| u043-s0 | u043 | 0 | 0.268657 | False | [] | [4] | 0.081251 | 0.000000 | True | False |
| u044-s0 | u044 | 0 | 0.264778 | False | [] | [4] | 0.100720 | 0.000000 | True | False |
| u045-s0 | u045 | 0 | 0.265931 | False | [] | [4] | 0.058605 | 0.000000 | True | False |
| u046-s0 | u046 | 0 | 0.27104 | False | [] | [4] | 0.048993 | 0.000000 | False | True |
| u047-s0 | u047 | 0 | 0.269512 | False | [] | [4] | 0.035452 | 0.000000 | True | False |
| u048-s0 | u048 | 0 | 0.267327 | False | [] | [4] | 0.066831 | 0.000000 | True | False |
| u049-s0 | u049 | 0 | 0.272388 | False | [] | [4] | 0.052846 | 0.000000 | False | True |
| u050-s0 | u050 | 0 | 0.277094 | False | [] | [4] | 0.121608 | 0.000000 | False | True |
| u051-s0 | u051 | 0 | 0.278465 | False | [] | [4] | 0.036483 | 0.000000 | False | True |
| u052-s0 | u052 | 0 | 0.272277 | False | [] | [4] | 0.037344 | 0.000000 | False | True |
| u053-s0 | u053 | 0 | 0.274752 | False | [] | [4] | 0.086089 | 0.000000 | False | True |
| u054-s0 | u054 | 0 | 0.270936 | False | [] | [4] | 0.044873 | 0.000000 | False | True |
| u055-s0 | u055 | 0 | 0.26375 | False | [] | [4] | 0.093644 | 0.000000 | True | False |
| u056-s0 | u056 | 0 | 0.264851 | False | [] | [4] | 0.121329 | 0.000000 | True | False |
| u057-s0 | u057 | 0 | 0.274752 | False | [] | [4] | 0.074526 | 0.000000 | False | True |
| u058-s0 | u058 | 0 | 0.267327 | False | [] | [4] | 0.129919 | 0.000000 | True | False |
| u059-s0 | u059 | 0 | 0.263547 | False | [] | [4] | 0.026362 | 0.000000 | True | False |
| u060-s0 | u060 | 0 | 0.273399 | False | [] | [4] | 0.075842 | 0.000000 | False | True |
| u061-s0 | u061 | 0 | 0.295226 | False | [] | [4] | 0.090638 | 0.000000 | False | True |
| u062-s0 | u062 | 0 | 0.272059 | False | [] | [4] | 0.034081 | 0.000000 | False | True |
| u063-s0 | u063 | 0 | 0.252475 | False | [] | [4] | 0.165704 | 0.000000 | True | False |
| u064-s0 | u064 | 0 | 0.270936 | False | [] | [4] | 0.046117 | 0.000000 | False | True |
| u065-s0 | u065 | 0 | 0.261194 | False | [] | [4] | 0.073885 | 0.000000 | True | False |
| u066-s0 | u066 | 0 | 0.262195 | False | [] | [4] | 0.031390 | 0.000000 | True | False |
| u067-s0 | u067 | 0 | 0.268382 | False | [] | [4] | 0.041725 | 0.000000 | True | False |
| u068-s0 | u068 | 0 | 0.264925 | False | [] | [4] | 0.121476 | 0.000000 | True | False |
| u069-s0 | u069 | 0 | 0.261029 | False | [] | [4] | 0.050775 | 0.000000 | True | False |
| u070-s0 | u070 | 0 | 0.272167 | False | [] | [4] | 0.051492 | 0.000000 | False | True |
| u071-s0 | u071 | 0 | 0.26348 | False | [] | [4] | 0.060937 | 0.000000 | True | False |
| u072-s0 | u072 | 0 | 0.27599 | False | [] | [4] | 0.026487 | 0.000000 | False | True |
| u073-s0 | u073 | 0 | 0.274631 | False | [] | [4] | 0.022972 | 0.000000 | False | True |
| u074-s0 | u074 | 0 | 0.272277 | False | [] | [4] | 0.025078 | 0.000000 | False | True |
| u075-s0 | u075 | 0 | 0.2825 | False | [] | [4] | 0.039799 | 0.000000 | False | True |
| u076-s0 | u076 | 0 | 0.277228 | False | [] | [4] | 0.051643 | 0.000000 | False | True |
| u077-s0 | u077 | 0 | 0.283416 | False | [] | [4] | 0.151026 | 0.000000 | False | True |
| u078-s0 | u078 | 0 | 0.26601 | False | [] | [4] | 0.027241 | 0.000000 | True | False |
| u079-s0 | u079 | 0 | 0.292079 | False | [] | [4] | 0.023671 | 0.000000 | False | True |
| u080-s0 | u080 | 0 | 0.277363 | False | [] | [4] | 0.068188 | 0.000000 | False | True |
| u081-s0 | u081 | 0 | 0.264634 | False | [] | [4] | 0.099005 | 0.000000 | True | False |
| u082-s0 | u082 | 0 | 0.258578 | False | [] | [4] | 0.027662 | 0.000000 | True | False |
| u083-s0 | u083 | 0 | 0.259804 | False | [] | [4] | 0.033329 | 0.000000 | True | False |
| u084-s0 | u084 | 0 | 0.272277 | False | [] | [4] | 0.026607 | 0.000000 | False | True |
| u085-s0 | u085 | 0 | 0.265931 | False | [] | [4] | 0.040290 | 0.000000 | True | False |
| u086-s0 | u086 | 0 | 0.269704 | False | [] | [4] | 0.095374 | 0.000000 | False | True |
| u087-s0 | u087 | 0 | 0.263614 | False | [] | [4] | 0.050003 | 0.000000 | True | False |
| u088-s0 | u088 | 0 | 0.265931 | False | [] | [4] | 0.091689 | 0.000000 | True | False |
| u089-s0 | u089 | 0 | 0.27451 | False | [] | [4] | 0.023443 | 0.000000 | False | True |
| u090-s0 | u090 | 0 | 0.262195 | False | [] | [4] | 0.058680 | 0.000000 | True | False |
| u091-s0 | u091 | 0 | 0.268382 | False | [] | [4] | 0.035395 | 0.000000 | True | False |
| u092-s0 | u092 | 0 | 0.268473 | False | [] | [4] | 0.045307 | 0.000000 | True | False |
| u093-s0 | u093 | 0 | 0.26348 | False | [] | [4] | 0.054640 | 0.000000 | True | False |
| u094-s0 | u094 | 0 | 0.273399 | False | [] | [4] | 0.052829 | 0.000000 | False | True |
| u095-s0 | u095 | 0 | 0.27599 | False | [] | [4] | 0.032166 | 0.000000 | False | True |
| u096-s0 | u096 | 0 | 0.262136 | False | [] | [4] | 0.102557 | 0.000000 | True | False |
| u097-s0 | u097 | 0 | 0.278325 | False | [] | [4] | 0.027499 | 0.000000 | False | True |
| u098-s0 | u098 | 0 | 0.272059 | False | [] | [4] | 0.086142 | 0.000000 | False | True |
| u099-s0 | u099 | 0 | 0.269512 | False | [] | [4] | 0.025748 | 0.000000 | True | False |
| u100-s0 | u100 | 0 | 0.287313 | False | [] | [4] | 0.004385 | 0.000000 | False | True |

Licences are restrictive: publish metrics only, no images (PREREG). The PNGs under results dir png/ are run artifacts, not for publication.
