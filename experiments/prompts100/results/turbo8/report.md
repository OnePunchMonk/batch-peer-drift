# Alloc experiment report -- does cache-dit skip step 4 on the wrong images?

Preregistered in `PREREG.md` before any run; no threshold, step or
metric changes after seeing results.

## Configuration

- experiment: parti-turbo8
- results dir: /cache/results/parti-turbo8
- variant: turbo8 (8 steps, guidance 3.5, warmup 2, 1024x1024, batch 1)
- threshold: 0.12; step under test: 4 (0-based)
- seeds: [0]; samples: 100
- revisions: {"model": {"repo": "black-forest-labs/FLUX.1-dev", "revision": "45d95c497444bbaebe766e1528792fc9158c0c3a"}, "lora": {"repo": "alimama-creative/FLUX.1-Turbo-Alpha", "revision": "7b29bf041b413949089d78b826a5c9726e3c8e50", "weight_name": "diffusion_pytorch_model.safetensors", "scale": 1.0}}

## Run validity (sanity)

- passed: True (n=100, C skipped exactly [4]: 62, C skipped nothing: 28)

## Verdict

**PASS**

- k = 62 (allowed 8..92; degenerate: False)
- condition 1: reversed (0.023703) <= 0.85 * ordinary (0.030755): True
- condition 2: reversed (0.023703) <= 0.95 * random (0.028158): True

## Policy losses (mean cost over skipped samples / n)

| policy | loss |
|---|---|
| ordinary (k lowest scores) | 0.036182 |
| reversed (k highest scores) | 0.023703 |
| random (exact expectation) | 0.029640 |
| mean cost over all samples | 0.047806 |

## Prompt-clustered bootstrap 95% CI of (reversed - ordinary)

- point: -0.012479, CI: [-0.017104, -0.008119] (2000 replicates, seed 0, 100 prompt clusters)

## Spearman correlation of score vs cost

- -0.611086

## Per-sample table

| sample | prompt | seed | score | below | C skipped | cost | ordinary | reversed |
|---|---|---|---|---|---|---|---|---|
| u001-s0 | u001 | 0 | 0.116211 | True | [4] | 0.025251 | True | False |
| u002-s0 | u002 | 0 | 0.125 | False | [] | 0.048895 | False | True |
| u003-s0 | u003 | 0 | 0.12793 | False | [] | 0.019840 | False | True |
| u004-s0 | u004 | 0 | 0.126953 | False | [] | 0.030119 | False | True |
| u005-s0 | u005 | 0 | 0.115723 | True | [4] | 0.074977 | True | False |
| u006-s0 | u006 | 0 | 0.119629 | True | [4] | 0.042969 | True | True |
| u007-s0 | u007 | 0 | 0.122559 | False | [] | 0.023925 | False | True |
| u008-s0 | u008 | 0 | 0.136719 | False | [] | 0.008427 | False | True |
| u009-s0 | u009 | 0 | 0.117188 | True | [4] | 0.033751 | True | True |
| u010-s0 | u010 | 0 | 0.120117 | False | [5] | 0.037385 | False | True |
| u011-s0 | u011 | 0 | 0.119629 | True | [4] | 0.019724 | True | True |
| u012-s0 | u012 | 0 | 0.114746 | True | [4] | 0.085877 | True | False |
| u013-s0 | u013 | 0 | 0.116211 | True | [4] | 0.023732 | True | False |
| u014-s0 | u014 | 0 | 0.120605 | False | [] | 0.055585 | False | True |
| u015-s0 | u015 | 0 | 0.119629 | True | [4] | 0.042135 | True | True |
| u016-s0 | u016 | 0 | 0.128906 | False | [] | 0.024859 | False | True |
| u017-s0 | u017 | 0 | 0.119141 | True | [4] | 0.038203 | True | True |
| u018-s0 | u018 | 0 | 0.116699 | True | [4] | 0.034273 | True | False |
| u019-s0 | u019 | 0 | 0.121582 | False | [] | 0.018331 | False | True |
| u020-s0 | u020 | 0 | 0.116211 | True | [4] | 0.078037 | True | False |
| u021-s0 | u021 | 0 | 0.119629 | True | [4] | 0.082959 | True | True |
| u022-s0 | u022 | 0 | 0.118652 | True | [4] | 0.033146 | True | True |
| u023-s0 | u023 | 0 | 0.113281 | True | [4] | 0.090266 | True | False |
| u024-s0 | u024 | 0 | 0.112793 | True | [4] | 0.059192 | True | False |
| u025-s0 | u025 | 0 | 0.115723 | True | [4] | 0.019179 | True | False |
| u026-s0 | u026 | 0 | 0.122559 | False | [] | 0.045287 | False | True |
| u027-s0 | u027 | 0 | 0.115234 | True | [4] | 0.047320 | True | False |
| u028-s0 | u028 | 0 | 0.130859 | False | [] | 0.010095 | False | True |
| u029-s0 | u029 | 0 | 0.111816 | True | [4] | 0.066854 | True | False |
| u030-s0 | u030 | 0 | 0.118164 | True | [4] | 0.049611 | True | True |
| u031-s0 | u031 | 0 | 0.122559 | False | [] | 0.039624 | False | True |
| u032-s0 | u032 | 0 | 0.113281 | True | [4] | 0.075260 | True | False |
| u033-s0 | u033 | 0 | 0.144531 | False | [] | 0.002569 | False | True |
| u034-s0 | u034 | 0 | 0.121094 | False | [5] | 0.015296 | False | True |
| u035-s0 | u035 | 0 | 0.125 | False | [] | 0.055915 | False | True |
| u036-s0 | u036 | 0 | 0.115234 | True | [4] | 0.061397 | True | False |
| u037-s0 | u037 | 0 | 0.122559 | False | [5] | 0.020788 | False | True |
| u038-s0 | u038 | 0 | 0.115234 | True | [4] | 0.089535 | True | False |
| u039-s0 | u039 | 0 | 0.135742 | False | [] | 0.004648 | False | True |
| u040-s0 | u040 | 0 | 0.121094 | False | [] | 0.043057 | False | True |
| u041-s0 | u041 | 0 | 0.121094 | False | [5] | 0.085300 | False | True |
| u042-s0 | u042 | 0 | 0.121094 | False | [5] | 0.076723 | False | True |
| u043-s0 | u043 | 0 | 0.115723 | True | [4] | 0.024262 | True | False |
| u044-s0 | u044 | 0 | 0.112305 | True | [4] | 0.056456 | True | False |
| u045-s0 | u045 | 0 | 0.118164 | True | [4] | 0.043777 | True | True |
| u046-s0 | u046 | 0 | 0.118652 | True | [4] | 0.070232 | True | True |
| u047-s0 | u047 | 0 | 0.12207 | False | [] | 0.038535 | False | True |
| u048-s0 | u048 | 0 | 0.115234 | True | [4] | 0.032606 | True | False |
| u049-s0 | u049 | 0 | 0.11377 | True | [4] | 0.062004 | True | False |
| u050-s0 | u050 | 0 | 0.112305 | True | [4] | 0.113202 | True | False |
| u051-s0 | u051 | 0 | 0.116211 | True | [4] | 0.104365 | True | False |
| u052-s0 | u052 | 0 | 0.114746 | True | [4] | 0.095186 | True | False |
| u053-s0 | u053 | 0 | 0.112793 | True | [4] | 0.065408 | True | False |
| u054-s0 | u054 | 0 | 0.116211 | True | [4] | 0.043136 | True | False |
| u055-s0 | u055 | 0 | 0.126953 | False | [] | 0.017647 | False | True |
| u056-s0 | u056 | 0 | 0.122559 | False | [5] | 0.022890 | False | True |
| u057-s0 | u057 | 0 | 0.115234 | True | [4] | 0.041836 | True | False |
| u058-s0 | u058 | 0 | 0.118164 | True | [4] | 0.052585 | True | True |
| u059-s0 | u059 | 0 | 0.119629 | True | [4] | 0.014924 | True | True |
| u060-s0 | u060 | 0 | 0.117188 | True | [4] | 0.113158 | True | True |
| u061-s0 | u061 | 0 | 0.115723 | True | [4] | 0.062645 | True | False |
| u062-s0 | u062 | 0 | 0.118164 | True | [4] | 0.031889 | True | True |
| u063-s0 | u063 | 0 | 0.114258 | True | [4] | 0.042974 | True | False |
| u064-s0 | u064 | 0 | 0.120605 | False | [] | 0.036499 | False | True |
| u065-s0 | u065 | 0 | 0.116699 | True | [4] | 0.050418 | True | False |
| u066-s0 | u066 | 0 | 0.120605 | False | [5] | 0.027537 | False | True |
| u067-s0 | u067 | 0 | 0.11377 | True | [4] | 0.049699 | True | False |
| u068-s0 | u068 | 0 | 0.119141 | True | [4] | 0.060197 | True | True |
| u069-s0 | u069 | 0 | 0.115234 | True | [4] | 0.051756 | True | False |
| u070-s0 | u070 | 0 | 0.123535 | False | [] | 0.015929 | False | True |
| u071-s0 | u071 | 0 | 0.116699 | True | [4] | 0.076968 | True | False |
| u072-s0 | u072 | 0 | 0.118652 | True | [4] | 0.137452 | True | True |
| u073-s0 | u073 | 0 | 0.122559 | False | [] | 0.010456 | False | True |
| u074-s0 | u074 | 0 | 0.128906 | False | [] | 0.004524 | False | True |
| u075-s0 | u075 | 0 | 0.117188 | True | [4] | 0.045850 | True | True |
| u076-s0 | u076 | 0 | 0.129883 | False | [] | 0.034101 | False | True |
| u077-s0 | u077 | 0 | 0.116699 | True | [4] | 0.122424 | True | False |
| u078-s0 | u078 | 0 | 0.129883 | False | [] | 0.024403 | False | True |
| u079-s0 | u079 | 0 | 0.136719 | False | [] | 0.001290 | False | True |
| u080-s0 | u080 | 0 | 0.126953 | False | [] | 0.030357 | False | True |
| u081-s0 | u081 | 0 | 0.118164 | True | [4] | 0.027063 | True | True |
| u082-s0 | u082 | 0 | 0.120605 | False | [5] | 0.020624 | False | True |
| u083-s0 | u083 | 0 | 0.119629 | True | [4] | 0.017279 | True | True |
| u084-s0 | u084 | 0 | 0.12207 | False | [] | 0.085124 | False | True |
| u085-s0 | u085 | 0 | 0.118164 | True | [4] | 0.081706 | True | True |
| u086-s0 | u086 | 0 | 0.11377 | True | [4] | 0.068903 | True | False |
| u087-s0 | u087 | 0 | 0.115723 | True | [4] | 0.073860 | True | False |
| u088-s0 | u088 | 0 | 0.121094 | False | [5] | 0.027519 | False | True |
| u089-s0 | u089 | 0 | 0.114746 | True | [4] | 0.069772 | True | False |
| u090-s0 | u090 | 0 | 0.118164 | True | [4] | 0.019157 | True | True |
| u091-s0 | u091 | 0 | 0.121094 | False | [5] | 0.026370 | False | True |
| u092-s0 | u092 | 0 | 0.117188 | True | [4] | 0.066120 | True | True |
| u093-s0 | u093 | 0 | 0.116699 | True | [4] | 0.031136 | True | False |
| u094-s0 | u094 | 0 | 0.113281 | True | [4] | 0.075669 | True | False |
| u095-s0 | u095 | 0 | 0.118652 | True | [4] | 0.029694 | True | True |
| u096-s0 | u096 | 0 | 0.114746 | True | [4] | 0.070812 | True | False |
| u097-s0 | u097 | 0 | 0.118652 | True | [4] | 0.054349 | True | True |
| u098-s0 | u098 | 0 | 0.125 | False | [] | 0.060793 | False | True |
| u099-s0 | u099 | 0 | 0.136719 | False | [] | 0.011134 | False | True |
| u100-s0 | u100 | 0 | 0.112305 | True | [4] | 0.093642 | True | False |
