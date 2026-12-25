# Models experiment report -- does the flipped rule hold on zimage?

Preregistered in `experiments/models/PREREG.md` before any run; no
threshold, step, k or metric changes after seeing results.

## Configuration

- experiment: models-zimage
- results dir: /cache/results/models-zimage
- model: zimage (Tongyi-MAI/Z-Image-Turbo, ZImagePipeline)
- revisions: {"model": {"repo": "Tongyi-MAI/Z-Image-Turbo", "revision": "f332072aa78be7aecdf3ee76d5c247082da564a6"}}
- steps: 8; tested step: 4 (0-based); warmup: 2; F1B0 (Fn=1, Bn=0)
- arm C residual_diff_threshold: 1e-12 (never skips); fixed k: 32 (no threshold dependence)
- guidance: passed {'guidance_scale': 0.0}; pipeline default 5.0
- 1024x1024, batch 1, seeds [0, 1]; samples: 64
- blocks: pipe.transformer.layers (30 blocks), forward_pattern=Pattern_3, check_forward_pattern=False
- versions: {"python": "3.12.10", "torch": "2.8.0+cu128", "diffusers": "0.44.0.dev0", "transformers": "5.27.1", "cache_dit": "1.5.11"}

## Run validity (PREREG invalid-run conditions)

- run_valid: True (LPIPS(C, A) <= 0.001 for every sample; S skipped exactly [4] for every sample; no score missing)

## Verdict

**PASS**

- k = 32 (fixed), n = 64
- condition 1: high (0.014337) <= 0.85 * low (0.021955): True
- condition 2: high (0.014337) <= 0.95 * random (0.019238): True

## Policy losses (fixed k; loss = sum of cost over skipped / n)

| policy | loss |
|---|---|
| low (k lowest scores) | 0.025829 |
| high (k highest scores, flipped) | 0.014337 |
| random (exact expectation) | 0.020251 |
| mean cost over all samples | 0.040501 |

## Prompt-clustered bootstrap 95% CI of (high - low)

- point: -0.011492, CI: [-0.017023, -0.003951] (2000 replicates, seed 0, 32 prompt clusters, fixed k=32)

## Spearman correlation of score vs cost

- -0.513319

## Scores below 0.12

- 0 of 64 scores fall below 0.12

## Per-sample table

| sample | prompt | seed | score | below 0.12 | C skipped | S skipped | cost | LPIPS(C,A) | low | high |
|---|---|---|---|---|---|---|---|---|---|---|
| q01-s0 | q01 | 0 | 0.2 | False | [] | [4] | 0.016820 | 0.000000 | True | False |
| q01-s1 | q01 | 1 | 0.198741 | False | [] | [4] | 0.024497 | 0.000000 | True | False |
| q02-s0 | q02 | 0 | 0.21919 | False | [] | [4] | 0.026516 | 0.000000 | False | True |
| q02-s1 | q02 | 1 | 0.21875 | False | [] | [4] | 0.024950 | 0.000000 | False | True |
| q03-s0 | q03 | 0 | 0.214286 | False | [] | [4] | 0.048473 | 0.000000 | False | True |
| q03-s1 | q03 | 1 | 0.222028 | False | [] | [4] | 0.032769 | 0.000000 | False | True |
| q04-s0 | q04 | 0 | 0.182904 | False | [] | [4] | 0.104107 | 0.000000 | True | False |
| q04-s1 | q04 | 1 | 0.188889 | False | [] | [4] | 0.088064 | 0.000000 | True | False |
| q05-s0 | q05 | 0 | 0.196296 | False | [] | [4] | 0.066050 | 0.000000 | True | False |
| q05-s1 | q05 | 1 | 0.196828 | False | [] | [4] | 0.056307 | 0.000000 | True | False |
| q06-s0 | q06 | 0 | 0.238764 | False | [] | [4] | 0.004258 | 0.000000 | False | True |
| q06-s1 | q06 | 1 | 0.289326 | False | [] | [4] | 0.007027 | 0.000000 | False | True |
| q07-s0 | q07 | 0 | 0.213793 | False | [] | [4] | 0.054019 | 0.000000 | True | False |
| q07-s1 | q07 | 1 | 0.210069 | False | [] | [4] | 0.058956 | 0.000000 | True | False |
| q08-s0 | q08 | 0 | 0.224315 | False | [] | [4] | 0.047053 | 0.000000 | False | True |
| q08-s1 | q08 | 1 | 0.212413 | False | [] | [4] | 0.041628 | 0.000000 | True | False |
| q09-s0 | q09 | 0 | 0.204887 | False | [] | [4] | 0.031858 | 0.000000 | True | False |
| q09-s1 | q09 | 1 | 0.206157 | False | [] | [4] | 0.023431 | 0.000000 | True | False |
| q10-s0 | q10 | 0 | 0.216837 | False | [] | [4] | 0.019836 | 0.000000 | False | True |
| q10-s1 | q10 | 1 | 0.214161 | False | [] | [4] | 0.023629 | 0.000000 | True | True |
| q11-s0 | q11 | 0 | 0.217105 | False | [] | [4] | 0.065513 | 0.000000 | False | True |
| q11-s1 | q11 | 1 | 0.215993 | False | [] | [4] | 0.058458 | 0.000000 | False | True |
| q12-s0 | q12 | 0 | 0.216216 | False | [] | [4] | 0.016992 | 0.000000 | False | True |
| q12-s1 | q12 | 1 | 0.215136 | False | [] | [4] | 0.016030 | 0.000000 | False | True |
| q13-s0 | q13 | 0 | 0.19761 | False | [] | [4] | 0.082640 | 0.000000 | True | False |
| q13-s1 | q13 | 1 | 0.19708 | False | [] | [4] | 0.087849 | 0.000000 | True | False |
| q14-s0 | q14 | 0 | 0.231164 | False | [] | [4] | 0.017008 | 0.000000 | False | True |
| q14-s1 | q14 | 1 | 0.237589 | False | [] | [4] | 0.013224 | 0.000000 | False | True |
| q15-s0 | q15 | 0 | 0.210766 | False | [] | [4] | 0.038440 | 0.000000 | True | False |
| q15-s1 | q15 | 1 | 0.213504 | False | [] | [4] | 0.039333 | 0.000000 | True | False |
| q16-s0 | q16 | 0 | 0.1875 | False | [] | [4] | 0.043024 | 0.000000 | True | False |
| q16-s1 | q16 | 1 | 0.191176 | False | [] | [4] | 0.037379 | 0.000000 | True | False |
| q17-s0 | q17 | 0 | 0.185662 | False | [] | [4] | 0.045869 | 0.000000 | True | False |
| q17-s1 | q17 | 1 | 0.187037 | False | [] | [4] | 0.069092 | 0.000000 | True | False |
| q18-s0 | q18 | 0 | 0.194643 | False | [] | [4] | 0.042625 | 0.000000 | True | False |
| q18-s1 | q18 | 1 | 0.195922 | False | [] | [4] | 0.048690 | 0.000000 | True | False |
| q19-s0 | q19 | 0 | 0.22007 | False | [] | [4] | 0.029559 | 0.000000 | False | True |
| q19-s1 | q19 | 1 | 0.216312 | False | [] | [4] | 0.031994 | 0.000000 | False | True |
| q20-s0 | q20 | 0 | 0.204963 | False | [] | [4] | 0.053052 | 0.000000 | True | False |
| q20-s1 | q20 | 1 | 0.206522 | False | [] | [4] | 0.047097 | 0.000000 | True | False |
| q21-s0 | q21 | 0 | 0.203642 | False | [] | [4] | 0.028687 | 0.000000 | True | False |
| q21-s1 | q21 | 1 | 0.215753 | False | [] | [4] | 0.025165 | 0.000000 | False | True |
| q22-s0 | q22 | 0 | 0.21875 | False | [] | [4] | 0.043594 | 0.000000 | False | True |
| q22-s1 | q22 | 1 | 0.22069 | False | [] | [4] | 0.046321 | 0.000000 | False | True |
| q23-s0 | q23 | 0 | 0.229452 | False | [] | [4] | 0.016676 | 0.000000 | False | True |
| q23-s1 | q23 | 1 | 0.226351 | False | [] | [4] | 0.014354 | 0.000000 | False | True |
| q24-s0 | q24 | 0 | 0.202899 | False | [] | [4] | 0.054988 | 0.000000 | True | False |
| q24-s1 | q24 | 1 | 0.200181 | False | [] | [4] | 0.050465 | 0.000000 | True | False |
| q25-s0 | q25 | 0 | 0.221854 | False | [] | [4] | 0.009006 | 0.000000 | False | True |
| q25-s1 | q25 | 1 | 0.216443 | False | [] | [4] | 0.012514 | 0.000000 | False | True |
| q26-s0 | q26 | 0 | 0.220395 | False | [] | [4] | 0.030661 | 0.000000 | False | True |
| q26-s1 | q26 | 1 | 0.215986 | False | [] | [4] | 0.021675 | 0.000000 | False | True |
| q27-s0 | q27 | 0 | 0.206294 | False | [] | [4] | 0.033506 | 0.000000 | True | False |
| q27-s1 | q27 | 1 | 0.2125 | False | [] | [4] | 0.043887 | 0.000000 | True | False |
| q28-s0 | q28 | 0 | 0.2125 | False | [] | [4] | 0.086456 | 0.000000 | True | False |
| q28-s1 | q28 | 1 | 0.209239 | False | [] | [4] | 0.087414 | 0.000000 | True | False |
| q29-s0 | q29 | 0 | 0.222414 | False | [] | [4] | 0.021998 | 0.000000 | False | True |
| q29-s1 | q29 | 1 | 0.221354 | False | [] | [4] | 0.015061 | 0.000000 | False | True |
| q30-s0 | q30 | 0 | 0.240066 | False | [] | [4] | 0.051564 | 0.000000 | False | True |
| q30-s1 | q30 | 1 | 0.237762 | False | [] | [4] | 0.035091 | 0.000000 | False | True |
| q31-s0 | q31 | 0 | 0.251678 | False | [] | [4] | 0.056070 | 0.000000 | False | True |
| q31-s1 | q31 | 1 | 0.235915 | False | [] | [4] | 0.034521 | 0.000000 | False | True |
| q32-s0 | q32 | 0 | 0.214161 | False | [] | [4] | 0.045107 | 0.000000 | False | False |
| q32-s1 | q32 | 1 | 0.210304 | False | [] | [4] | 0.043187 | 0.000000 | True | False |

Licences are restrictive: publish metrics only, no images (PREREG). The PNGs under results dir png/ are run artifacts, not for publication.
