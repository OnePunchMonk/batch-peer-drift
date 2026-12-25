# Models experiment report -- does the flipped rule hold on ideogram?

Preregistered in `experiments/models/PREREG.md` before any run; no
threshold, step, k or metric changes after seeing results.

## Configuration

- experiment: models-ideogram
- results dir: /cache/results/models-ideogram
- model: ideogram (ideogram-ai/Ideogram-4.6-dev, Ideogram46Pipeline)
- revisions: {"model": {"repo": "ideogram-ai/Ideogram-4.6-dev", "revision": "3293483fef40536b15b2edbb9696ecb870432493"}}
- steps: 12; tested step: 6 (0-based); warmup: 2; F1B0 (Fn=1, Bn=0)
- arm C residual_diff_threshold: 1e-12 (never skips); fixed k: 32 (no threshold dependence)
- guidance: passed {}; pipeline default 1.0
- 1024x1024, batch 1, seeds [0, 1]; samples: 64
- blocks: pipe.transformer.layers (34 blocks), forward_pattern=Pattern_3, check_forward_pattern=False
- versions: {"python": "3.12.10", "torch": "2.8.0+cu128", "diffusers": "0.44.0.dev0", "transformers": "5.27.1", "cache_dit": "1.5.11"}

## Run validity (PREREG invalid-run conditions)

- run_valid: True (LPIPS(C, A) <= 0.001 for every sample; S skipped exactly [6] for every sample; no score missing)

## Verdict

**PASS**

- k = 32 (fixed), n = 64
- condition 1: high (0.003907) <= 0.85 * low (0.004987): True
- condition 2: high (0.003907) <= 0.95 * random (0.004643): True

## Policy losses (fixed k; loss = sum of cost over skipped / n)

| policy | loss |
|---|---|
| low (k lowest scores) | 0.005867 |
| high (k highest scores, flipped) | 0.003907 |
| random (exact expectation) | 0.004887 |
| mean cost over all samples | 0.009774 |

## Prompt-clustered bootstrap 95% CI of (high - low)

- point: -0.001960, CI: [-0.004089, 0.000787] (2000 replicates, seed 0, 32 prompt clusters, fixed k=32)

## Spearman correlation of score vs cost

- -0.317196

## Scores below 0.12

- 64 of 64 scores fall below 0.12

## Per-sample table

| sample | prompt | seed | score | below 0.12 | C skipped | S skipped | cost | LPIPS(C,A) | low | high |
|---|---|---|---|---|---|---|---|---|---|---|
| q01-s0 | q01 | 0 | 0.077247 | True | [] | [6] | 0.004907 | 0.000000 | True | False |
| q01-s1 | q01 | 1 | 0.073673 | True | [] | [6] | 0.005086 | 0.000000 | True | False |
| q02-s0 | q02 | 0 | 0.081178 | True | [] | [6] | 0.002952 | 0.000000 | False | True |
| q02-s1 | q02 | 1 | 0.087789 | True | [] | [6] | 0.005157 | 0.000000 | False | True |
| q03-s0 | q03 | 0 | 0.082031 | True | [] | [6] | 0.005578 | 0.000000 | False | True |
| q03-s1 | q03 | 1 | 0.081429 | True | [] | [6] | 0.005915 | 0.000000 | False | True |
| q04-s0 | q04 | 0 | 0.078929 | True | [] | [6] | 0.010194 | 0.000000 | True | False |
| q04-s1 | q04 | 1 | 0.079286 | True | [] | [6] | 0.013246 | 0.000000 | False | True |
| q05-s0 | q05 | 0 | 0.070182 | True | [] | [6] | 0.023413 | 0.000000 | True | False |
| q05-s1 | q05 | 1 | 0.072683 | True | [] | [6] | 0.025989 | 0.000000 | True | False |
| q06-s0 | q06 | 0 | 0.082031 | True | [] | [6] | 0.001246 | 0.000000 | False | True |
| q06-s1 | q06 | 1 | 0.082143 | True | [] | [6] | 0.001978 | 0.000000 | False | True |
| q07-s0 | q07 | 0 | 0.077431 | True | [] | [6] | 0.005490 | 0.000000 | True | False |
| q07-s1 | q07 | 1 | 0.074653 | True | [] | [6] | 0.009825 | 0.000000 | True | False |
| q08-s0 | q08 | 0 | 0.078835 | True | [] | [6] | 0.007313 | 0.000000 | True | False |
| q08-s1 | q08 | 1 | 0.079901 | True | [] | [6] | 0.009588 | 0.000000 | False | True |
| q09-s0 | q09 | 0 | 0.071772 | True | [] | [6] | 0.007607 | 0.000000 | True | False |
| q09-s1 | q09 | 1 | 0.073611 | True | [] | [6] | 0.009451 | 0.000000 | True | False |
| q10-s0 | q10 | 0 | 0.08298 | True | [] | [6] | 0.004703 | 0.000000 | False | True |
| q10-s1 | q10 | 1 | 0.085582 | True | [] | [6] | 0.004552 | 0.000000 | False | True |
| q11-s0 | q11 | 0 | 0.078652 | True | [] | [6] | 0.022332 | 0.000000 | True | False |
| q11-s1 | q11 | 1 | 0.077949 | True | [] | [6] | 0.021813 | 0.000000 | True | False |
| q12-s0 | q12 | 0 | 0.085938 | True | [] | [6] | 0.000974 | 0.000000 | False | True |
| q12-s1 | q12 | 1 | 0.082031 | True | [] | [6] | 0.003590 | 0.000000 | False | True |
| q13-s0 | q13 | 0 | 0.080819 | True | [] | [6] | 0.021222 | 0.000000 | False | True |
| q13-s1 | q13 | 1 | 0.081786 | True | [] | [6] | 0.021617 | 0.000000 | False | True |
| q14-s0 | q14 | 0 | 0.088971 | True | [] | [6] | 0.002588 | 0.000000 | False | True |
| q14-s1 | q14 | 1 | 0.086119 | True | [] | [6] | 0.000560 | 0.000000 | False | True |
| q15-s0 | q15 | 0 | 0.083214 | True | [] | [6] | 0.008084 | 0.000000 | False | True |
| q15-s1 | q15 | 1 | 0.085357 | True | [] | [6] | 0.005185 | 0.000000 | False | True |
| q16-s0 | q16 | 0 | 0.075893 | True | [] | [6] | 0.006706 | 0.000000 | True | False |
| q16-s1 | q16 | 1 | 0.074454 | True | [] | [6] | 0.006429 | 0.000000 | True | False |
| q17-s0 | q17 | 0 | 0.076312 | True | [] | [6] | 0.011983 | 0.000000 | True | False |
| q17-s1 | q17 | 1 | 0.077693 | True | [] | [6] | 0.008530 | 0.000000 | True | False |
| q18-s0 | q18 | 0 | 0.072975 | True | [] | [6] | 0.007620 | 0.000000 | True | False |
| q18-s1 | q18 | 1 | 0.076042 | True | [] | [6] | 0.009136 | 0.000000 | True | False |
| q19-s0 | q19 | 0 | 0.075714 | True | [] | [6] | 0.011026 | 0.000000 | True | False |
| q19-s1 | q19 | 1 | 0.076705 | True | [] | [6] | 0.011004 | 0.000000 | True | False |
| q20-s0 | q20 | 0 | 0.083576 | True | [] | [6] | 0.008699 | 0.000000 | False | True |
| q20-s1 | q20 | 1 | 0.08237 | True | [] | [6] | 0.012410 | 0.000000 | False | True |
| q21-s0 | q21 | 0 | 0.086207 | True | [] | [6] | 0.011274 | 0.000000 | False | True |
| q21-s1 | q21 | 1 | 0.082143 | True | [] | [6] | 0.003482 | 0.000000 | False | True |
| q22-s0 | q22 | 0 | 0.076194 | True | [] | [6] | 0.011891 | 0.000000 | True | False |
| q22-s1 | q22 | 1 | 0.076896 | True | [] | [6] | 0.016249 | 0.000000 | True | False |
| q23-s0 | q23 | 0 | 0.081321 | True | [] | [6] | 0.007764 | 0.000000 | False | True |
| q23-s1 | q23 | 1 | 0.0825 | True | [] | [6] | 0.005064 | 0.000000 | False | True |
| q24-s0 | q24 | 0 | 0.080208 | True | [] | [6] | 0.015520 | 0.000000 | False | True |
| q24-s1 | q24 | 1 | 0.075347 | True | [] | [6] | 0.014925 | 0.000000 | True | False |
| q25-s0 | q25 | 0 | 0.077247 | True | [] | [6] | 0.004190 | 0.000000 | True | False |
| q25-s1 | q25 | 1 | 0.075492 | True | [] | [6] | 0.003357 | 0.000000 | True | False |
| q26-s0 | q26 | 0 | 0.07514 | True | [] | [6] | 0.004373 | 0.000000 | True | False |
| q26-s1 | q26 | 1 | 0.074506 | True | [] | [6] | 0.004440 | 0.000000 | True | False |
| q27-s0 | q27 | 0 | 0.076389 | True | [] | [6] | 0.012835 | 0.000000 | True | False |
| q27-s1 | q27 | 1 | 0.075 | True | [] | [6] | 0.007951 | 0.000000 | True | False |
| q28-s0 | q28 | 0 | 0.07839 | True | [] | [6] | 0.026460 | 0.000000 | True | False |
| q28-s1 | q28 | 1 | 0.076896 | True | [] | [6] | 0.023038 | 0.000000 | True | False |
| q29-s0 | q29 | 0 | 0.082274 | True | [] | [6] | 0.005376 | 0.000000 | False | True |
| q29-s1 | q29 | 1 | 0.080862 | True | [] | [6] | 0.006038 | 0.000000 | False | True |
| q30-s0 | q30 | 0 | 0.085892 | True | [] | [6] | 0.003394 | 0.000000 | False | True |
| q30-s1 | q30 | 1 | 0.086765 | True | [] | [6] | 0.003818 | 0.000000 | False | True |
| q31-s0 | q31 | 0 | 0.088235 | True | [] | [6] | 0.016552 | 0.000000 | False | True |
| q31-s1 | q31 | 1 | 0.08395 | True | [] | [6] | 0.017696 | 0.000000 | False | True |
| q32-s0 | q32 | 0 | 0.078743 | True | [] | [6] | 0.019932 | 0.000000 | True | False |
| q32-s1 | q32 | 1 | 0.080925 | True | [] | [6] | 0.014206 | 0.000000 | False | True |

Licences are restrictive: publish metrics only, no images (PREREG). The PNGs under results dir png/ are run artifacts, not for publication.
