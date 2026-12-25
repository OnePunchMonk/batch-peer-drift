# Models experiment report -- does the flipped rule hold on krea2?

Preregistered in `experiments/models/PREREG.md` before any run; no
threshold, step, k or metric changes after seeing results.

## Configuration

- experiment: models-krea2
- results dir: /cache/results/models-krea2
- model: krea2 (krea/Krea-2-Turbo, Krea2Pipeline)
- revisions: {"model": {"repo": "krea/Krea-2-Turbo", "revision": "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"}}
- steps: 8; tested step: 4 (0-based); warmup: 2; F1B0 (Fn=1, Bn=0)
- arm C residual_diff_threshold: 1e-12 (never skips); fixed k: 32 (no threshold dependence)
- guidance: passed {'guidance_scale': 0.0}; pipeline default 4.5
- 1024x1024, batch 1, seeds [0, 1]; samples: 64
- blocks: pipe.transformer.transformer_blocks (28 blocks), forward_pattern=Pattern_3, check_forward_pattern=False
- versions: {"python": "3.12.10", "torch": "2.8.0+cu128", "diffusers": "0.44.0.dev0", "transformers": "5.27.1", "cache_dit": "1.5.11"}

## Run validity (PREREG invalid-run conditions)

- run_valid: True (LPIPS(C, A) <= 0.001 for every sample; S skipped exactly [4] for every sample; no score missing)

## Verdict

**FAIL**

- k = 32 (fixed), n = 64
- condition 1: high (0.022752) <= 0.85 * low (0.017960): False
- condition 2: high (0.022752) <= 0.95 * random (0.020843): False

## Policy losses (fixed k; loss = sum of cost over skipped / n)

| policy | loss |
|---|---|
| low (k lowest scores) | 0.021129 |
| high (k highest scores, flipped) | 0.022752 |
| random (exact expectation) | 0.021941 |
| mean cost over all samples | 0.043881 |

## Prompt-clustered bootstrap 95% CI of (high - low)

- point: 0.001623, CI: [-0.007566, 0.009893] (2000 replicates, seed 0, 32 prompt clusters, fixed k=32)

## Spearman correlation of score vs cost

- 0.108871

## Scores below 0.12

- 62 of 64 scores fall below 0.12

## Per-sample table

| sample | prompt | seed | score | below 0.12 | C skipped | S skipped | cost | LPIPS(C,A) | low | high |
|---|---|---|---|---|---|---|---|---|---|---|
| q01-s0 | q01 | 0 | 0.102941 | True | [] | [4] | 0.023625 | 0.000000 | True | False |
| q01-s1 | q01 | 1 | 0.101829 | True | [] | [4] | 0.028546 | 0.000000 | True | False |
| q02-s0 | q02 | 0 | 0.105625 | True | [] | [4] | 0.020916 | 0.000000 | True | False |
| q02-s1 | q02 | 1 | 0.106875 | True | [] | [4] | 0.021434 | 0.000000 | False | True |
| q03-s0 | q03 | 0 | 0.105296 | True | [] | [4] | 0.035191 | 0.000000 | True | False |
| q03-s1 | q03 | 1 | 0.105911 | True | [] | [4] | 0.036018 | 0.000000 | True | False |
| q04-s0 | q04 | 0 | 0.109453 | True | [] | [4] | 0.068478 | 0.000000 | False | True |
| q04-s1 | q04 | 1 | 0.1075 | True | [] | [4] | 0.096320 | 0.000000 | False | True |
| q05-s0 | q05 | 0 | 0.1051 | True | [] | [4] | 0.068220 | 0.000000 | True | False |
| q05-s1 | q05 | 1 | 0.106436 | True | [] | [4] | 0.062741 | 0.000000 | True | False |
| q06-s0 | q06 | 0 | 0.110976 | True | [] | [4] | 0.006882 | 0.000000 | False | True |
| q06-s1 | q06 | 1 | 0.108617 | True | [] | [4] | 0.002173 | 0.000000 | False | True |
| q07-s0 | q07 | 0 | 0.106692 | True | [] | [4] | 0.056142 | 0.000000 | True | False |
| q07-s1 | q07 | 1 | 0.106156 | True | [] | [4] | 0.076943 | 0.000000 | True | False |
| q08-s0 | q08 | 0 | 0.106527 | True | [] | [4] | 0.028097 | 0.000000 | True | False |
| q08-s1 | q08 | 1 | 0.106527 | True | [] | [4] | 0.040800 | 0.000000 | True | False |
| q09-s0 | q09 | 0 | 0.103234 | True | [] | [4] | 0.046198 | 0.000000 | True | False |
| q09-s1 | q09 | 1 | 0.102612 | True | [] | [4] | 0.037538 | 0.000000 | True | False |
| q10-s0 | q10 | 0 | 0.109756 | True | [] | [4] | 0.018607 | 0.000000 | False | True |
| q10-s1 | q10 | 1 | 0.110294 | True | [] | [4] | 0.019512 | 0.000000 | False | True |
| q11-s0 | q11 | 0 | 0.110697 | True | [] | [4] | 0.087304 | 0.000000 | False | True |
| q11-s1 | q11 | 1 | 0.111875 | True | [] | [4] | 0.071500 | 0.000000 | False | True |
| q12-s0 | q12 | 0 | 0.115252 | True | [] | [4] | 0.006611 | 0.000000 | False | True |
| q12-s1 | q12 | 1 | 0.105583 | True | [] | [4] | 0.005269 | 0.000000 | True | False |
| q13-s0 | q13 | 0 | 0.107054 | True | [] | [4] | 0.113234 | 0.000000 | False | True |
| q13-s1 | q13 | 1 | 0.1051 | True | [] | [4] | 0.137820 | 0.000000 | True | False |
| q14-s0 | q14 | 0 | 0.139103 | False | [] | [4] | 0.021084 | 0.000000 | False | True |
| q14-s1 | q14 | 1 | 0.136307 | False | [] | [4] | 0.003989 | 0.000000 | False | True |
| q15-s0 | q15 | 0 | 0.113005 | True | [] | [4] | 0.035555 | 0.000000 | False | True |
| q15-s1 | q15 | 1 | 0.114213 | True | [] | [4] | 0.038284 | 0.000000 | False | True |
| q16-s0 | q16 | 0 | 0.106005 | True | [] | [4] | 0.032185 | 0.000000 | True | False |
| q16-s1 | q16 | 1 | 0.105392 | True | [] | [4] | 0.037423 | 0.000000 | True | False |
| q17-s0 | q17 | 0 | 0.103125 | True | [] | [4] | 0.061609 | 0.000000 | True | False |
| q17-s1 | q17 | 1 | 0.103125 | True | [] | [4] | 0.034359 | 0.000000 | True | False |
| q18-s0 | q18 | 0 | 0.10953 | True | [] | [4] | 0.045321 | 0.000000 | False | True |
| q18-s1 | q18 | 1 | 0.108292 | True | [] | [4] | 0.039680 | 0.000000 | False | True |
| q19-s0 | q19 | 0 | 0.109296 | True | [] | [4] | 0.038620 | 0.000000 | False | True |
| q19-s1 | q19 | 1 | 0.107412 | True | [] | [4] | 0.035994 | 0.000000 | False | True |
| q20-s0 | q20 | 0 | 0.109772 | True | [] | [4] | 0.047813 | 0.000000 | False | True |
| q20-s1 | q20 | 1 | 0.108586 | True | [] | [4] | 0.023980 | 0.000000 | False | True |
| q21-s0 | q21 | 0 | 0.105296 | True | [] | [4] | 0.005984 | 0.000000 | True | False |
| q21-s1 | q21 | 1 | 0.106005 | True | [] | [4] | 0.024199 | 0.000000 | True | False |
| q22-s0 | q22 | 0 | 0.114734 | True | [] | [4] | 0.072204 | 0.000000 | False | True |
| q22-s1 | q22 | 1 | 0.111715 | True | [] | [4] | 0.066293 | 0.000000 | False | True |
| q23-s0 | q23 | 0 | 0.109606 | True | [] | [4] | 0.027727 | 0.000000 | False | True |
| q23-s1 | q23 | 1 | 0.109606 | True | [] | [4] | 0.036098 | 0.000000 | False | True |
| q24-s0 | q24 | 0 | 0.106343 | True | [] | [4] | 0.090123 | 0.000000 | True | False |
| q24-s1 | q24 | 1 | 0.105721 | True | [] | [4] | 0.079195 | 0.000000 | True | False |
| q25-s0 | q25 | 0 | 0.101335 | True | [] | [4] | 0.017463 | 0.000000 | True | False |
| q25-s1 | q25 | 1 | 0.101335 | True | [] | [4] | 0.023113 | 0.000000 | True | False |
| q26-s0 | q26 | 0 | 0.105072 | True | [] | [4] | 0.043385 | 0.000000 | True | False |
| q26-s1 | q26 | 1 | 0.108696 | True | [] | [4] | 0.021856 | 0.000000 | False | True |
| q27-s0 | q27 | 0 | 0.105583 | True | [] | [4] | 0.059911 | 0.000000 | True | False |
| q27-s1 | q27 | 1 | 0.105392 | True | [] | [4] | 0.030672 | 0.000000 | True | False |
| q28-s0 | q28 | 0 | 0.116294 | True | [] | [4] | 0.092443 | 0.000000 | False | True |
| q28-s1 | q28 | 1 | 0.112562 | True | [] | [4] | 0.106251 | 0.000000 | False | True |
| q29-s0 | q29 | 0 | 0.105198 | True | [] | [4] | 0.021781 | 0.000000 | True | False |
| q29-s1 | q29 | 1 | 0.105817 | True | [] | [4] | 0.019387 | 0.000000 | True | False |
| q30-s0 | q30 | 0 | 0.107759 | True | [] | [4] | 0.042582 | 0.000000 | False | True |
| q30-s1 | q30 | 1 | 0.103342 | True | [] | [4] | 0.020520 | 0.000000 | True | False |
| q31-s0 | q31 | 0 | 0.116667 | True | [] | [4] | 0.048609 | 0.000000 | False | True |
| q31-s1 | q31 | 1 | 0.115335 | True | [] | [4] | 0.051723 | 0.000000 | False | True |
| q32-s0 | q32 | 0 | 0.104899 | True | [] | [4] | 0.046882 | 0.000000 | True | False |
| q32-s1 | q32 | 1 | 0.10804 | True | [] | [4] | 0.047972 | 0.000000 | False | True |

Licences are restrictive: publish metrics only, no images (PREREG). The PNGs under results dir png/ are run artifacts, not for publication.
