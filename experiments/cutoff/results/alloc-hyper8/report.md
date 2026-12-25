# Alloc experiment report -- does cache-dit skip step 4 on the wrong images?

Preregistered in `PREREG.md` before any run; no threshold, step or
metric changes after seeing results.

## Configuration

- experiment: alloc-hyper8
- results dir: /cache/results/alloc-hyper8
- variant: hyper8 (8 steps, guidance 3.5, warmup 2, 1024x1024, batch 1)
- threshold: 0.12; step under test: 4 (0-based)
- seeds: [0, 1]; samples: 64
- revisions: {"model": {"repo": "black-forest-labs/FLUX.1-dev", "revision": "45d95c497444bbaebe766e1528792fc9158c0c3a"}, "lora": {"repo": "ByteDance/Hyper-SD", "revision": "bc08d970a87c74c71209491d64e3525845698863", "weight_name": "Hyper-FLUX.1-dev-8steps-lora.safetensors", "scale": 0.125}}

## Run validity (sanity)

- passed: True (n=64, C skipped exactly [4]: 54, C skipped nothing: 10)

## Verdict

**PASS**

- k = 54 (allowed 8..56; degenerate: False)
- condition 1: reversed (0.053409) <= 0.85 * ordinary (0.057013): True
- condition 2: reversed (0.053409) <= 0.95 * random (0.056560): True

## Policy losses (mean cost over skipped samples / n)

| policy | loss |
|---|---|
| ordinary (k lowest scores) | 0.067074 |
| reversed (k highest scores) | 0.053409 |
| random (exact expectation) | 0.059537 |
| mean cost over all samples | 0.070563 |

## Prompt-clustered bootstrap 95% CI of (reversed - ordinary)

- point: -0.013666, CI: [-0.024057, -0.004910] (2000 replicates, seed 0, 32 prompt clusters)

## Spearman correlation of score vs cost

- -0.773091

## Per-sample table

| sample | prompt | seed | score | below | C skipped | cost | ordinary | reversed |
|---|---|---|---|---|---|---|---|---|
| q01-s0 | q01 | 0 | 0.11084 | True | [4] | 0.064347 | True | True |
| q01-s1 | q01 | 1 | 0.112305 | True | [4] | 0.048862 | True | True |
| q02-s0 | q02 | 0 | 0.114746 | True | [4] | 0.041098 | True | True |
| q02-s1 | q02 | 1 | 0.116699 | True | [4] | 0.036133 | True | True |
| q03-s0 | q03 | 0 | 0.112793 | True | [4] | 0.027827 | True | True |
| q03-s1 | q03 | 1 | 0.11084 | True | [4] | 0.050138 | True | True |
| q04-s0 | q04 | 0 | 0.104004 | True | [4] | 0.119647 | True | False |
| q04-s1 | q04 | 1 | 0.106934 | True | [4] | 0.118188 | True | True |
| q05-s0 | q05 | 0 | 0.105469 | True | [4] | 0.122534 | True | True |
| q05-s1 | q05 | 1 | 0.106934 | True | [4] | 0.142104 | True | True |
| q06-s0 | q06 | 0 | 0.121094 | False | [] | 0.015027 | False | True |
| q06-s1 | q06 | 1 | 0.124512 | False | [] | 0.010945 | False | True |
| q07-s0 | q07 | 0 | 0.111328 | True | [4] | 0.040395 | True | True |
| q07-s1 | q07 | 1 | 0.108398 | True | [4] | 0.072644 | True | True |
| q08-s0 | q08 | 0 | 0.119141 | True | [4] | 0.040060 | True | True |
| q08-s1 | q08 | 1 | 0.121582 | False | [] | 0.046366 | False | True |
| q09-s0 | q09 | 0 | 0.10791 | True | [4] | 0.045804 | True | True |
| q09-s1 | q09 | 1 | 0.108398 | True | [4] | 0.035583 | True | True |
| q10-s0 | q10 | 0 | 0.114258 | True | [4] | 0.026503 | True | True |
| q10-s1 | q10 | 1 | 0.115234 | True | [4] | 0.029026 | True | True |
| q11-s0 | q11 | 0 | 0.114258 | True | [4] | 0.100363 | True | True |
| q11-s1 | q11 | 1 | 0.111816 | True | [4] | 0.114838 | True | True |
| q12-s0 | q12 | 0 | 0.121094 | False | [] | 0.009992 | False | True |
| q12-s1 | q12 | 1 | 0.123047 | False | [] | 0.015776 | False | True |
| q13-s0 | q13 | 0 | 0.105957 | True | [4] | 0.140532 | True | True |
| q13-s1 | q13 | 1 | 0.104004 | True | [4] | 0.183783 | True | False |
| q14-s0 | q14 | 0 | 0.125 | False | [] | 0.019330 | False | True |
| q14-s1 | q14 | 1 | 0.123535 | False | [] | 0.010857 | False | True |
| q15-s0 | q15 | 0 | 0.106934 | True | [4] | 0.050789 | True | True |
| q15-s1 | q15 | 1 | 0.10791 | True | [4] | 0.098029 | True | True |
| q16-s0 | q16 | 0 | 0.104492 | True | [4] | 0.074188 | True | False |
| q16-s1 | q16 | 1 | 0.104492 | True | [4] | 0.082763 | True | False |
| q17-s0 | q17 | 0 | 0.10498 | True | [4] | 0.125203 | True | False |
| q17-s1 | q17 | 1 | 0.10498 | True | [4] | 0.122045 | True | False |
| q18-s0 | q18 | 0 | 0.106445 | True | [4] | 0.078430 | True | True |
| q18-s1 | q18 | 1 | 0.105957 | True | [4] | 0.094786 | True | True |
| q19-s0 | q19 | 0 | 0.106445 | True | [4] | 0.099975 | True | True |
| q19-s1 | q19 | 1 | 0.106445 | True | [4] | 0.097799 | True | True |
| q20-s0 | q20 | 0 | 0.109375 | True | [4] | 0.068907 | True | True |
| q20-s1 | q20 | 1 | 0.110352 | True | [4] | 0.108605 | True | True |
| q21-s0 | q21 | 0 | 0.117188 | True | [4] | 0.023861 | True | True |
| q21-s1 | q21 | 1 | 0.115723 | True | [4] | 0.039476 | True | True |
| q22-s0 | q22 | 0 | 0.120117 | False | [] | 0.035545 | False | True |
| q22-s1 | q22 | 1 | 0.113281 | True | [4] | 0.104009 | True | True |
| q23-s0 | q23 | 0 | 0.111328 | True | [4] | 0.045752 | True | True |
| q23-s1 | q23 | 1 | 0.112793 | True | [4] | 0.037816 | True | True |
| q24-s0 | q24 | 0 | 0.104492 | True | [4] | 0.136746 | True | False |
| q24-s1 | q24 | 1 | 0.10498 | True | [4] | 0.132174 | True | False |
| q25-s0 | q25 | 0 | 0.113281 | True | [4] | 0.016824 | True | True |
| q25-s1 | q25 | 1 | 0.114258 | True | [4] | 0.013558 | True | True |
| q26-s0 | q26 | 0 | 0.122559 | False | [] | 0.031422 | False | True |
| q26-s1 | q26 | 1 | 0.121094 | False | [] | 0.027982 | False | True |
| q27-s0 | q27 | 0 | 0.10791 | True | [4] | 0.052320 | True | True |
| q27-s1 | q27 | 1 | 0.10498 | True | [4] | 0.071816 | True | False |
| q28-s0 | q28 | 0 | 0.108398 | True | [4] | 0.134066 | True | True |
| q28-s1 | q28 | 1 | 0.107422 | True | [4] | 0.131255 | True | True |
| q29-s0 | q29 | 0 | 0.114258 | True | [4] | 0.044837 | True | True |
| q29-s1 | q29 | 1 | 0.113281 | True | [4] | 0.040666 | True | True |
| q30-s0 | q30 | 0 | 0.105469 | True | [4] | 0.056091 | True | True |
| q30-s1 | q30 | 1 | 0.105469 | True | [4] | 0.049472 | True | False |
| q31-s0 | q31 | 0 | 0.108887 | True | [4] | 0.063914 | True | True |
| q31-s1 | q31 | 1 | 0.108398 | True | [4] | 0.113750 | True | True |
| q32-s0 | q32 | 0 | 0.108398 | True | [4] | 0.154686 | True | True |
| q32-s1 | q32 | 1 | 0.108887 | True | [4] | 0.127737 | True | True |
