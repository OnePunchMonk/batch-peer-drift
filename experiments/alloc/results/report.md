# Alloc experiment report -- does cache-dit skip step 4 on the wrong images?

Preregistered in `PREREG.md` before any run; no threshold, step or
metric changes after seeing results.

## Configuration

- experiment: alloc-turbo8
- results dir: /cache/results/alloc-turbo8
- variant: turbo8 (8 steps, guidance 3.5, warmup 2, 1024x1024, batch 1)
- threshold: 0.12; step under test: 4 (0-based)
- seeds: [0, 1]; samples: 64
- revisions: {"model": {"repo": "black-forest-labs/FLUX.1-dev", "revision": "45d95c497444bbaebe766e1528792fc9158c0c3a"}, "lora": {"repo": "alimama-creative/FLUX.1-Turbo-Alpha", "revision": "7b29bf041b413949089d78b826a5c9726e3c8e50", "weight_name": "diffusion_pytorch_model.safetensors", "scale": 1.0}}

## Run validity (sanity)

- passed: True (n=64, C skipped exactly [4]: 35, C skipped nothing: 26)

## Verdict

**PASS**

- k = 35 (allowed 8..56; degenerate: False)
- condition 1: reversed (0.017271) <= 0.85 * ordinary (0.032570): True
- condition 2: reversed (0.017271) <= 0.95 * random (0.026648): True

## Policy losses (mean cost over skipped samples / n)

| policy | loss |
|---|---|
| ordinary (k lowest scores) | 0.038318 |
| reversed (k highest scores) | 0.017271 |
| random (exact expectation) | 0.028050 |
| mean cost over all samples | 0.051292 |

## Prompt-clustered bootstrap 95% CI of (reversed - ordinary)

- point: -0.021046, CI: [-0.026698, -0.010717] (2000 replicates, seed 0, 32 prompt clusters)

## Spearman correlation of score vs cost

- -0.691927

## Per-sample table

| sample | prompt | seed | score | below | C skipped | cost | ordinary | reversed |
|---|---|---|---|---|---|---|---|---|
| q01-s0 | q01 | 0 | 0.118652 | True | [4] | 0.028653 | True | True |
| q01-s1 | q01 | 1 | 0.119141 | True | [4] | 0.040618 | True | True |
| q02-s0 | q02 | 0 | 0.122559 | False | [] | 0.048473 | False | True |
| q02-s1 | q02 | 1 | 0.123535 | False | [] | 0.025098 | False | True |
| q03-s0 | q03 | 0 | 0.121582 | False | [] | 0.024666 | False | True |
| q03-s1 | q03 | 1 | 0.120605 | False | [5] | 0.021602 | False | True |
| q04-s0 | q04 | 0 | 0.112793 | True | [4] | 0.096488 | True | False |
| q04-s1 | q04 | 1 | 0.11377 | True | [4] | 0.113762 | True | False |
| q05-s0 | q05 | 0 | 0.115723 | True | [4] | 0.082003 | True | False |
| q05-s1 | q05 | 1 | 0.115723 | True | [4] | 0.082109 | True | False |
| q06-s0 | q06 | 0 | 0.125977 | False | [] | 0.012680 | False | True |
| q06-s1 | q06 | 1 | 0.126953 | False | [] | 0.007084 | False | True |
| q07-s0 | q07 | 0 | 0.121094 | False | [5] | 0.026798 | False | True |
| q07-s1 | q07 | 1 | 0.120605 | False | [5] | 0.035611 | False | True |
| q08-s0 | q08 | 0 | 0.125977 | False | [] | 0.033132 | False | True |
| q08-s1 | q08 | 1 | 0.12793 | False | [] | 0.029058 | False | True |
| q09-s0 | q09 | 0 | 0.115234 | True | [4] | 0.027794 | True | False |
| q09-s1 | q09 | 1 | 0.116211 | True | [4] | 0.019761 | True | False |
| q10-s0 | q10 | 0 | 0.122559 | False | [] | 0.030972 | False | True |
| q10-s1 | q10 | 1 | 0.122559 | False | [] | 0.024803 | False | True |
| q11-s0 | q11 | 0 | 0.119629 | True | [4] | 0.084337 | True | True |
| q11-s1 | q11 | 1 | 0.116699 | True | [4] | 0.085550 | True | False |
| q12-s0 | q12 | 0 | 0.130859 | False | [] | 0.011144 | False | True |
| q12-s1 | q12 | 1 | 0.136719 | False | [] | 0.004798 | False | True |
| q13-s0 | q13 | 0 | 0.114258 | True | [4] | 0.080110 | True | False |
| q13-s1 | q13 | 1 | 0.11377 | True | [4] | 0.107291 | True | False |
| q14-s0 | q14 | 0 | 0.123047 | False | [] | 0.027493 | False | True |
| q14-s1 | q14 | 1 | 0.123047 | False | [] | 0.047587 | False | True |
| q15-s0 | q15 | 0 | 0.117676 | True | [4] | 0.055433 | True | False |
| q15-s1 | q15 | 1 | 0.116699 | True | [4] | 0.061699 | True | False |
| q16-s0 | q16 | 0 | 0.11377 | True | [4] | 0.037310 | True | False |
| q16-s1 | q16 | 1 | 0.114258 | True | [4] | 0.033935 | True | False |
| q17-s0 | q17 | 0 | 0.114746 | True | [4] | 0.076920 | True | False |
| q17-s1 | q17 | 1 | 0.115234 | True | [4] | 0.074311 | True | False |
| q18-s0 | q18 | 0 | 0.121094 | False | [] | 0.037311 | False | True |
| q18-s1 | q18 | 1 | 0.119629 | True | [4] | 0.051622 | True | True |
| q19-s0 | q19 | 0 | 0.11377 | True | [4] | 0.063428 | True | False |
| q19-s1 | q19 | 1 | 0.112793 | True | [4] | 0.069599 | True | False |
| q20-s0 | q20 | 0 | 0.118164 | True | [4] | 0.050193 | True | False |
| q20-s1 | q20 | 1 | 0.118652 | True | [4] | 0.060221 | True | False |
| q21-s0 | q21 | 0 | 0.124512 | False | [] | 0.028872 | False | True |
| q21-s1 | q21 | 1 | 0.121582 | False | [] | 0.034217 | False | True |
| q22-s0 | q22 | 0 | 0.128906 | False | [] | 0.047140 | False | True |
| q22-s1 | q22 | 1 | 0.126953 | False | [] | 0.072609 | False | True |
| q23-s0 | q23 | 0 | 0.121094 | False | [] | 0.032098 | False | True |
| q23-s1 | q23 | 1 | 0.12207 | False | [] | 0.024313 | False | True |
| q24-s0 | q24 | 0 | 0.11377 | True | [4] | 0.082822 | True | False |
| q24-s1 | q24 | 1 | 0.11377 | True | [4] | 0.069997 | True | False |
| q25-s0 | q25 | 0 | 0.124023 | False | [] | 0.010572 | False | True |
| q25-s1 | q25 | 1 | 0.126953 | False | [] | 0.008872 | False | True |
| q26-s0 | q26 | 0 | 0.133789 | False | [] | 0.027139 | False | True |
| q26-s1 | q26 | 1 | 0.130859 | False | [] | 0.026957 | False | True |
| q27-s0 | q27 | 0 | 0.124023 | False | [] | 0.039130 | False | True |
| q27-s1 | q27 | 1 | 0.115234 | True | [4] | 0.054739 | True | False |
| q28-s0 | q28 | 0 | 0.115234 | True | [4] | 0.077675 | True | False |
| q28-s1 | q28 | 1 | 0.11377 | True | [4] | 0.089071 | True | False |
| q29-s0 | q29 | 0 | 0.120605 | False | [] | 0.030108 | False | True |
| q29-s1 | q29 | 1 | 0.119141 | True | [4] | 0.032544 | True | True |
| q30-s0 | q30 | 0 | 0.119141 | True | [4] | 0.037247 | True | True |
| q30-s1 | q30 | 1 | 0.118164 | True | [4] | 0.046339 | True | False |
| q31-s0 | q31 | 0 | 0.116211 | True | [4] | 0.114848 | True | False |
| q31-s1 | q31 | 1 | 0.115723 | True | [4] | 0.110186 | True | False |
| q32-s0 | q32 | 0 | 0.116699 | True | [4] | 0.104019 | True | False |
| q32-s1 | q32 | 1 | 0.118164 | True | [4] | 0.149698 | True | False |
