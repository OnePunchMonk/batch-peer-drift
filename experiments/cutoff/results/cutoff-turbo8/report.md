# Alloc experiment report -- does cache-dit skip step 4 on the wrong images?

Preregistered in `PREREG.md` before any run; no threshold, step or
metric changes after seeing results.

## Configuration

- experiment: cutoff-turbo8
- results dir: /cache/results/cutoff-turbo8
- variant: turbo8 (8 steps, guidance 3.5, warmup 2, 1024x1024, batch 1)
- threshold: 0.12; step under test: 4 (0-based)
- seeds: [0, 1]; samples: 64
- revisions: {"model": {"repo": "black-forest-labs/FLUX.1-dev", "revision": "45d95c497444bbaebe766e1528792fc9158c0c3a"}, "lora": {"repo": "alimama-creative/FLUX.1-Turbo-Alpha", "revision": "7b29bf041b413949089d78b826a5c9726e3c8e50", "weight_name": "diffusion_pytorch_model.safetensors", "scale": 1.0}}

## Run validity (sanity)

- passed: True (n=64, C skipped exactly [4]: 34, C skipped nothing: 28)

## Verdict

**PASS**

- k = 34 (allowed 8..56; degenerate: False)
- condition 1: reversed (0.017408) <= 0.85 * ordinary (0.031092): True
- condition 2: reversed (0.017408) <= 0.95 * random (0.025172): True

## Policy losses (mean cost over skipped samples / n)

| policy | loss |
|---|---|
| ordinary (k lowest scores) | 0.036579 |
| reversed (k highest scores) | 0.017408 |
| random (exact expectation) | 0.026497 |
| mean cost over all samples | 0.049877 |

## Prompt-clustered bootstrap 95% CI of (reversed - ordinary)

- point: -0.019171, CI: [-0.025479, -0.011610] (2000 replicates, seed 0, 32 prompt clusters)

## Spearman correlation of score vs cost

- -0.779632

## Per-sample table

| sample | prompt | seed | score | below | C skipped | cost | ordinary | reversed |
|---|---|---|---|---|---|---|---|---|
| r01-s0 | r01 | 0 | 0.119629 | True | [4] | 0.086569 | True | True |
| r01-s1 | r01 | 1 | 0.119629 | True | [4] | 0.087350 | True | True |
| r02-s0 | r02 | 0 | 0.116211 | True | [4] | 0.072165 | True | False |
| r02-s1 | r02 | 1 | 0.119629 | True | [4] | 0.073277 | True | True |
| r03-s0 | r03 | 0 | 0.121582 | False | [] | 0.043069 | False | True |
| r03-s1 | r03 | 1 | 0.120605 | False | [] | 0.037717 | False | True |
| r04-s0 | r04 | 0 | 0.11377 | True | [4] | 0.110642 | True | False |
| r04-s1 | r04 | 1 | 0.113281 | True | [4] | 0.118220 | True | False |
| r05-s0 | r05 | 0 | 0.116211 | True | [4] | 0.092013 | True | False |
| r05-s1 | r05 | 1 | 0.117188 | True | [4] | 0.048837 | True | False |
| r06-s0 | r06 | 0 | 0.125977 | False | [] | 0.028628 | False | True |
| r06-s1 | r06 | 1 | 0.128906 | False | [] | 0.007921 | False | True |
| r07-s0 | r07 | 0 | 0.116211 | True | [4] | 0.062248 | True | False |
| r07-s1 | r07 | 1 | 0.115234 | True | [4] | 0.056559 | True | False |
| r08-s0 | r08 | 0 | 0.118164 | True | [4] | 0.047634 | True | False |
| r08-s1 | r08 | 1 | 0.116699 | True | [4] | 0.051053 | True | False |
| r09-s0 | r09 | 0 | 0.120605 | False | [5] | 0.017022 | False | True |
| r09-s1 | r09 | 1 | 0.119629 | True | [4] | 0.015859 | True | True |
| r10-s0 | r10 | 0 | 0.130859 | False | [] | 0.027532 | False | True |
| r10-s1 | r10 | 1 | 0.130859 | False | [] | 0.013518 | False | True |
| r11-s0 | r11 | 0 | 0.116211 | True | [4] | 0.060324 | True | False |
| r11-s1 | r11 | 1 | 0.116211 | True | [4] | 0.073902 | True | False |
| r12-s0 | r12 | 0 | 0.128906 | False | [] | 0.002355 | False | True |
| r12-s1 | r12 | 1 | 0.130859 | False | [] | 0.003558 | False | True |
| r13-s0 | r13 | 0 | 0.121094 | False | [] | 0.033716 | False | True |
| r13-s1 | r13 | 1 | 0.120117 | False | [5] | 0.043099 | False | True |
| r14-s0 | r14 | 0 | 0.123535 | False | [] | 0.048971 | False | True |
| r14-s1 | r14 | 1 | 0.12207 | False | [] | 0.051350 | False | True |
| r15-s0 | r15 | 0 | 0.116211 | True | [4] | 0.036376 | True | False |
| r15-s1 | r15 | 1 | 0.114258 | True | [4] | 0.055886 | True | False |
| r16-s0 | r16 | 0 | 0.114746 | True | [4] | 0.058150 | True | False |
| r16-s1 | r16 | 1 | 0.116211 | True | [4] | 0.038013 | True | False |
| r17-s0 | r17 | 0 | 0.12207 | False | [] | 0.043421 | False | True |
| r17-s1 | r17 | 1 | 0.119629 | True | [4] | 0.054697 | True | False |
| r18-s0 | r18 | 0 | 0.129883 | False | [] | 0.036165 | False | True |
| r18-s1 | r18 | 1 | 0.132812 | False | [] | 0.058011 | False | True |
| r19-s0 | r19 | 0 | 0.119141 | True | [4] | 0.086892 | True | False |
| r19-s1 | r19 | 1 | 0.117676 | True | [4] | 0.067688 | True | False |
| r20-s0 | r20 | 0 | 0.121582 | False | [] | 0.027980 | False | True |
| r20-s1 | r20 | 1 | 0.12207 | False | [] | 0.028872 | False | True |
| r21-s0 | r21 | 0 | 0.125977 | False | [] | 0.048299 | False | True |
| r21-s1 | r21 | 1 | 0.126953 | False | [] | 0.036726 | False | True |
| r22-s0 | r22 | 0 | 0.118652 | True | [4] | 0.048041 | True | False |
| r22-s1 | r22 | 1 | 0.116699 | True | [4] | 0.051490 | True | False |
| r23-s0 | r23 | 0 | 0.124023 | False | [] | 0.025019 | False | True |
| r23-s1 | r23 | 1 | 0.125977 | False | [] | 0.045697 | False | True |
| r24-s0 | r24 | 0 | 0.114258 | True | [4] | 0.106992 | True | False |
| r24-s1 | r24 | 1 | 0.114258 | True | [4] | 0.109985 | True | False |
| r25-s0 | r25 | 0 | 0.116699 | True | [4] | 0.056521 | True | False |
| r25-s1 | r25 | 1 | 0.118164 | True | [4] | 0.041505 | True | False |
| r26-s0 | r26 | 0 | 0.110352 | True | [4] | 0.109438 | True | False |
| r26-s1 | r26 | 1 | 0.112793 | True | [4] | 0.111656 | True | False |
| r27-s0 | r27 | 0 | 0.126953 | False | [] | 0.014935 | False | True |
| r27-s1 | r27 | 1 | 0.126953 | False | [] | 0.015289 | False | True |
| r28-s0 | r28 | 0 | 0.115234 | True | [4] | 0.064224 | True | False |
| r28-s1 | r28 | 1 | 0.114258 | True | [4] | 0.050211 | True | False |
| r29-s0 | r29 | 0 | 0.123047 | False | [] | 0.025576 | False | True |
| r29-s1 | r29 | 1 | 0.123047 | False | [] | 0.027701 | False | True |
| r30-s0 | r30 | 0 | 0.128906 | False | [] | 0.023271 | False | True |
| r30-s1 | r30 | 1 | 0.132812 | False | [] | 0.005469 | False | True |
| r31-s0 | r31 | 0 | 0.117676 | True | [4] | 0.049122 | True | False |
| r31-s1 | r31 | 1 | 0.116699 | True | [4] | 0.087530 | True | False |
| r32-s0 | r32 | 0 | 0.12793 | False | [] | 0.010005 | False | True |
| r32-s1 | r32 | 1 | 0.126953 | False | [] | 0.020168 | False | True |
