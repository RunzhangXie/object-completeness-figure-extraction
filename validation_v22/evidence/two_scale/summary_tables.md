# 25 - two-scale VLM: auto-generated tables

Generated: 2026-12-27T15:04:48+08:00. Model: Qwen2.5-VL-7B-Instruct Q4_K_M (127.0.0.1:8082, `model=local`, T=0), LLM global check: Qwen2.5-7B-Instruct (127.0.0.1:8083).

Stimulus: single-colour single-state AFTER tiles (magenta = candidate target pixels on white; no bright green, no BEFORE panel, no faded ghost); K=6 gap-aware overlapping tiles per candidate (widths 1.75-2.20 data units, overlap 0.35); n=360 tiles.

## 1. Local tile accuracy (n=360 tiles = 60 candidates x 6 tiles)

| Q | field | local GT | n | correct | acc | TPR | TNR | bal.acc | pred yes | pred no | unclear | invalid | Wilson 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q1 | has_gap | gap (has_gap=yes) | 360 | 309 | 0.8583 | 0.6786 | 0.913 | 0.7958 | 81 | 279 | 0 | 0 | [0.819, 0.891] |
| Q1C | n_pieces | gap (n_pieces>1) | 360 | 348 | 0.9667 | 1 | 0.9565 | 0.9783 | 96 | 264 | 0 | 0 | [0.943, 0.981] |
| Q2 | thickness_anomaly | thickness anomaly | 360 | 248 | 0.6889 | 0.3261 | 0.8134 | 0.5698 | 80 | 280 | 0 | 0 | [0.639, 0.735] |

Q1C exact count accuracy (exact integer 1 / 2): **0.9500**.


**Local accuracy by subset** (interior tiles T2-T5 used by the local->global rule; endpoint tiles T1,T6 contain the curve's natural endpoints)

| subset | Q | n | acc | TPR | TNR | bal.acc |
| --- | --- | --- | --- | --- | --- | --- |
| interior_T2_T5 | Q1 | 240 | 0.8125 | 0.6786 | 0.8846 | 0.7816 |
| interior_T2_T5 | Q1C | 240 | 0.9542 | 1 | 0.9295 | 0.9647 |
| interior_T2_T5 | Q2 | 240 | 0.6542 | 0.3889 | 0.7679 | 0.5784 |
| endpoint_T1_T6 | Q1 | 120 | 0.95 | None | 0.95 | None |
| endpoint_T1_T6 | Q1C | 120 | 0.9917 | None | 0.9917 | None |
| endpoint_T1_T6 | Q2 | 120 | 0.7583 | 0.1 | 0.89 | 0.495 |

**Local accuracy by family**

| family | tiles | GT gap | GT thickness | Q1 acc | Q1C acc | Q2 acc | Q1 pred yes | Q2 pred yes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s_complete | 36 | 0 | 2 | 0.9444 | 0.9444 | 0.7222 | 2 | 8 |
| s_current | 36 | 18 | 2 | 0.8611 | 1 | 0.8056 | 13 | 5 |
| s_one_px | 36 | 18 | 2 | 0.8056 | 1 | 0.8056 | 13 | 5 |
| s_one_gap | 36 | 12 | 4 | 0.8333 | 1 | 0.7778 | 8 | 4 |
| s_ten_wrong | 36 | 18 | 8 | 0.7222 | 1 | 0.7778 | 18 | 6 |
| s_thin_bridge | 36 | 0 | 18 | 0.9167 | 0.9167 | 0.5 | 3 | 6 |
| s_wrong_shape | 36 | 0 | 18 | 0.9722 | 1 | 0.4167 | 1 | 11 |
| s_wrong_object | 36 | 0 | 3 | 0.9722 | 1 | 0.6944 | 1 | 12 |
| s_halo | 36 | 0 | 27 | 0.75 | 0.8056 | 0.6667 | 9 | 19 |
| s_endpoint_extend | 36 | 18 | 8 | 0.8056 | 0.9722 | 0.7222 | 13 | 4 |

**Local accuracy by tile index**

| tile | n | GT gap | GT thickness | Q1 acc | Q1C acc | Q2 acc |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 60 | 0 | 7 | 0.9 | 1 | 0.8667 |
| 2 | 60 | 27 | 22 | 0.7833 | 0.9833 | 0.6 |
| 3 | 60 | 28 | 23 | 0.8833 | 0.9 | 0.6667 |
| 4 | 60 | 29 | 15 | 0.65 | 0.9167 | 0.7167 |
| 5 | 60 | 0 | 12 | 0.9333 | 1 | 0.6333 |
| 6 | 60 | 0 | 13 | 1 | 0.9833 | 0.65 |

**Q1 confusion** (rows = gold gap?, cols = pred)

| gold gap? | yes | no | unclear | invalid |
| --- | --- | --- | --- | --- |
| yes | 57 | 27 | 0 | 0 |
| no | 24 | 252 | 0 | 0 |

**Q2 confusion** (rows = gold thickness anomaly?, cols = pred)

| gold anomaly? | yes | no | unclear | invalid |
| --- | --- | --- | --- | --- |
| yes | 30 | 62 | 0 | 0 |
| no | 50 | 218 | 0 | 0 |

## 2. Global aggregation (n=60 candidates; GT complete_after = 6/60)

| method / rule | n | acc | bal.acc | TPR | TNR | pred yes | pred unclear | Wilson 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| two-scale rule, Q1 only: all interior tiles has_gap=no | 60 | 0.7 | 0.6852 | 0.6667 | 0.7037 | 20 | 0 | [0.575, 0.801] |
| two-scale rule, Q1C count only: all interior tiles n_pieces=1 | 60 | 0.9167 | 0.5833 | 0.1667 | 1 | 1 | 0 | [0.819, 0.964] |
| two-scale rule, Q1+Q2: Q1 all no AND Q2 all no | 60 | 0.9167 | 0.6574 | 0.3333 | 0.9815 | 3 | 0 | [0.819, 0.964] |
| two-scale rule, OR(binary,count) gap | 60 | 0.9167 | 0.5833 | 0.1667 | 1 | 1 | 0 | [0.819, 0.964] |
| two-scale rule, AND(binary,count) gap | 60 | 0.9167 | 0.6574 | 0.3333 | 0.9815 | 3 | 0 | [0.819, 0.964] |
| has_gap rule (any interior tile says gap) | 60 | 0.6333 | 0.5521 | 0.6875 | 0.4167 | 40 | 0 | [0.507, 0.744] |
| always-incomplete baseline | 60 | 0.9 | 0.5 | 0 | 1 | 0 | 0 |  |
| high-res global single-shot S2 after_complete (node 24) | 60 | 0.4 | 0.2963 | 0.1667 | 0.4259 | 32 | 0 | [0.286, 0.526] |
| high-res global single-shot S2 has_gap (node 24) | 60 | 0.3333 | 0.3646 | 0.3125 | 0.4167 | 22 | 0 | [0.227, 0.459] |
| LLM global verification over local verdict list | 60 | 0.8167 | 0.6759 | 0.5 | 0.8519 | 11 | 0 | [0.701, 0.894] |

**Global rule by family**

| family | n | GT complete | pred complete Q1 only | pred complete Q1+Q2 | pred complete Q1C count | acc (Q1+Q2 rule) | pred gap (Q1) | GT gap | Q2 patterns |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s_complete | 6 | 6 | 4 | 2 | 1 | 0.3333 | 2 | 0 | {'no|no|no|no|no|no': 2, 'no|no|no|yes|no|yes': 1, 'no|no|no|no|yes|no': 1, 'no|no|yes|yes|no|no': 1, 'no|yes|no|yes|yes|no': 1} |
| s_current | 6 | 0 | 0 | 0 | 0 | 1 | 6 | 6 | {'no|no|no|no|no|no': 1, 'no|no|no|no|no|yes': 1, 'no|no|no|no|yes|no': 2, 'no|no|no|yes|no|no': 1, 'no|yes|no|no|no|no': 1} |
| s_one_px | 6 | 0 | 0 | 0 | 0 | 1 | 6 | 6 | {'no|no|no|no|no|no': 1, 'no|no|no|no|no|yes': 1, 'no|no|no|no|yes|no': 2, 'no|no|no|yes|no|no': 1, 'no|yes|no|no|no|no': 1} |
| s_one_gap | 6 | 0 | 0 | 0 | 0 | 1 | 6 | 6 | {'no|no|no|no|no|no': 2, 'no|no|no|no|no|yes': 1, 'no|no|no|no|yes|no': 2, 'no|no|no|yes|no|no': 1} |
| s_ten_wrong | 6 | 0 | 0 | 0 | 0 | 1 | 6 | 6 | {'no|no|no|no|no|no': 1, 'no|no|no|no|no|yes': 1, 'no|no|no|no|yes|no': 2, 'no|no|no|yes|no|no': 1, 'no|yes|no|no|yes|no': 1} |
| s_thin_bridge | 6 | 0 | 4 | 1 | 0 | 0.8333 | 2 | 6 | {'no|no|no|no|no|no': 1, 'no|no|no|no|no|yes': 1, 'no|no|no|no|yes|no': 1, 'no|no|no|yes|no|no': 1, 'no|yes|no|no|no|no': 1, 'no|no|no|yes|yes|no': 1} |
| s_wrong_shape | 6 | 0 | 5 | 0 | 0 | 1 | 1 | 6 | {'no|no|no|yes|no|no': 2, 'no|no|no|yes|no|yes': 1, 'no|yes|no|no|yes|no': 1, 'no|no|yes|yes|no|no': 1, 'no|yes|no|yes|yes|no': 1} |
| s_wrong_object | 6 | 0 | 6 | 0 | 0 | 1 | 0 | 6 | {'no|no|yes|no|no|no': 1, 'yes|no|no|no|no|yes': 1, 'no|yes|no|no|no|no': 1, 'yes|yes|yes|yes|no|no': 1, 'yes|yes|yes|no|no|no': 1, 'no|no|no|no|yes|no': 1} |
| s_halo | 6 | 0 | 1 | 0 | 0 | 1 | 5 | 0 | {'no|no|yes|yes|no|no': 1, 'no|yes|yes|yes|no|yes': 1, 'no|yes|yes|yes|yes|no': 1, 'no|yes|yes|yes|no|no': 3} |
| s_endpoint_extend | 6 | 0 | 0 | 0 | 0 | 1 | 6 | 6 | {'no|no|no|no|no|no': 3, 'no|no|no|no|yes|no': 1, 'no|no|no|yes|no|yes': 1, 'no|yes|no|no|no|no': 1} |

**High-res global single-shot S2 (node 24) by family**

| family | n | after_complete acc | after_complete yes | GT complete |
| --- | --- | --- | --- | --- |
| s_complete | 6 | 0.1667 | 1 | 6 |
| s_current | 6 | 0 | 6 | 0 |
| s_one_px | 6 | 0 | 6 | 0 |
| s_one_gap | 6 | 0.3333 | 4 | 0 |
| s_ten_wrong | 6 | 0.1667 | 5 | 0 |
| s_thin_bridge | 6 | 0.6667 | 2 | 0 |
| s_wrong_shape | 6 | 0.8333 | 1 | 0 |
| s_wrong_object | 6 | 0.3333 | 4 | 0 |
| s_halo | 6 | 0.8333 | 1 | 0 |
| s_endpoint_extend | 6 | 0.6667 | 2 | 0 |

**Global rule by case / AFTER position**

| case | n | GT complete | pred complete (Q1+Q2) | correct |
| --- | --- | --- | --- | --- |
| c920720 | 10 | 1 | 2 | 9 |
| c920729 | 10 | 1 | 0 | 9 |
| c920738 | 10 | 1 | 0 | 9 |
| c920747 | 10 | 1 | 0 | 9 |
| c920756 | 10 | 1 | 1 | 10 |
| c920765 | 10 | 1 | 0 | 9 |
| AFTER position | n | GT complete | pred complete | acc |
| --- | --- | --- | --- | --- |
| top | 30 | 3 | 2 | 0.9 |
| bottom | 30 | 3 | 1 | 0.9333 |

Paired comparison, Q1+Q2 rule vs single-shot S2 after_complete: {"rule_only": 33, "single_only": 2, "both_correct": 22, "neither": 3}
 (exact McNemar two-sided p = 0.0; descriptive only, n=60 candidates not i.i.d.)


### 2.1 after-state 5-class (derived from local verdicts)

5-class accuracy: **0.2667** (n=60); predicted wrong_object: 0.  Derived mapping: complete = Q1+Q2 rule; all interior continuous & Q2 flagged = complete_with_extra; gap & Q2 flagged = incomplete_with_extra; gap only = incomplete_gap.

| gold \ pred | complete | complete_with_extra | incomplete_gap | incomplete_with_extra | wrong_object | unclear |
| --- | --- | --- | --- | --- | --- | --- |
| complete | 2 | 2 | 0 | 2 | 0 | 0 |
| complete_with_extra | 0 | 1 | 0 | 5 | 0 | 0 |
| incomplete_gap | 1 | 3 | 4 | 16 | 0 | 0 |
| incomplete_with_extra | 0 | 5 | 4 | 9 | 0 | 0 |
| wrong_object | 0 | 6 | 0 | 0 | 0 | 0 |
| unclear | 0 | 0 | 0 | 0 | 0 | 0 |

Per-GT-state recall: {"complete": {"n": 6, "correct": 2, "recall": 0.3333}, "complete_with_extra": {"n": 6, "correct": 1, "recall": 0.1667}, "incomplete_gap": {"n": 24, "correct": 4, "recall": 0.1667}, "incomplete_with_extra": {"n": 18, "correct": 9, "recall": 0.5}, "wrong_object": {"n": 6, "correct": 0, "recall": 0.0}}

## 3. LLM global verification (local verdict list only; no image, no GT)

n=60; global_object_complete acc=0.8167, balanced=0.6759, TPR=0.5, TNR=0.8519; global_after_state acc=0.4333; consistency={"yes": 11, "no": 49}

| family | n | global complete yes | GT complete | acc complete | acc state |
| --- | --- | --- | --- | --- | --- |
| s_complete | 6 | 3 | 6 | 0.5 | 0.5 |
| s_current | 6 | 0 | 0 | 1 | 1 |
| s_one_px | 6 | 0 | 0 | 1 | 1 |
| s_one_gap | 6 | 2 | 0 | 0.6667 | 0.6667 |
| s_ten_wrong | 6 | 0 | 0 | 1 | 0 |
| s_thin_bridge | 6 | 3 | 0 | 0.5 | 0.5 |
| s_wrong_shape | 6 | 1 | 0 | 0.8333 | 0.6667 |
| s_wrong_object | 6 | 2 | 0 | 0.6667 | 0 |
| s_halo | 6 | 0 | 0 | 1 | 0 |
| s_endpoint_extend | 6 | 0 | 0 | 1 | 0 |

**LLM global prompt template**

```text
You are the GLOBAL verification step in a two-scale inspection of one candidate edit to a synthetic line chart.

The target is ONE curve (run A) spanning the whole x axis. A local vision model inspected the AFTER state in {k} overlapping zoomed tiles. Together the tiles cover the whole target: tile i covers x in [x0, x1] data units, and neighbouring tiles overlap by {overlap} units. In each tile the local model answered two single questions about ONLY that tile:
- has_gap: is the magenta target trace interrupted by a gap inside that tile? (yes = the trace stops and restarts inside the tile, leaving an empty stretch; no = unbroken or a natural endpoint only)
- thickness_anomaly: is the magenta stroke TOO THICK or TOO THIN anywhere in that tile, compared with a normal clean thin stroke?

The local verdicts were:
{verdict_list}

Tiles T1 and T6 contain the curve's natural left/right endpoints; tiles T2-T5 are interior tiles (for a continuous trace they have ink on both borders).

You cannot see the image; use only this local evidence. The target curve is a single continuous stroke over the whole x range, and the {k} tiles cover all of it.

Judge the GLOBAL state of the whole AFTER candidate:
- global_object_complete: "yes" if the whole target curve is complete and clean (all of the target curve present, no gaps, no extra ink), "no" if the local evidence shows it is not, "unclear" if the local evidence cannot decide.
- global_after_state: one of "complete", "complete_with_extra", "incomplete_gap", "incomplete_with_extra", "wrong_object", "unclear".
- local_verdicts_consistent: "yes" if the local verdicts are mutually consistent and form a coherent whole-curve picture, "no" if they conflict, "unclear" otherwise.

Return ONLY one JSON object, no markdown:
{{"global_object_complete": "yes|no|unclear", "global_after_state": "complete|complete_with_extra|incomplete_gap|incomplete_with_extra|wrong_object|unclear", "local_verdicts_consistent": "yes|no|unclear"}}
```


## 4. Errors / discordant candidates

n candidates with at least one wrong global field (Q1+Q2 rule, gap, state) = 44

| item | GT state | complete_after | Q1 has_gap t1..t6 | Q1C n_pieces t1..t6 | Q2 thickness t1..t6 | pred complete | pred gap | pred state | C/G/S |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| c920720__s_ten_wrong | incomplete_with_extra | False | no|yes|yes|no|no|no |  | no|no|no|no|no|no | False | True | incomplete_gap | C/G/x |
| c920720__s_thin_bridge | incomplete_gap | False | no|no|no|no|no|no |  | no|no|no|no|no|no | True | False | complete | x/x/x |
| c920720__s_wrong_object | wrong_object | False | no|no|no|no|no|no |  | no|no|yes|no|no|no | False | False | complete_with_extra | C/x/x |
| c920720__s_halo | complete_with_extra | False | no|no|yes|no|no|no |  | no|no|yes|yes|no|no | False | True | incomplete_with_extra | C/x/x |
| c920720__s_endpoint_extend | incomplete_with_extra | False | no|yes|yes|no|no|no |  | no|no|no|no|no|no | False | True | incomplete_gap | C/G/x |
| c920729__s_complete | complete | True | no|yes|no|no|no|no |  | no|no|no|yes|no|yes | False | True | incomplete_with_extra | x/x/x |
| c920729__s_current | incomplete_gap | False | no|yes|yes|yes|no|no |  | no|no|no|no|no|yes | False | True | incomplete_with_extra | C/G/x |
| c920729__s_one_px | incomplete_gap | False | yes|yes|yes|yes|no|no |  | no|no|no|no|no|yes | False | True | incomplete_with_extra | C/G/x |
| c920729__s_one_gap | incomplete_gap | False | no|yes|yes|yes|no|no |  | no|no|no|no|no|yes | False | True | incomplete_with_extra | C/G/x |
| c920729__s_thin_bridge | incomplete_gap | False | yes|no|no|no|no|no |  | no|no|no|no|no|yes | False | False | complete_with_extra | C/x/x |
| c920729__s_wrong_shape | incomplete_with_extra | False | no|no|no|no|no|no |  | no|no|no|yes|no|yes | False | False | complete_with_extra | C/x/x |
| c920729__s_wrong_object | wrong_object | False | no|no|no|no|no|no |  | yes|no|no|no|no|yes | False | False | complete_with_extra | C/x/x |
| c920729__s_halo | complete_with_extra | False | yes|yes|no|yes|no|no |  | no|yes|yes|yes|no|yes | False | True | incomplete_with_extra | C/x/x |
| c920729__s_endpoint_extend | incomplete_with_extra | False | yes|yes|yes|yes|no|no |  | no|no|no|no|no|no | False | True | incomplete_gap | C/G/x |
| c920738__s_complete | complete | True | no|no|no|no|no|no |  | no|no|no|no|yes|no | False | False | complete_with_extra | x/G/x |
| c920738__s_current | incomplete_gap | False | no|no|yes|yes|no|no |  | no|no|no|no|yes|no | False | True | incomplete_with_extra | C/G/x |
| c920738__s_one_px | incomplete_gap | False | no|no|yes|yes|no|no |  | no|no|no|no|yes|no | False | True | incomplete_with_extra | C/G/x |
| c920738__s_one_gap | incomplete_gap | False | no|no|no|yes|no|no |  | no|no|no|no|yes|no | False | True | incomplete_with_extra | C/G/x |
| c920738__s_thin_bridge | incomplete_gap | False | no|no|no|no|no|no |  | no|no|no|no|yes|no | False | False | complete_with_extra | C/x/x |
| c920738__s_wrong_shape | incomplete_with_extra | False | no|no|no|no|no|no |  | no|yes|no|no|yes|no | False | False | complete_with_extra | C/x/x |
| c920738__s_wrong_object | wrong_object | False | no|no|no|no|no|no |  | no|yes|no|no|no|no | False | False | complete_with_extra | C/x/x |
| c920747__s_complete | complete | True | no|no|yes|no|no|no |  | no|no|yes|yes|no|no | False | True | incomplete_with_extra | x/x/x |
| c920747__s_current | incomplete_gap | False | no|yes|yes|no|no|no |  | no|no|no|yes|no|no | False | True | incomplete_with_extra | C/G/x |
| c920747__s_one_px | incomplete_gap | False | no|yes|yes|no|no|no |  | no|no|no|yes|no|no | False | True | incomplete_with_extra | C/G/x |
| c920747__s_one_gap | incomplete_gap | False | no|no|yes|no|no|no |  | no|no|no|yes|no|no | False | True | incomplete_with_extra | C/G/x |
| c920747__s_thin_bridge | incomplete_gap | False | no|no|yes|no|no|no |  | no|no|no|yes|no|no | False | True | incomplete_with_extra | C/G/x |
| c920747__s_wrong_shape | incomplete_with_extra | False | no|no|no|no|no|no |  | no|no|yes|yes|no|no | False | False | complete_with_extra | C/x/x |
| c920747__s_wrong_object | wrong_object | False | yes|no|no|no|no|no |  | yes|yes|yes|yes|no|no | False | False | complete_with_extra | C/x/x |
| c920747__s_halo | complete_with_extra | False | no|yes|yes|no|no|no |  | no|yes|yes|yes|no|no | False | True | incomplete_with_extra | C/x/x |
| c920756__s_current | incomplete_gap | False | no|yes|yes|no|no|no |  | no|yes|no|no|no|no | False | True | incomplete_with_extra | C/G/x |
| c920756__s_one_px | incomplete_gap | False | no|yes|yes|no|no|no |  | no|yes|no|no|no|no | False | True | incomplete_with_extra | C/G/x |
| c920756__s_thin_bridge | incomplete_gap | False | no|no|no|no|no|no |  | no|yes|no|no|no|no | False | False | complete_with_extra | C/x/x |
| c920756__s_wrong_shape | incomplete_with_extra | False | no|no|no|no|no|no |  | no|no|no|yes|no|no | False | False | complete_with_extra | C/x/x |
| c920756__s_wrong_object | wrong_object | False | no|no|no|no|no|no |  | yes|yes|yes|no|no|no | False | False | complete_with_extra | C/x/x |
| c920756__s_halo | complete_with_extra | False | no|no|yes|no|no|no |  | no|yes|yes|yes|no|no | False | True | incomplete_with_extra | C/x/x |
| c920765__s_complete | complete | True | no|no|no|no|no|no |  | no|yes|no|yes|yes|no | False | False | complete_with_extra | x/G/x |
| c920765__s_current | incomplete_gap | False | no|yes|yes|no|no|no |  | no|no|no|no|yes|no | False | True | incomplete_with_extra | C/G/x |
| c920765__s_one_px | incomplete_gap | False | no|yes|yes|no|no|no |  | no|no|no|no|yes|no | False | True | incomplete_with_extra | C/G/x |
| c920765__s_one_gap | incomplete_gap | False | no|yes|no|no|no|no |  | no|no|no|no|yes|no | False | True | incomplete_with_extra | C/G/x |
| c920765__s_thin_bridge | incomplete_gap | False | no|no|yes|no|no|no |  | no|no|no|yes|yes|no | False | True | incomplete_with_extra | C/G/x |
| c920765__s_wrong_shape | incomplete_with_extra | False | no|no|no|no|no|no |  | no|yes|no|yes|yes|no | False | False | complete_with_extra | C/x/x |
| c920765__s_wrong_object | wrong_object | False | no|no|no|no|no|no |  | no|no|no|no|yes|no | False | False | complete_with_extra | C/x/x |
| c920765__s_halo | complete_with_extra | False | no|yes|yes|no|no|no |  | no|yes|yes|yes|no|no | False | True | incomplete_with_extra | C/x/x |
| c920765__s_endpoint_extend | incomplete_with_extra | False | no|yes|yes|no|no|no |  | no|no|no|no|no|no | False | True | incomplete_gap | C/G/x |

n tile-level errors (Q1 binary or Q2 wrong) = 151; n tiles both correct = 209 / 360

| item | tile | GT cont | GT thick | Q1 | Q1C | Q2 | max missing run px | GT fp px | GT thin cols | loc med th | loc max th |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| c920720__s_complete | 2 | True | True | no | 1 | no | 0 | 0 | 0 | 4.0 | 5.0 |
| c920720__s_current | 3 | False | True | yes | 2 | no | 76 | 0 | 0 | 4.0 | 4.0 |
| c920720__s_current | 4 | False | False | no | 2 | no | 76 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_one_px | 2 | False | False | no | 2 | no | 75 | 0 | 1 | 3.0 | 4.0 |
| c920720__s_one_px | 3 | False | True | yes | 2 | no | 76 | 0 | 0 | 4.0 | 4.0 |
| c920720__s_one_px | 4 | False | False | no | 2 | no | 76 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_one_gap | 2 | True | True | no | 1 | no | 0 | 0 | 0 | 4.0 | 5.0 |
| c920720__s_one_gap | 3 | False | True | yes | 2 | no | 76 | 0 | 0 | 4.0 | 4.0 |
| c920720__s_one_gap | 4 | False | False | no | 2 | no | 76 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_ten_wrong | 3 | False | True | yes | 2 | no | 76 | 0 | 0 | 4.0 | 4.0 |
| c920720__s_ten_wrong | 4 | False | False | no | 2 | no | 76 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_ten_wrong | 5 | True | True | no | 1 | no | 0 | 10 | 0 | 3.0 | 8.0 |
| c920720__s_thin_bridge | 2 | True | True | no | 1 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920720__s_thin_bridge | 3 | True | True | no | 1 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920720__s_thin_bridge | 4 | True | True | no | 2 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920720__s_wrong_shape | 1 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_wrong_shape | 4 | True | False | yes | 1 | yes | 0 | 356 | 0 | 5.0 | 6.0 |
| c920720__s_wrong_shape | 5 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_wrong_shape | 6 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_wrong_object | 3 | True | False | no | 1 | yes | 0 | 513 | 0 | 4.0 | 5.0 |
| c920720__s_halo | 1 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_halo | 2 | True | True | no | 1 | no | 0 | 824 | 0 | 12.0 | 16.0 |
| c920720__s_halo | 3 | True | True | yes | 2 | yes | 0 | 698 | 0 | 9.0 | 15.0 |
| c920720__s_halo | 5 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_halo | 6 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_endpoint_extend | 3 | False | True | yes | 2 | no | 76 | 0 | 0 | 4.0 | 4.0 |
| c920720__s_endpoint_extend | 4 | False | False | no | 2 | no | 76 | 0 | 0 | 3.0 | 4.0 |
| c920720__s_endpoint_extend | 6 | True | True | no | 1 | no | 0 | 145 | 0 | 4.0 | 6.0 |
| c920729__s_complete | 2 | True | False | yes | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_complete | 4 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_complete | 6 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_current | 6 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_one_px | 1 | True | False | yes | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_one_px | 6 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_one_gap | 2 | True | False | yes | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_one_gap | 6 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_ten_wrong | 1 | True | False | yes | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_ten_wrong | 5 | True | True | no | 1 | no | 0 | 10 | 0 | 3.0 | 9.0 |
| c920729__s_ten_wrong | 6 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_thin_bridge | 1 | True | False | yes | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_thin_bridge | 2 | True | True | no | 1 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920729__s_thin_bridge | 3 | True | True | no | 1 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920729__s_thin_bridge | 4 | True | True | no | 1 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920729__s_thin_bridge | 6 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_wrong_shape | 2 | True | True | no | 1 | no | 0 | 225 | 0 | 5.0 | 6.0 |
| c920729__s_wrong_shape | 3 | True | True | no | 1 | no | 0 | 192 | 0 | 5.0 | 6.0 |
| c920729__s_wrong_shape | 6 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_wrong_object | 6 | True | False | no | 1 | yes | 2 | 286 | 1 | 4.0 | 4.0 |
| c920729__s_halo | 1 | True | False | yes | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_halo | 2 | True | True | yes | 3 | yes | 0 | 766 | 0 | 12.0 | 14.0 |
| c920729__s_halo | 4 | True | True | yes | 1 | yes | 0 | 528 | 0 | 9.0 | 10.0 |
| c920729__s_halo | 6 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_endpoint_extend | 1 | True | False | yes | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920729__s_endpoint_extend | 6 | True | True | no | 1 | no | 0 | 153 | 0 | 3.0 | 6.0 |
| c920738__s_complete | 3 | True | True | no | 1 | no | 0 | 0 | 0 | 4.0 | 4.0 |
| c920738__s_complete | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_current | 2 | False | False | no | 2 | no | 75 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_current | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_one_px | 2 | False | False | no | 2 | no | 75 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_one_px | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_one_gap | 2 | False | False | no | 2 | no | 75 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_one_gap | 3 | True | True | no | 1 | no | 0 | 0 | 0 | 4.0 | 4.0 |
| c920738__s_one_gap | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_ten_wrong | 2 | False | False | no | 2 | no | 75 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_ten_wrong | 5 | True | True | yes | 1 | yes | 0 | 10 | 0 | 3.0 | 8.0 |
| c920738__s_thin_bridge | 2 | True | True | no | 1 | no | 0 | 0 | 75 | 2.0 | 4.0 |
| c920738__s_thin_bridge | 3 | True | True | no | 1 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920738__s_thin_bridge | 4 | True | True | no | 3 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920738__s_thin_bridge | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_wrong_shape | 3 | True | True | no | 1 | no | 0 | 146 | 0 | 5.0 | 6.0 |
| c920738__s_wrong_shape | 4 | True | True | no | 1 | no | 0 | 177 | 0 | 5.0 | 6.0 |
| c920738__s_wrong_shape | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_wrong_object | 2 | True | False | no | 1 | yes | 0 | 488 | 0 | 4.0 | 5.0 |
| c920738__s_halo | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_endpoint_extend | 2 | False | False | no | 2 | no | 75 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_endpoint_extend | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920738__s_endpoint_extend | 6 | True | True | no | 1 | no | 0 | 146 | 0 | 3.0 | 6.0 |
| c920747__s_complete | 3 | True | False | yes | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_complete | 4 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_current | 2 | False | True | yes | 2 | no | 76 | 0 | 0 | 4.0 | 4.0 |
| c920747__s_current | 4 | False | False | no | 2 | yes | 76 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_one_px | 2 | False | True | yes | 2 | no | 76 | 0 | 0 | 4.0 | 4.0 |
| c920747__s_one_px | 4 | False | False | no | 2 | yes | 75 | 0 | 1 | 3.0 | 4.0 |
| c920747__s_one_gap | 2 | False | True | no | 2 | no | 76 | 0 | 0 | 4.0 | 4.0 |
| c920747__s_one_gap | 4 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_ten_wrong | 2 | False | True | yes | 2 | no | 76 | 0 | 0 | 4.0 | 4.0 |
| c920747__s_ten_wrong | 4 | False | False | no | 2 | yes | 76 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_ten_wrong | 5 | True | True | yes | 1 | no | 0 | 10 | 0 | 3.0 | 9.0 |
| c920747__s_thin_bridge | 2 | True | True | no | 1 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920747__s_thin_bridge | 3 | True | True | yes | 1 | no | 0 | 0 | 75 | 2.0 | 4.0 |
| c920747__s_wrong_shape | 1 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_wrong_shape | 3 | True | False | no | 1 | yes | 0 | 190 | 0 | 5.0 | 6.0 |
| c920747__s_wrong_shape | 4 | True | False | no | 1 | yes | 0 | 322 | 0 | 5.0 | 6.0 |
| c920747__s_wrong_shape | 5 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_wrong_shape | 6 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_wrong_object | 1 | True | False | yes | 1 | yes | 0 | 433 | 0 | 4.0 | 5.0 |
| c920747__s_wrong_object | 2 | True | False | no | 1 | yes | 0 | 480 | 0 | 4.0 | 4.0 |
| c920747__s_wrong_object | 3 | True | False | no | 1 | yes | 0 | 522 | 0 | 4.0 | 5.0 |
| c920747__s_wrong_object | 4 | True | False | no | 1 | yes | 0 | 610 | 0 | 4.0 | 5.0 |
| c920747__s_halo | 1 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_halo | 2 | True | True | yes | 1 | yes | 0 | 668 | 0 | 10.0 | 15.0 |
| c920747__s_halo | 3 | True | True | yes |  | yes | 0 | 516 | 0 | 9.0 | 10.0 |
| c920747__s_halo | 5 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_halo | 6 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920747__s_endpoint_extend | 2 | False | True | no | 2 | no | 76 | 0 | 0 | 4.0 | 4.0 |
| c920747__s_endpoint_extend | 4 | False | False | no | 2 | yes | 76 | 0 | 0 | 3.0 | 4.0 |
| c920756__s_current | 2 | False | False | yes | 2 | yes | 76 | 0 | 0 | 3.0 | 4.0 |
| c920756__s_current | 4 | False | False | no | 2 | no | 76 | 0 | 0 | 3.0 | 4.0 |
| c920756__s_one_px | 2 | False | False | yes | 2 | yes | 75 | 0 | 1 | 3.0 | 4.0 |
| c920756__s_one_px | 4 | False | False | no | 2 | no | 76 | 0 | 0 | 3.0 | 4.0 |
| c920756__s_one_gap | 4 | False | False | no | 2 | no | 76 | 0 | 0 | 3.0 | 4.0 |
| c920756__s_ten_wrong | 2 | False | False | yes | 2 | yes | 76 | 0 | 0 | 3.0 | 4.0 |
| c920756__s_ten_wrong | 4 | False | False | no | 2 | no | 76 | 0 | 0 | 3.0 | 4.0 |
| c920756__s_ten_wrong | 5 | True | True | yes | 1 | yes | 0 | 10 | 0 | 3.0 | 8.0 |
| c920756__s_thin_bridge | 3 | True | True | no | 1 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920756__s_thin_bridge | 4 | True | True | no | 1 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920756__s_wrong_shape | 2 | True | True | no | 1 | no | 0 | 340 | 0 | 5.0 | 6.0 |
| c920756__s_wrong_shape | 3 | True | True | no | 1 | no | 0 | 347 | 0 | 5.0 | 6.0 |
| c920756__s_wrong_object | 1 | True | False | no | 1 | yes | 0 | 410 | 0 | 4.0 | 5.0 |
| c920756__s_wrong_object | 2 | True | False | no | 1 | yes | 0 | 532 | 0 | 4.0 | 5.0 |
| c920756__s_wrong_object | 6 | True | True | no | 1 | no | 2 | 264 | 0 | 3.0 | 4.0 |
| c920756__s_halo | 3 | True | True | yes | 3 | yes | 0 | 593 | 0 | 9.0 | 13.0 |
| c920756__s_endpoint_extend | 2 | False | False | yes | 2 | yes | 76 | 0 | 0 | 3.0 | 4.0 |
| c920756__s_endpoint_extend | 4 | False | False | no | 2 | no | 76 | 0 | 0 | 3.0 | 4.0 |
| c920756__s_endpoint_extend | 6 | True | True | no | 1 | no | 0 | 146 | 0 | 3.0 | 6.0 |
| c920765__s_complete | 2 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_complete | 4 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_complete | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_current | 4 | False | False | no | 2 | no | 75 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_current | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_one_px | 4 | False | False | no | 2 | no | 75 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_one_px | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_one_gap | 4 | False | False | no | 2 | no | 75 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_one_gap | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_ten_wrong | 4 | False | False | no | 2 | no | 75 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_ten_wrong | 5 | True | True | yes | 1 | yes | 0 | 10 | 0 | 3.0 | 8.0 |
| c920765__s_thin_bridge | 2 | True | True | no | 1 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920765__s_thin_bridge | 3 | True | True | yes | 2 | no | 0 | 0 | 76 | 2.0 | 4.0 |
| c920765__s_thin_bridge | 5 | True | False | no | 1 | yes | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_wrong_shape | 1 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_wrong_shape | 2 | True | False | no | 1 | yes | 0 | 179 | 0 | 5.0 | 6.0 |
| c920765__s_wrong_shape | 4 | True | False | no | 1 | yes | 0 | 184 | 0 | 5.0 | 6.0 |
| c920765__s_wrong_shape | 6 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_wrong_object | 5 | True | False | no | 1 | yes | 0 | 410 | 0 | 4.0 | 4.0 |
| c920765__s_halo | 1 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_halo | 2 | True | True | yes | 1 | yes | 0 | 528 | 0 | 9.0 | 10.0 |
| c920765__s_halo | 3 | True | True | yes | 3 | yes | 0 | 764 | 0 | 11.0 | 15.0 |
| c920765__s_halo | 5 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_halo | 6 | True | True | no | 1 | no | 0 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_endpoint_extend | 4 | False | False | no | 2 | no | 75 | 0 | 0 | 3.0 | 4.0 |
| c920765__s_endpoint_extend | 6 | True | True | no | 1 | no | 0 | 149 | 0 | 3.0 | 6.0 |

## 5. Prompt texts

**Q1 (has_gap)**

```text
This image is ONE zoomed local tile (4x) from the AFTER state of a synthetic line chart. The magenta trace is the candidate target curve; white is empty background. Is the magenta trace interrupted by a gap inside this image? Return JSON: {"has_gap": "yes" or "no"}
```

**Q1C (n_pieces)**

```text
How many separate magenta curve pieces are visible in this image? Count pieces that are separated by white space. Return JSON: {"n_pieces": integer}
```

**Q2 (thickness_anomaly)**

```text
This image is ONE zoomed local tile (4x) from the AFTER state of a synthetic line chart. The magenta trace is the candidate target curve; white is empty background. Compare the stroke thickness with a normal clean thin curve. Is the stroke TOO THICK or TOO THIN anywhere in this image? Return JSON: {"thickness_anomaly": "yes" or "no"}
```

