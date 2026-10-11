# Tolerance sensitivity

Generated from `pipeline/reports/eval-tolerance-sweep.json` on 2026-10-10T03:51:39. Every number is read from that file; none is typed in.

SENSITIVITY ANALYSIS. The published tolerance is unchanged; this reports what the table would say at other values. The deliverable is whether the ordering survives, not which tolerance is best.

The published tolerance is **15 words** and this phase does not change it. Frozen artifacts untouched: **True**. Recomputation reproduces the partial sweep already stored in each scored file: **True**.

## Tolerance 5 words

| configuration | placed | P | R | F1 | R, of 420 | dev P | test P | median err |
|---|---|---|---|---|---|---|---|---|
| `placer_control` | 281 | 39.5 | 39.5 | 39.5 | 26.4 | 44.4 | 34.3 | 26 |
| `all_matched` | 281 | 26.3 | 26.3 | 26.3 | 17.6 | 31.9 | 20.4 | 47 |
| `qwen32b` | 196 | 31.6 | 22.1 | 26.0 | 14.8 | 36.2 | 25.0 | 33.0 |
| `qwen32b_quote` | 170 | 41.2 | 24.9 | 31.0 | 16.7 | 41.0 | 41.3 | 10.0 |
| `qwen32b_quote15` | 188 | 36.2 | 24.2 | 29.0 | 16.2 | 36.2 | 36.1 | 13.0 |
| `qwen32b_quote15ne` | 195 | 36.4 | 25.3 | 29.8 | 16.9 | 35.1 | 38.1 | 15 |

## Tolerance 10 words

| configuration | placed | P | R | F1 | R, of 420 | dev P | test P | median err |
|---|---|---|---|---|---|---|---|---|
| `placer_control` | 281 | 43.8 | 43.8 | 43.8 | 29.3 | 46.5 | 40.9 | 26 |
| `all_matched` | 281 | 29.5 | 29.5 | 29.5 | 19.8 | 35.4 | 23.4 | 47 |
| `qwen32b` | 196 | 36.2 | 25.3 | 29.8 | 16.9 | 40.5 | 30.0 | 33.0 |
| `qwen32b_quote` | 170 | 50.6 | 30.6 | 38.1 | 20.5 | 52.6 | 48.0 | 10.0 |
| `qwen32b_quote15` | 188 | 42.5 | 28.5 | 34.1 | 19.1 | 43.8 | 41.0 | 13.0 |
| `qwen32b_quote15ne` | 195 | 44.6 | 31.0 | 36.5 | 20.7 | 45.1 | 44.0 | 15 |

## Tolerance 15 words  *(published)*

| configuration | placed | P | R | F1 | R, of 420 | dev P | test P | median err |
|---|---|---|---|---|---|---|---|---|
| `placer_control` | 281 | 47.0 | 47.0 | 47.0 | 31.4 | 50.7 | 43.1 | 26 |
| `all_matched` | 281 | 33.1 | 33.1 | 33.1 | 22.1 | 38.9 | 27.0 | 47 |
| `qwen32b` | 196 | 39.8 | 27.8 | 32.7 | 18.6 | 44.0 | 33.8 | 33.0 |
| `qwen32b_quote` | 170 | 54.7 | 33.1 | 41.2 | 22.1 | 54.7 | 54.7 | 10.0 |
| `qwen32b_quote15` | 188 | 53.7 | 35.9 | 43.1 | 24.1 | 56.2 | 50.6 | 13.0 |
| `qwen32b_quote15ne` | 195 | 51.3 | 35.6 | 42.0 | 23.8 | 50.4 | 52.4 | 15 |

## Tolerance 25 words

| configuration | placed | P | R | F1 | R, of 420 | dev P | test P | median err |
|---|---|---|---|---|---|---|---|---|
| `placer_control` | 281 | 49.8 | 49.8 | 49.8 | 33.3 | 55.6 | 43.8 | 26 |
| `all_matched` | 281 | 38.8 | 38.8 | 38.8 | 25.9 | 45.1 | 32.1 | 47 |
| `qwen32b` | 196 | 43.9 | 30.6 | 36.1 | 20.5 | 48.3 | 37.5 | 33.0 |
| `qwen32b_quote` | 170 | 63.5 | 38.4 | 47.9 | 25.7 | 62.1 | 65.3 | 10.0 |
| `qwen32b_quote15` | 188 | 62.8 | 42.0 | 50.3 | 28.1 | 65.7 | 59.0 | 13.0 |
| `qwen32b_quote15ne` | 195 | 59.0 | 40.9 | 48.3 | 27.4 | 59.5 | 58.3 | 15 |

## Tolerance 30 words

| configuration | placed | P | R | F1 | R, of 420 | dev P | test P | median err |
|---|---|---|---|---|---|---|---|---|
| `placer_control` | 281 | 52.7 | 52.7 | 52.7 | 35.2 | 59.7 | 45.3 | 26 |
| `all_matched` | 281 | 41.6 | 41.6 | 41.6 | 27.9 | 48.6 | 34.3 | 47 |
| `qwen32b` | 196 | 46.9 | 32.7 | 38.6 | 21.9 | 51.7 | 40.0 | 33.0 |
| `qwen32b_quote` | 170 | 67.1 | 40.6 | 50.5 | 27.1 | 65.3 | 69.3 | 10.0 |
| `qwen32b_quote15` | 188 | 66.5 | 44.5 | 53.3 | 29.8 | 68.6 | 63.9 | 13.0 |
| `qwen32b_quote15ne` | 195 | 61.0 | 42.4 | 50.0 | 28.3 | 62.2 | 59.5 | 15 |

## Tolerance 50 words

| configuration | placed | P | R | F1 | R, of 420 | dev P | test P | median err |
|---|---|---|---|---|---|---|---|---|
| `placer_control` | 281 | 59.8 | 59.8 | 59.8 | 40.0 | 66.7 | 52.5 | 26 |
| `all_matched` | 281 | 51.6 | 51.6 | 51.6 | 34.5 | 61.1 | 41.6 | 47 |
| `qwen32b` | 196 | 57.1 | 39.9 | 47.0 | 26.7 | 63.8 | 47.5 | 33.0 |
| `qwen32b_quote` | 170 | 75.3 | 45.6 | 56.8 | 30.5 | 76.8 | 73.3 | 10.0 |
| `qwen32b_quote15` | 188 | 75.0 | 50.2 | 60.1 | 33.6 | 81.0 | 67.5 | 13.0 |
| `qwen32b_quote15ne` | 195 | 68.7 | 47.7 | 56.3 | 31.9 | 72.1 | 64.3 | 15 |

## Does the ordering move

**Yes, and this matters more than the curve.** The ordering differs from the published one at:

- **5 words**, by_f1: `placer_control` > `qwen32b_quote` > `qwen32b_quote15ne` > `qwen32b_quote15` > `all_matched` > `qwen32b`
- **5 words**, by_recall: `placer_control` > `all_matched` > `qwen32b_quote15ne` > `qwen32b_quote` > `qwen32b_quote15` > `qwen32b`
- **5 words**, framework_by_f1: `qwen32b_quote` > `qwen32b_quote15ne` > `qwen32b_quote15` > `all_matched` > `qwen32b`
- **10 words**, by_f1: `placer_control` > `qwen32b_quote` > `qwen32b_quote15ne` > `qwen32b_quote15` > `qwen32b` > `all_matched`
- **10 words**, by_recall: `placer_control` > `qwen32b_quote15ne` > `qwen32b_quote` > `all_matched` > `qwen32b_quote15` > `qwen32b`
- **10 words**, framework_by_f1: `qwen32b_quote` > `qwen32b_quote15ne` > `qwen32b_quote15` > `qwen32b` > `all_matched`
- **25 words**, by_f1: `qwen32b_quote15` > `placer_control` > `qwen32b_quote15ne` > `qwen32b_quote` > `all_matched` > `qwen32b`
- **30 words**, by_f1: `qwen32b_quote15` > `placer_control` > `qwen32b_quote` > `qwen32b_quote15ne` > `all_matched` > `qwen32b`
- **30 words**, framework_by_f1: `qwen32b_quote15` > `qwen32b_quote` > `qwen32b_quote15ne` > `all_matched` > `qwen32b`
- **50 words**, by_f1: `qwen32b_quote15` > `placer_control` > `qwen32b_quote` > `qwen32b_quote15ne` > `all_matched` > `qwen32b`
- **50 words**, by_recall: `placer_control` > `all_matched` > `qwen32b_quote15` > `qwen32b_quote15ne` > `qwen32b_quote` > `qwen32b`
- **50 words**, framework_by_f1: `qwen32b_quote15` > `qwen32b_quote` > `qwen32b_quote15ne` > `all_matched` > `qwen32b`

## Does the quotation protocol's lead widen or narrow

| tolerance | best quoting F1 | best verbalize F1 | lead |
|---|---|---|---|
| 5 | 31.0 | 26.3 | +4.7 |
| 10 | 38.1 | 29.8 | +8.4 |
| 15 | 43.1 | 33.1 | +10.0 |
| 25 | 50.3 | 38.8 | +11.5 |
| 30 | 53.3 | 41.6 | +11.7 |
| 50 | 60.1 | 51.6 | +8.5 |

A lead that shrinks as the tolerance grows would say the quotation protocol's advantage is precision in the final few words, which is a sharper claim than the paper makes today. A lead that holds says the advantage is finding the mention at all.

## What may not be concluded from this

- **No tolerance here is better than another.** A larger tolerance lifts every configuration, so the level carries almost no information: at 50 words a placement can be a sentence and a half from the mark and still count.
- **The published figure stays at 15 words**, frozen before the test split was scored. Adopting a value from this curve afterwards would make it a fitted parameter.
