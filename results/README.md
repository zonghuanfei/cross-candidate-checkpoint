# Question sets and measurements

The main comparison is [paired_60.csv](paired_60.csv). Read the original question ID as a string. The pair `(dataset, question_id)` identifies a source item. The local `index` ranges from 0 to 59 and matches `j` in [observations.json](../benchmarks/main/observations.json) and the filename in [trajectories](../benchmarks/main/trajectories).

| Data | Questions | What each row or file represents |
|---|---:|---|
| [paired_60.csv](paired_60.csv) | 60 | One row per question at token 81 with three pause times and three votes |
| [paired_60.json](paired_60.json) | 60 | Same 60 items with phase timings, correct candidate counts and 32 answer letters per format |
| [Main observations](../benchmarks/main/observations.json) | 60 | 432 runs across positions, formats and evaluation modes |
| [Width 16](../benchmarks/width16/observations.json), [32](../benchmarks/width32/observations.json), [128](../benchmarks/width128/observations.json) | 6 per width | Separate width study, single and full readback, five repetitions at 16 and 32, three at 128 |
| [paired_32.json](paired_32.json) | 6 | Earlier pilot, 32 candidates, four formats and three repetitions per question, excluded from paper aggregates |

### Main experiment

The main run interleaves OpenBookQA, CommonsenseQA and LogiQA. The three checkpoint formats use the same continuations up to each pause. Their names in the raw records are `pace` (native), `row64` (independent two-bit) and `pacex` (Cross). The `free` measurements time one pause per question, position and format. The `fixed8` measurements compare 32 continuations at eight fixed positions each.

| Pause | Free generation | Fixed history | Records across formats |
|---|---:|---:|---:|
| 81 | 60 | 12 | 216 |
| 257 | 24 | 12 | 108 |
| 513 | 24 | 12 | 108 |

Indices 0–23 have all three pause positions (`long_pauses`). Indices 0–11 also have fixed histories (`fixed8`). Each subset is balanced by dataset. The full 60-question comparison at token 81 has 180 timed rows, one for each question and format. The 12 fixed histories give 3,072 comparisons per format at each position.

Letters in [paired_60.json](paired_60.json) follow the source option order. The raw observations use 0 for A, 1 for B and so on. `answers` stores candidate order, `correct_candidates` counts matching answers, and `vote` is the most frequent choice with ties broken in option order. The JSON keeps full recorded precision. The CSV gives milliseconds to six decimal places.

Run `python tools/main60.py --out paired_export` from the repository root to rebuild both files in a new directory. To obtain the original texts see the [dataset instructions](../README.md#recover-the-question-texts).

### Earlier six-question pilot

The archived [pilot](paired_32.json) reports 79.46 ms for native PACE-4 and 61.94 ms for Cross, averaging the within-question medians. These measurements and the six-question width study use separate runs. Neither contributes to the 61.37 ms and 46.75 ms means in the main comparison.
