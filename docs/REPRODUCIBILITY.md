# Reconstructing the Cross experiments

## Manuscript and data

The [English manuscript](../paper/Cross_English_Manuscript.pdf) and [Chinese manuscript](../paper/Cross_中文论文.pdf) use identical table and figure numbers. Both are available as editable Word files in [paper](../paper).

| Experiment | Location | Source under `benchmarks/` |
|---|---|---|
| 60-question comparison | Table 1 | [main](../benchmarks/main/observations.json) |
| Full-batch restoration at three widths | Table 2 | [width16](../benchmarks/width16/observations.json), [width32](../benchmarks/width32/observations.json), [width128](../benchmarks/width128/observations.json) |
| DASC-NR adaptation | Table 3 | dasc |
| Other codecs | Table 4 | codecs |
| Grouping at a fixed storage budget | Table 5 and Figure 4 | grouping |
| Additional models | Table 6 | dense27, moe35 |
| Suffix length | Figure 3 | main, eos, live513 |
| Write and restore diagram | Figure 1 | codec illustration |
| Grouping example | Figure 2 | numerical illustration |

### Local analysis

Run `python tools/main60.py` to print the first table, or `python tools/reproduce.py --out local_summary.json` for all results. In the [full output](../analysis/recomputed.json), `tables` follows the order above. The reference file [manuscript_tables.json](../analysis/manuscript_tables.json) includes the column labels. For compatibility, `revised_tables` retains the [alternate numerical summaries](../analysis/revised_tables.json) used to check the same runs by checkpoint format. Use `tables[1]` for Table 2 and `table2_attribution` for the full timing breakdown.

The paired exports [CSV](../results/paired_60.csv) and [JSON](../results/paired_60.json) are derived from the main observation file. The code checks the 60 distinct source identifiers, per-format coverage, answer labels, trajectory lengths, stored reference tokens and both sets of table rows. [Dataset summaries](../analysis/by_dataset.csv), [phase timings](../analysis/length_components.csv) and [selective restore measurements](../analysis/selective_restore.csv) give additional detail.

Run `python figures/draw.py` to rebuild the four embedded SVGs in both languages under `figures/rebuilt/`. The reproduction script checks the [data](../figures/data/figure_data.json) for Figures 3 and 4 as well as the paired and selective-restore results.

### Table 2 timing attribution

Run `python tools/table2_attribution.py --out local_table2.json` from the repository root. It requires only Python 3.10 or newer. The [reference output](../analysis/table2_attribution.json) includes the inputs to each calculation under `by_question`. The [analysis script](../tools/table2_attribution.py) reads the archived observations without changing them.

**Cohort.** The [width driver](../experiments/studies/wide_pc_trial.py) uses the same 128 trajectories per question at each width, truncating the bank to the requested batch size. Filter to `keep == b` for full restoration. Each of questions 1, 5, 9, 13, 17 and 25 has five repetitions per method at widths 16 and 32, and three at 128. This gives 60, 60 and 36 full-batch records, respectively. The single-candidate readbacks are analyzed separately. The 60-question main comparison and earlier timing pilot do not enter this calculation.

**Timers.** `pace` denotes PACE-4 and `pacex` denotes Cross. Both use the same active PACE decoder. The [timer](../experiments/q27/abl2026_timer.py) synchronizes the GPU at measurement boundaries.

| Symbol | Field | Boundaries |
|---|---|---|
| G | `gen_ms` | From the end of shared prefill through request setup and decoding to token 81 |
| S | `pause_ms` | Batch write plus readback and generation of the first token after restoration |
| E | `e2e_ms` | Start of prefill through that first new token, including the interval between writing and reading |

**Order of operations.** At a fixed width, take the median of each field independently for each question and method. In the expressions below, P indicates PACE and C indicates Cross. Compute each contrast on matched question medians, then average over the six questions. Divide the mean saving by the mean baseline, without intermediate rounding. The denominator is mean S_P for the pause reduction and mean E_P for all end-to-end reductions.

| Comparison | Cross time on a given question | Saving relative to PACE |
|---|---|---|
| Observed end to end | E_C | E_P − E_C |
| Equal generation time | E_C − G_C + G_P | (E_P − E_C) − (G_P − G_C) |
| Only the pause varies | E_P − S_P + S_C | S_P − S_C |

**At 128 candidates**, the measured PACE and Cross totals average 3,913.01 and 3,737.77 ms. Their difference is 175.24 ms (4.48%). Generation accounts for a 69.14 ms difference in the summaries. The signed difference changes direction across questions (−83.44 to +188.83 ms), while every pause is shorter with Cross (104.94 to 106.23 ms saved). The records do not establish a cause for the generation difference.

Matching generation time alone gives an estimated Cross total of 3,806.91 ms and a 106.10 ms reduction (2.71%). Holding all non-pause time at the PACE baseline gives 3,807.63 ms and a 105.38 ms reduction (2.69%). This last percentage is the final column of Table 2. The 40.49% pause reduction uses only the PACE pause as its denominator. Both adjusted totals are statistical estimates from the same runs. Neither is an additional measurement or a causal estimate.

The 0.72 ms remainder is the end-to-end difference less the generation and pause differences. It includes differences in prefill and the interval between writing and reading, together with the nonadditivity of separately computed medians. The recorded fields do not identify these contributions individually.

### Study design

- The 60-question run and 6-question timing runs are distinct. See the [subset and repetition details](../results/README.md). The first pause allocation is 20 questions per dataset. There is one timing per format and question at each measured pause in the main run.
- Table 2 of the repository manuscript gives means of per-question medians. For each width the same six questions are used for one-candidate and full-batch readback. Each timing field is aggregated separately, so the medians of individual phases need not add to the median total even before rounding.
- Grouping compares 16 ARC-Challenge and 16 MMLU-Pro snapshots against direct restoration of the same FP32 states. The dense grids use two FP16 parameters per group of 32. The `writeback` study checks an additional 12 questions after four-bit writeback.
- Each additional model uses its own token bank and 12 questions at two lengths. `fork`, `fork_free_dasc` and `hybrid` contain the other budget and head-selection studies.
- `dasc` compares the two DASC-NR variants to Cross. `codecs` compares DSQ-2 and ZFP-2 to Cross. Each study uses 12 questions at position 81 and six at 513. They use separate timing runs and their own Cross measurements.

`pace` is the native four-bit checkpoint. `pacex` is Cross with a shared BF16 fork. `row64` stores an independent two-bit grid per 64 consecutive entries. All three use PACE-4 for active decoding. In the snapshot experiment `row` and `dense` use 32 entries per group, within and across candidates respectively. `rank`, `mixed` and `noroot` use low-rank factors.

In `free` mode the pause is the batch write plus readback through the first new token. In `fixed8` mode the decoder follows eight fixed input positions and its top-ranked tokens are compared with those of the uncompressed-state reference. Latency reduction is 100 × (1 − mean Cross / mean baseline). Differences in agreement use percentage points. Round only at display time. One MiB is 1,048,576 bytes.

The full-width latency study keeps the batch at 32 even after an end marker. At token 513, 507 of 768 trajectories had already emitted one. This design isolates suffix length. The natural-survivor check is reported separately.

## Preparing a model replay

The offline checker reuses measurements. A new measurement needs model weights, the original input selection and a compatible Linux CUDA installation. The main experiment used one NVIDIA RTX PRO 6000 Blackwell GPU. The recorded package versions are in [versions.json](../experiments/versions.json). The drivers use internal vLLM APIs and require a matching installation of PyTorch, Triton, Transformers, NumPy and vLLM. Provide the model at `/model` inside a dedicated environment. Use trusted model files because the drivers allow repository model code. No model weights are included.

| Bank | Checkpoint | Indices |
|---|---|---|
| `main` | Qwen3.8-27B-NVFP4 | 0–59 at 81, 0–23 at 257 and 513, fixed histories for 0–11 |
| `dense27` | Qwen3.6-27B-FP8 | 0–11 at 81 and 513 |
| `moe35` | Qwen3.6-35B-A3B-FP8 | 0–11 at 81 and 513 |

Use the checkpoint listed for the selected bank. The replay driver checks the model layout and prompt order before decoding.

To construct the datasets from the revisions in [breadth_sources.json](../experiments/breadth_sources.json) and [mc_source.json](../experiments/mc_source.json), install `requests` and `pyarrow`, then run the following from the archive root. Internet access is used only when `--fetch` is requested.

```sh
python -m pip install requests pyarrow
python tools/prepare_replay.py ../cross-run --bank main --fetch
```

Alternatively, use `--inputs /path/to/local-inputs` in place of `--fetch`. The directory must contain `breadth_questions.json` and `held_questions.json` from the original selection. The command requires a new output directory.

For the full main run, enter the newly prepared directory in the matching Linux GPU environment. The driver reuses the 60 trajectory files, warms up all formats, and writes `breadth_runs.json`. It schedules 324 free-generation runs and 108 fixed-history runs. Use a new workspace for fresh measurements.

```sh
cd ../cross-run
export WIDE_B=32 WIDE_CACHE_MIB=4692
export PYTHONPATH="$PWD/sq_source/src:$PYTHONPATH"
python breadth_trial.py
```

To replay only three questions instead, start in the source checkout and use the sequence below. It is a smoke test. These output files are separate from the full run.

```sh
cd ../cross-run
export WIDE_B=32 WIDE_CACHE_MIB=4692
export PYTHONPATH="$PWD/sq_source/src:$PYTHONPATH"
python repeat_subset.py --ids 0,1,2 --pauses 81,513 --methods pace,pacex --mode free --out timing.json
python repeat_subset.py --ids 0,1,2 --pauses 81,513 --methods pace,pacex --mode fixed8 --out tokens.json
```

The helper relocates input paths into the working directory. The original processor affinity (cores 32–39) is opt-in with `CROSS_PIN_CPUS=1`. Use the recorded versions for the closest comparison. Hardware load, processor placement and the timing of GPU transfers affect wall-clock measurements.

## Study-specific drivers

For the main model, `tools/prepare_replay.py` also accepts `--study`. Use a different working directory for each study. The scripts preserve study-specific assumptions about GPU memory, scratch storage, development selections and intermediate files. Their raw outputs are already included for the CPU analysis.

| Option | Experimental code | Additional setup |
|---|---|---|
| `dasc` | `MATCH_MODEL=27b python match.py` | The preparation step routes the two DASC masks through PACE-4. `smoke.py` checks the layout. |
| `width` | `wide_pc_trial.py` | Set the width and corresponding GPU cache budget. The common 128-path bank is in `width_shared_bank.json`. Use `--reps 5` for 16 and 32 or `--reps 3` for 128. |
| `ablation` | `abl2026_capture.py`, `abl2026_freeze.py`, `abl2026_exact.py` in order | Requires a large scratch volume. The freeze script checks for at least 230 GiB free. Intermediate FP32 snapshots are regenerated locally. |
| `writeback` | `full_axis.py` | Runs the two dense groupings on the deployed base. |
| `fork` | `study_root.py` and `rootfree_codec.py` | Uses the stored matching configuration for the fork-free budget. |
| `codecs` | `formal.py` and `follow.py` | Uses the pilot selections and a CUDA-enabled ZFP 1.0.1 installation. Compile `wrap_zfp.c` into `zbridge.so` before importing the formats. Some analysis routines use SciPy and safetensors. |

With ZFP headers and the shared library in the compiler search paths, the wrapper can be built using `cc -O3 -shared -fPIC wrap_zfp.c -o zbridge.so -lzfp`. The bridge and the CUDA-enabled library must target the host environment. No compiled extensions are bundled.
