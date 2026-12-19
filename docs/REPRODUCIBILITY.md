# Reconstructing the Cross experiments

## Reading the two manuscript layouts

The [repository manuscript](https://github.com/zonghuanfei/cross-candidate-checkpoint/blob/main/paper/Cross_English_Manuscript.docx) is *Joint Compression and Restoration of Recurrent States for Multi-Candidate Generation*. The six-figure revision is *Cross-Candidate Quantization for Faster Checkpointing of Recurrent States*. The main measurements are the same. The first version presents them by dataset, while the revision presents them by checkpoint format.

| Experiment | Repository manuscript | Six-figure revision | Source under `benchmarks/` |
|---|---|---|---|
| 60-question comparison | Table 1 | Table 2 and Figure 4 | [main](../benchmarks/main/observations.json) |
| Batch width and selective restore | Table 2 and text | Table 3 and Figure 5 | width16, width32, width128 |
| DASC-NR adaptation | Table 3 | Table 6 | dasc |
| Other codecs | Table 4 | Table 5 | codecs |
| Grouping at a fixed storage budget | Table 5 and Figure 4 | Table 1 and Figure 3 | grouping |
| Additional models | Table 6 | Table 4 | dense27, moe35 |
| Suffix length | Figure 3 | Figure 6 | main, eos, live513 |
| Write and restore diagram | Figure 1 | Figure 2 | codec illustration |
| Grouping example | Figure 2 | Figure 1 | numerical illustration |

### Local analysis

Run `python tools/main60.py` to print the first table, or `python tools/reproduce.py --out local_summary.json` for all results. The output contains `tables` in the repository order and `revised_tables` in the six-figure order. Each list contains just the data rows. The reference files [manuscript_tables.json](../analysis/manuscript_tables.json) and [revised_tables.json](../analysis/revised_tables.json) also include headers. [Recorded results](../analysis/recomputed.json) provide a copy of the full output.

The paired exports [CSV](../results/paired_60.csv) and [JSON](../results/paired_60.json) are derived from the main observation file. The code checks the 60 distinct source identifiers, per-format coverage, answer labels, trajectory lengths, stored reference tokens and both sets of table rows. [Dataset summaries](../analysis/by_dataset.csv), [phase timings](../analysis/length_components.csv) and [selective restore measurements](../analysis/selective_restore.csv) give additional detail.

`python figures/draw.py` produces the six-figure layout in English and Chinese. The earlier four-figure manuscript uses a different order and artwork. [Figure data](../figures/data/figure_data.json) are checked against observations for the four quantitative plots.

### Study design

- The 60-question run and 6-question timing runs are distinct. See the [subset and repetition details](../results/README.md). The first pause allocation is 20 questions per dataset. There is one timing per format and question at each measured pause in the main run.
- Table 2 of the repository manuscript gives means of per-question medians. For each width the same six questions are used for one-candidate and full-batch readback. Each timing field is aggregated separately, so rounded medians of individual phases need not add to the median total.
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
