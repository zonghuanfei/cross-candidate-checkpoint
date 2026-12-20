# Cross-Candidate Recurrent State Storage

[中文说明](README.zh-CN.md) · [Codec](docs/codec.md) · [Reproduction guide](docs/REPRODUCIBILITY.md)

| Manuscript | Read | Edit |
|---|---|---|
| Joint Compression and Restoration of Recurrent States for Multi-Candidate Generation | [PDF](paper/Cross_English_Manuscript.pdf) | [Word](paper/Cross_English_Manuscript.docx) |
| 面向多候选生成的循环状态联合压缩与恢复 | [PDF](paper/Cross_中文论文.pdf) | [Word](paper/Cross_中文论文.docx) |

Cross saves the recurrent states of several continuations of one prompt. At each matrix coordinate it estimates a shared quantization grid across candidates, stores the centers and steps as rank-two factors, and packs two private bits per value. A checkpoint can restore individual candidates in any requested order.

## Main experiment · 60 questions

[One row per question (CSV)](results/paired_60.csv) · [All 32 answers per format (JSON)](results/paired_60.json) · [Raw observations](benchmarks/main/observations.json) · [Token trajectories](benchmarks/main/trajectories)

Table 1 of *Joint Compression and Restoration of Recurrent States for Multi-Candidate Generation* compares native PACE-4 with Cross. The experiment paused 32 continuations at token 81 on Qwen3.8-27B-NVFP4. Times include the batch write and restoration through the first new token. Each pair below shows **native / Cross**.

| Dataset | Questions | Mean pause (ms) | Candidate accuracy (%) | Correct by vote |
|---|---:|---:|---:|---:|
| OpenBookQA | 20 | 61.28 / 46.73 | 92.19 / 91.72 | 19 / 19 |
| CommonsenseQA | 20 | 61.55 / 46.84 | 85.47 / 86.41 | 18 / 18 |
| LogiQA | 20 | 61.29 / 46.68 | 75.78 / 74.38 | 16 / 16 |
| **All** | **60** | **61.37 / 46.75** | **84.48 / 84.17** | **53 / 53** |

The same 60 questions also have an independent two-bit baseline (50.68 ms, 51 correct votes). Longer pauses use a 24-question subset. Fixed-history top-1 agreement uses 12 questions. The [six-question pilot](results/paired_32.json) is a separate timing run. Its filename refers to the candidate count. See [which questions enter each comparison](results/README.md).

## Table 2 · Full-batch restoration

Six questions were timed at token 81. Each row compares means of per-question medians. The last two columns estimate end-to-end reductions under different timing assumptions. Both use the measured PACE-4 end-to-end mean as the denominator.

| Candidates | Measured pause reduction | Measured end-to-end reduction | Equal generation time | Pause savings only |
|---:|---:|---:|---:|---:|
| 16 | 17.10% | 0.30% | 0.28% | 0.30% |
| 32 | 28.85% | 1.24% | 1.05% | 1.02% |
| 128 | 40.49% | 4.48% | 2.71% | 2.69% |

At 128 candidates, the pause saved 105.38 ms out of a measured 175.24 ms end-to-end difference. The two methods share the pre-pause decoder, so the 69.14 ms difference in generation time cannot be credited to the checkpoint format. Holding all other time at the PACE-4 baseline gives a **2.69%** end-to-end reduction attributable to the measured pause saving under that assumption. See the [calculation](docs/REPRODUCIBILITY.md#table-2-timing-attribution), [per-question results](analysis/table2_attribution.json) and [128-candidate measurements](benchmarks/width128/observations.json).

## Reproduce the results offline

Use Python 3.10 or newer from the repository root. These commands use only the standard library.

```sh
python tools/main60.py
python tools/table2_attribution.py --out local_table2.json
python tools/reproduce.py --out local_summary.json
python figures/draw.py
```

These commands print Table 1, reconstruct the measured and modeled timings for Table 2, verify all six tables against the records, and draw the four manuscript figures as SVGs in `figures/rebuilt/en/` and `figures/rebuilt/zh/`. The [reproduction guide](docs/REPRODUCIBILITY.md) maps each table and figure to its inputs.

## Recover the question texts

The archive contains source IDs, gold labels, predictions, timings and generated token IDs. The following optional command fetches the three [pinned dataset revisions](experiments/breadth_sources.json) and recreates the original 60 inputs with their options, answer keys and order.

```sh
python -m pip install requests pyarrow
python tools/questions.py --out breadth_questions.json
```

GPU timing uses the drivers in `experiments/`, separate model weights and a matching Linux environment. Follow the [replay instructions](docs/REPRODUCIBILITY.md#preparing-a-model-replay) for the full 60-question run.

## Try the codec on CPU

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python example.py
python example_pace.py --candidates 32
```

The examples compare selective restoration with full recovery. For the folded PACE base at width 32, the private codes and the shared factors together require 2.03125 bits per element. The shared BF16 fork state, pending updates, private attention suffix and convolution state are accounted for separately.

## Navigate the archive

| Directory | Contents |
|---|---|
| `candidate_checkpoint/` | NumPy reference, PACE adapter and Triton kernels |
| `paper/` | English and Chinese manuscripts in PDF and Word formats |
| `analysis/` | Run sizes, reference values, per-question timing contrasts and reconstructed results |
| `figures/` | Source data and the bilingual SVG drawing script |
| `results/` | Main comparison and separate six-question pilot |
| `benchmarks/` | Per-question observations and model-specific trajectories |
| `experiments/` | Recorded software versions, dataset revisions, decoder drivers and study scripts |
| `tools/` | Analysis and GPU workspace preparation |
| `third_party/StateQuant/` | PACE implementation used by the drivers, with its license and citation |

The [GPU instructions](docs/REPRODUCIBILITY.md) describe separate model and dataset requirements. See [NOTICE.md](NOTICE.md) for attribution.
