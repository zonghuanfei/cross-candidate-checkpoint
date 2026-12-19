# Cross-Candidate Recurrent State Storage

[English manuscript](https://github.com/zonghuanfei/cross-candidate-checkpoint/blob/main/paper/Cross_English_Manuscript.docx) · [中文说明](README.zh-CN.md) · [Codec](docs/codec.md) · [Reproduction guide](docs/REPRODUCIBILITY.md)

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

## Reproduce the results offline

Use Python 3.10 or newer from the repository root. These commands use only the standard library.

```sh
python tools/main60.py
python tools/reproduce.py --out local_summary.json
python figures/draw.py
```

The first command prints the 60-question comparison. The second rebuilds all six tables from the observations and checks the numerical figure inputs. The third draws the six-figure revision in English and Chinese under `figures/rebuilt/`. The [table and figure map](docs/REPRODUCIBILITY.md) covers both manuscript layouts.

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
| `analysis/` | Recorded run sizes, both table layouts and reconstructed results |
| `results/` | Main comparison and separate six-question pilot |
| `benchmarks/` | Per-question observations and model-specific trajectories |
| `experiments/` | Recorded software versions, dataset revisions, decoder drivers and study scripts |
| `tools/` | Analysis and GPU workspace preparation |
| `third_party/StateQuant/` | PACE implementation used by the drivers, with its license and citation |

The [GPU instructions](docs/REPRODUCIBILITY.md) describe separate model and dataset requirements. See [NOTICE.md](NOTICE.md) for attribution.
