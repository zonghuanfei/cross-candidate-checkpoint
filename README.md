# Cross-Candidate Recurrent State Storage

[中文说明](README.zh-CN.md) · [English manuscript (DOCX)](paper/Cross_English_Manuscript.docx)

When several candidates branch from the same prompt, their recurrent states start from the same matrix. This codec takes a checkpoint when the candidates pause. At each matrix position it shares a quantization scale across candidates and stores a separate two-bit code for each one. A host archive can restore one candidate, a subset in request order, or the whole batch.

The package includes a NumPy reference, Triton kernels for dense FP32 states and a direct adapter for the folded four-bit base used by [PACE](https://arxiv.org/abs/2610.29545). The PACE adapter reads and writes packed nibbles and scales directly. Normal token generation continues to use the engine's PACE decoder.

## Quick start

Requires Python 3.10+ and NumPy. Run from a checkout.

```sh
python -m pip install .
python example_pace.py --candidates 32
```

The example constructs synthetic bases, takes a checkpoint, then compares selectively restored candidates with the corresponding rows of full recovery. With 32 candidates and the two-head CPU example, the archive occupies 266,240 bytes, or 2.03125 bits per base element. Model weights and training data are unnecessary.

For the GPU example, install a CUDA build of PyTorch and a compatible Triton in your Linux environment, then run:

```sh
python example_pace.py --cuda --candidates 32
```

The PACE CUDA path supports 16, 32 and 128 live candidates per group, 48 heads per layer and 128 × 128 recurrent matrices. The example exercises slot-strided inputs, a CPU-resident archive, reordered selective recovery and a numerical comparison with NumPy. For dense FP32 inputs, run `python example.py` or `python example.py --cuda` (16 or 32 candidates on GPU).

## What goes into the archive

For one layer and head, let $P$ be the shared state at the fork and $S_b$ the base of candidate $b$ at the pause.

1. Form $D_b=S_b-P$. At each matrix position, take the minimum $l$ and maximum $u$ across candidates. The four levels have center $(l+u)/2$ and spacing $(u-l)/3$.
2. Approximate the center and spacing matrices separately by a sum of two outer products. Each component starts from the highest-energy row of the residual, uses one power iteration and is subtracted before fitting the next. Store the factors in FP16.
3. Reconstruct the center and spacing from the stored factors, floor the spacing at $2^{-24}$, and assign the nearest level to each candidate. Four codes fit in one byte, with the first in the two least significant bits.
4. To resume candidate $b$, read its codes and the shared factors and reconstruct $P+\hat M+(q_b-1.5)\hat W$. For PACE, requantize the result to the engine's signed four-bit values, in key-axis groups of 64.

For 128 × 128 matrices and $B$ candidates, codes and factors cost **$2+1/B$ bits per base element**. A 32-candidate archive over 48 layers with 48 heads per layer holds 292.5 MiB of codes and factors; the BF16 fork states occupy another 72 MiB. Pending updates, convolution state and private attention KV add to the complete checkpoint.

## PACE integration

Process one layer at a time. The adapter takes live rows in candidate order, excluding the padding slot. It accepts gaps between rows, including the field views from a PACE slot pool. Each row must be contiguous.

```python
from candidate_checkpoint.pace_cuda import pack_base, restore_base

# s:    uint8 CUDA [B, 48, 128, 64]   (two 4-bit values per byte)
# sc:   FP16  CUDA [B, 48, 128, 2]    (one scale per 64 keys)
# root: BF16  CUDA [48, 128, 128]     (shared by the group)
archive = pack_base(s, sc, root).to_host()
new_s, new_sc = restore_base(archive, root, candidates=[7])

# To write into existing live slot views in a specified order:
restore_base(archive, root, candidates=[7, 2], out=(dst_s, dst_sc))
```

At the same token boundary the serving engine must save the valid pending PACE updates and their scales, decay state and fill count, convolution state and the private KV suffix. Preserve the fork state, the shared attention prefix and the mapping from request IDs to archive rows. Restore these fields alongside the base before the next decode step. The library exposes the per-layer codec; slot scheduling, cross-layer copy overlap and checkpoint lifetime are managed by the caller.

## Measured pause behavior

The serving experiment used Qwen3.8-27B-NVFP4 on one RTX PRO 6000 Blackwell. Each of six paired prompts ran 32 candidates from 3,201 prompt tokens to a pause after 81 generated tokens. All three methods used the same active PACE-4 decoder. Times below are the mean of the per-prompt medians over three repetitions; they include the original harness's host transfers. The standalone examples check the codec, and do not reproduce serving latency.

| Archive method | Host archive (MiB) | Including extra fork state (MiB) | Save and resume all to first token (ms) | Next-token agreement |
|---|---:|---:|---:|---:|
| Native PACE-4 archive | 795.75 | 795.75 | 79.46 | 94.47% |
| Independent two-bit, groups of 64 | 543.75 | 543.75 | 67.99 | 90.69% |
| Cross-candidate two-bit | 476.25 | 548.25 | 61.94 | 94.60% |

The agreement column compares top choices with uncompressed recurrent states over eight fixed-history positions after resume. When the archive was already written and only one candidate resumed, the cross-candidate method took 25.61 ms to its first token, versus 24.45 ms for PACE. The largest benefit in this experiment was for full-group suspension and recovery. [Paired full-group measurements](results/paired_32.json)

## License

[MIT](LICENSE).
