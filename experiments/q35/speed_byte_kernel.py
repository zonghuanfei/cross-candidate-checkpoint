# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM fused_recurrent.py (flash-linear-attention MIT, (c) 2023-2025 Songlin Yang, Yu Zhang).
from vllm.triton_utils import triton,tl
from triton.language.extra.cuda import libdevice
from vllm.third_party.flash_linear_attention.ops.op import exp
@triton.jit
def byte_step(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    ssm_state_indices,
    lut, keys, deltas, gates, scales,
    SEED: tl.constexpr, FOLD: tl.constexpr, LOG: tl.constexpr,
    scale,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    SPLIT_BATCH_HEAD_GRID: tl.constexpr,
):
    if SPLIT_BATCH_HEAD_GRID:
        i_v, i_hv, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    else:
        i_v, i_nh = tl.program_id(0), tl.program_id(1)
        i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
    p_o = o + (i_n * HV + i_hv) * V + o_v

    # Skip if state index is invalid (NULL_BLOCK_ID=0)
    if state_idx <= 0:
        zero = tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty)
        tl.store(p_o, zero, mask=mask_v)
        return

    owner = tl.load(lut+state_idx).to(tl.int64)
    slot = owner * HV + i_hv
    source = state_idx if SEED else owner
    p_h0 = h0 + source * stride_init_state_token
    p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    block_scale = scales + slot*V + o_v
    if not SEED:
        b_h *= tl.load(block_scale)[:,None]
    if FOLD:
        old_g = tl.load(gates+slot)
        old_k = tl.load(keys+slot*K+o_k)
        old_d = tl.load(deltas+slot*V+o_v)
        b_h = (b_h * old_g + old_d[:,None] * old_k[None,:]).to(tl.float16).to(tl.float32)

    p_mixed = mixed_qkv + i_n * stride_mixed_qkv_tok
    q_off = i_h * K + o_k
    k_off = (H * K) + i_h * K + o_k
    v_off = (2 * H * K) + i_hv * V + o_v
    b_q = tl.load(p_mixed + q_off, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(p_mixed + k_off, mask=mask_k, other=0).to(tl.float32)
    b_v = tl.load(p_mixed + v_off, mask=mask_v, other=0).to(tl.float32)

    if USE_QK_L2NORM_IN_KERNEL:
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_q = b_q * scale

    a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
    b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    x = a_val + dt_bias_val
    softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
    g_val = -tl.exp(A_log_val) * softplus_x
    beta_val = tl.sigmoid(b_val).to(b.dtype.element_ty).to(tl.float32)

    b_h *= exp(g_val)
    b_v -= tl.sum(b_h * b_k[None, :], 1)
    b_v *= beta_val
    b_h += b_v[:, None] * b_k[None, :]
    b_o = tl.sum(b_h * b_q[None, :], 1)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

    if LOG:
        tl.store(deltas + slot*V + o_v, b_v)
        if i_v == 0:
            tl.store(keys + slot*K + o_k, b_k)
            tl.store(gates + slot, exp(g_val))
    else:
        p_ht = ht + owner * stride_final_state_token
        p_ht = p_ht + i_hv * V * K + o_v[:,None]*K + o_k[None,:]
        scale_row=tl.maximum(tl.max(tl.abs(b_h),1)*(1./127.),1.e-16)
        code=libdevice.rint(b_h/scale_row[:,None])
        tl.store(block_scale,scale_row)
        tl.store(p_ht,code.to(tl.int8),mask=mask_h)
