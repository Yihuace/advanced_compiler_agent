"""FP8 MLA cache write with the Formula-A stage and a batched RoPE gather.

The shipped RoPE gather loads every token's cos/sin row with its own 256-byte DMA
whose source address is a scalar load of that token's position from global memory,
so the load -> DMA chain serializes per token.  This image stages a step's
positions into UB once (a small DMA with the MTE2->S dependency) so per-token
addresses come from UB, and when the step's positions are consecutive it moves
the named cos/sin rows with one 2D DMA.  A scalar run check keeps the general
per-row path for a step that crosses a request boundary.

Gate: ``TILEOPS_MLA_FP8_ROPE2D=1`` by default (needs fast-div and SimdVF/FP8
stages on; ``TILEOPS_MLA_FP8_ROPE2D=0`` opts out).  ``TILEOPS_MLA_ROPE2D_MODE``
selects the gather variant: 0 per-row from global positions, 1 none, 2 flat
token-index floor, 3 staged positions + run check + 2D run (default, exact).
The preferred_over chain routes aligned fused-RoPE FP8 calls here by default.
"""

import functools
import os
from typing import Callable, ClassVar, Optional

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.ascend.attention.mla_kv_cache_write import (
    _DEFAULT_SPLIT,
    _DEFAULT_STORE_MODE,
    _DEFAULT_VERS_FP8,
    _FP8_MAX,
    _LANES,
    _LOAD_L2_ENV,
    _LOAD_L2_NOTALLOC,
    _ROWS,
    _SPLIT_BALANCED,
    _SPLIT_ENV,
    _STORE_BOTH,
    _STORE_ENV,
    _STORE_L2_DEFAULT,
    _STORE_L2_ENV,
    _STORE_NOCONF,
    _STORE_SEQ,
    _STORE_SLOT,
    _THREADS,
    _VERS_ENV,
    AscendMLAKVCacheWriteKernel,
    _l2_mode_from_env,
    _StepGatedRun,
    _vector_blocks,
)
from tileops.kernels.attention.call_spec import MLAKVCacheWriteCall
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendMLAKVCacheWriteFp8Rope2DKernel"]

_GATE_ENV = "TILEOPS_MLA_FP8_ROPE2D"
_SIMD_ENV = "TILEOPS_MLA_FP8_SIMD"
_FASTDIV_ENV = "TILEOPS_MLA_FP8_FASTDIV"
_MODE_ENV = "TILEOPS_MLA_ROPE2D_MODE"
_DEFAULT_MODE = 3
_ROPE2D_PRO_ROWS = int(os.environ.get("TILEOPS_VECA_MLA_PRO_ROWS", "0"))
_SHRINK_SINGLE = os.environ.get("TILEOPS_VECA_MLA_SHRINK_SINGLE", "1").strip() != "0"

def _enabled() -> bool:
    if os.environ.get(_SIMD_ENV, "1").strip().lower() in ("", "0"):
        return False
    if os.environ.get(_FASTDIV_ENV, "1").strip().lower() in ("", "0"):
        return False
    return os.environ.get(_GATE_ENV, "1").strip().lower() not in ("", "0")


@T.macro
def _rot_pair(a_raw, b_raw, c_raw, s_raw, in_dtype, cos_dtype):
    """Both rotated outputs of one payload pair, bit-exact including NaN payloads.

    The fp16 NaN payload/sign restoration lives in the ``isnan`` cold branch; the normal
    path is only the two float32 products and their sum.
    """
    a = T.cast(a_raw, "float32")
    b = T.cast(b_raw, "float32")
    c = T.cast(c_raw, "float32")
    s = T.cast(s_raw, "float32")
    first = T.alloc_var("float32", init=a * c - b * s)
    second = T.alloc_var("float32", init=b * c + a * s)
    if in_dtype == "bfloat16":
        canon = T.reinterpret(T.cast(T.uint32(0xFFFF), "uint16"), "bfloat16")
        out1 = T.alloc_var("bfloat16", init=T.cast(first, "bfloat16"))
        out2 = T.alloc_var("bfloat16", init=T.cast(second, "bfloat16"))
        if T.isnan(first):
            out1 = canon
        if T.isnan(second):
            out2 = canon
        return out1, out2
    out1 = T.alloc_var("float16", init=T.cast(first, "float16"))
    out2 = T.alloc_var("float16", init=T.cast(second, "float16"))
    if T.isnan(first):
        ab = T.cast(T.reinterpret(a_raw, "uint16"), "uint32")
        bb = T.cast(T.reinterpret(b_raw, "uint16"), "uint32")
        a_nan = (ab & T.uint32(0x7FFF)) > T.uint32(0x7C00)
        b_nan = (bb & T.uint32(0x7FFF)) > T.uint32(0x7C00)
        o1 = T.if_then_else(
            b_nan,
            bb | T.uint32(0x0200),
            T.if_then_else(a_nan, ab | T.uint32(0x0200), T.uint32(0xFE00)),
        )
        out1 = T.reinterpret(T.cast(o1, "uint16"), "float16")
    if T.isnan(second):
        ab = T.cast(T.reinterpret(a_raw, "uint16"), "uint32")
        bb = T.cast(T.reinterpret(b_raw, "uint16"), "uint32")
        a_nan = (ab & T.uint32(0x7FFF)) > T.uint32(0x7C00)
        b_nan = (bb & T.uint32(0x7FFF)) > T.uint32(0x7C00)
        o2 = T.if_then_else(
            a_nan,
            ab | T.uint32(0x0200),
            T.if_then_else(b_nan, bb | T.uint32(0x0200), T.uint32(0xFE00)),
        )
        out2 = T.reinterpret(T.cast(o2, "uint16"), "float16")
    return out1, out2


@functools.lru_cache(maxsize=64)
def _mla_cache_write_fp8_rope2d_single_kernel(
    latent_dim: int,
    rope_dim: int,
    physical_tokens: int,
    in_dtype: str,
    cache_dtype: str,
    rope_layout: Optional[str],
    cos_sin_dtype: Optional[str],
    max_position: int,
    blocks: int,
    store_l2: int,
    load_l2: int,
) -> Callable:
    tokens = T.dynamic("tokens")
    width = latent_dim + rope_dim
    neox = rope_layout == "neox"
    is_bf16 = in_dtype == "bfloat16"
    store_ctrl = int(store_l2)
    load_ctrl = int(load_l2)
    latent_chunks = latent_dim // _LANES

    @T.prim_func
    def _mla_cache_write_fp8_rope2d_single(
        KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
        KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
        Cache: T.Tensor((physical_tokens, width), "uint8"),  # type: ignore
        Slots: T.Tensor((tokens,), "int64"),  # type: ignore
        Scale: T.Tensor((1,), "float32"),  # type: ignore
        Positions: T.Tensor((tokens,), "int64"),  # type: ignore
        CosSin: T.Tensor((max_position, rope_dim), cos_sin_dtype),  # type: ignore
    ) -> None:
        with T.Kernel(blocks) as bx:
            staged = T.alloc_shared((1, width), in_dtype)
            cos_sin = T.alloc_shared((1, rope_dim), cos_sin_dtype)
            codes = T.alloc_shared((width,), "uint8")
            positions_ub = T.alloc_shared((4,), "int64")
            slots_ub = T.alloc_shared((4,), "int64")
            s = T.alloc_var("float32", init=0.0)
            inv_s = T.alloc_var("float32", init=0.0)
            abs_s = T.alloc_var("float32", init=0.0)
            lim = T.alloc_var("float32", init=0.0)
            zero_xor = T.alloc_var("uint32", init=0)
            scale_mode = T.alloc_var("int32", init=1)
            slot = T.alloc_var("int64", init=-1)
            if bx < tokens:
                T.copy(Positions[bx : bx + 1], positions_ub[0:1])
                T.copy(Slots[bx : bx + 1], slots_ub[0:1])
                T.copy(
                    KvC[bx : bx + 1, :],
                    staged[0:1, 0:latent_dim],
                    l2_cache_ctrl=load_ctrl,
                )
                T.copy(
                    KPe[bx : bx + 1, :],
                    staged[0:1, latent_dim:width],
                    l2_cache_ctrl=load_ctrl,
                )
                T.ascend_set_flag("MTE2_S", 0)
                s = Scale[0]
                inv_s = T.float32(1.0) / s
                abs_s = T.if_then_else(s < T.float32(0.0), -s, s)
                lim = T.float32(440.0) * abs_s
                zero_xor = T.if_then_else(
                    s < T.float32(0.0), T.uint32(0x80), T.uint32(0)
                )
                scale_mode = 1
                if s == T.float32(0.0):
                    scale_mode = 0
                if T.isnan(s):
                    scale_mode = 2
                if inv_s == T.float32(0.0) and not T.isnan(s) and s != T.float32(0.0):
                    scale_mode = 3
                T.ascend_wait_flag("MTE2_S", 0)
                T.copy(CosSin[positions_ub[0], :], cos_sin[0, :])
                T.ascend_set_flag("MTE2_V", 0)
                slot = slots_ub[0]
                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    m16 = T.simd.pset(16)
                    sv = T.simd.vdup(s, "float32")
                    invv = T.simd.vdup(inv_s, "float32")
                    negsv = T.simd.vneg(sv, full)
                    limv = T.simd.vdup(lim, "float32")
                    neglimv = T.simd.vneg(limv, full)
                    zero_v = T.simd.vdup(T.float32(0.0), "float32")
                    zero_xor_v = T.simd.vdup(zero_xor, "uint32")
                    nanbits = T.simd.vdup(T.uint32(0x7F), "uint32")
                    ffff = T.simd.vdup(T.uint32(0xFFFF), "uint32")
                    qloc = T.simd.alloc_local((1,), "float32")
                    rloc = T.simd.alloc_local((1,), "float32")
                    rloc[0] = T.simd.vdup(T.float32(1.0), "float32")
                    T.simd.vmula(rloc[0], negsv, invv, full)
                    lov = T.simd.vmul(rloc[0], invv, full)
                    idxu = T.reinterpret(
                        T.simd.vci(T.int32(0), "int32"), "uint32x64"
                    )
                    dup1u = T.simd.vdup(T.uint32(1), "uint32")
                    dup31u = T.simd.vdup(T.uint32(31), "uint32")
                    dup32u = T.simd.vdup(T.uint32(32), "uint32")
                    zero_u = T.simd.vdup(T.uint32(0), "uint32")
                    signmask_u = T.simd.vdup(T.uint32(0x80), "uint32")
                    code_pe = T.simd.vdup(T.uint32(0x7E), "uint32")
                    code_ne = T.simd.vdup(T.uint32(0xFE), "uint32")
                    sign_u = T.simd.vdup(T.uint32(0x80000000), "uint32")
                    if neox:
                        idx_c = T.simd.vand(idxu, dup31u, full)
                        idx_s = T.simd.vor(idxu, dup32u, full)
                        idx_swap = T.simd.vxor(idxu, dup32u, full)
                        hi_mask = T.simd.vcmps(
                            idxu, T.uint32(32), full, op="ge"
                        )
                        signflip = T.simd.vsel(sign_u, zero_u, hi_mask)
                    else:
                        pidx = T.simd.vshrs(idxu, 1, full)
                        idx_c = pidx
                        idx_s = T.simd.vor(pidx, dup32u, full)
                        idx_swap = T.simd.vxor(idxu, dup1u, full)
                        odd_mask = T.simd.vcmps(
                            T.simd.vand(idxu, dup1u, full),
                            T.uint32(1), full, op="eq"
                        )
                        signflip = T.simd.vsel(sign_u, zero_u, odd_mask)
                    # ---- latent 512 columns ----
                    for chunk in T.serial(latent_chunks):
                        src = T.simd.vld(
                            staged[0, chunk * _LANES], dist="UNPK_B16"
                        )
                        raw = T.reinterpret(src, "uint32x64")
                        value = T.simd.vcvt(src, "float32", m16, part=0)
                        sh8 = T.simd.vshrs(raw, 8, full)
                        zcode = T.simd.vxor(sh8, zero_xor_v, full)
                        if is_bf16:  # noqa: SIM108
                            ncode = sh8
                        else:
                            ncode = T.simd.vor(sh8, nanbits, full)
                        nan = T.simd.vcmp(value, value, full, op="ne")
                        isz = T.simd.vcmp(value, zero_v, full, op="eq")
                        signb = T.simd.vand(sh8, signmask_u, full)
                        if scale_mode == 1:
                            xc = T.simd.vmin(
                                T.simd.vmax(value, neglimv, full), limv, full
                            )
                            qloc[0] = T.simd.vmul(xc, lov, full)
                            T.simd.vmula(qloc[0], xc, invv, full)
                            enc = T.simd.vcvt(
                                qloc[0], "float8_e4m3fn", full,
                                round="ROUND_R", sat=True, part=0
                            )
                            fixed = T.simd.vsel(
                                ncode, T.reinterpret(enc, "uint32x64"), nan
                            )
                            fixed = T.simd.vsel(zcode, fixed, isz)
                            T.simd.vsts(
                                codes[chunk * _LANES],
                                T.reinterpret(fixed, "uint8x256"),
                                full,
                                "PK4_B32",
                            )
                        elif scale_mode == 0:
                            maxc = T.simd.vsel(
                                code_ne, code_pe,
                                T.simd.vcmp(signb, zero_u, full, op="ne")
                            )
                            fixed = T.simd.vsel(zero_u, maxc, isz)
                            fixed = T.simd.vsel(ncode, fixed, nan)
                            T.simd.vsts(
                                codes[chunk * _LANES],
                                T.reinterpret(fixed, "uint8x256"),
                                full,
                                "PK4_B32",
                            )
                        elif scale_mode == 2:
                            fixed = T.simd.vsel(ncode, zero_u, nan)
                            T.simd.vsts(
                                codes[chunk * _LANES],
                                T.reinterpret(fixed, "uint8x256"),
                                full,
                                "PK4_B32",
                            )
                        else:
                            base = T.simd.vxor(signb, zero_xor_v, full)
                            isinfn = T.simd.vcmp(
                                T.simd.vsub(value, value, full), zero_v,
                                full, op="ne"
                            )
                            fixed = T.simd.vsel(zero_u, base, isinfn)
                            fixed = T.simd.vsel(ncode, fixed, nan)
                            T.simd.vsts(
                                codes[chunk * _LANES],
                                T.reinterpret(fixed, "uint8x256"),
                                full,
                                "PK4_B32",
                            )
                    # ---- rope 64 columns: SIMD rotation + quant ----
                    rsrc = T.simd.vld(staged[0, latent_dim], dist="UNPK_B16")
                    raw_in = T.reinterpret(rsrc, "uint32x64")
                    xv = T.simd.vcvt(rsrc, "float32", m16, part=0)
                    if cos_sin_dtype == "float32":
                        csin = T.simd.vld(cos_sin[0, 0])
                    else:
                        csrc = T.simd.vld(cos_sin[0, 0], dist="UNPK_B16")
                        csin = T.simd.vcvt(csrc, "float32", m16, part=0)
                    cv = T.simd.vselr(csin, idx_c)
                    sraw = T.simd.vselr(csin, idx_s)
                    svec = T.reinterpret(
                        T.simd.vxor(
                            T.reinterpret(sraw, "uint32x64"), signflip, full
                        ),
                        "float32x64",
                    )
                    yv = T.simd.vselr(xv, idx_swap)
                    p1 = T.simd.vmul(xv, cv, full)
                    p2 = T.simd.vmul(yv, svec, full)
                    rv = T.simd.vsub(p1, p2, full)
                    r16 = T.simd.vcvt(
                        rv, in_dtype, m16, part=0, sat=False
                    )
                    raw_rot = T.reinterpret(r16, "uint32x64")
                    vtmp = T.simd.vcvt(r16, "float32", m16, part=0)
                    nanr = T.simd.vcmp(vtmp, vtmp, full, op="ne")
                    if is_bf16:
                        raw_rot = T.simd.vsel(ffff, raw_rot, nanr)
                        value = T.simd.vcvt(
                            T.reinterpret(raw_rot, "bfloat16x128"),
                            "float32", m16, part=0
                        )
                        sh8 = T.simd.vshrs(raw_rot, 8, full)
                        zcode = T.simd.vxor(sh8, zero_xor_v, full)
                        ncode = sh8
                    else:
                        raw_swap = T.reinterpret(
                            T.simd.vselr(
                                T.reinterpret(raw_in, "float32x64"), idx_swap
                            ),
                            "uint32x64",
                        )
                        mask16 = T.simd.vdup(T.uint32(0x7FFF), "uint32")
                        mask_s = T.simd.vdup(T.uint32(0x8000), "uint32")
                        nanlim = T.simd.vdup(T.uint32(0x7C00), "uint32")
                        p_nan = T.simd.vcmp(
                            T.simd.vand(raw_swap, mask16, full),
                            nanlim, full, op="gt"
                        )
                        s_nan = T.simd.vcmp(
                            T.simd.vand(raw_in, mask16, full),
                            nanlim, full, op="gt"
                        )
                        p_sign = T.simd.vand(raw_swap, mask_s, full)
                        s_sign = T.simd.vand(raw_in, mask_s, full)
                        inner = T.simd.vsel(s_sign, mask_s, s_nan)
                        code_sign = T.simd.vsel(p_sign, inner, p_nan)
                        newbits = T.simd.vor(
                            T.simd.vand(raw_rot, mask16, full),
                            code_sign, full
                        )
                        raw_rot = T.simd.vsel(newbits, raw_rot, nanr)
                        value = T.simd.vcvt(
                            T.reinterpret(raw_rot, "float16x128"),
                            "float32", m16, part=0
                        )
                        sh8 = T.simd.vshrs(raw_rot, 8, full)
                        zcode = T.simd.vxor(sh8, zero_xor_v, full)
                        ncode = T.simd.vor(sh8, nanbits, full)
                    nan = T.simd.vcmp(value, value, full, op="ne")
                    isz = T.simd.vcmp(value, zero_v, full, op="eq")
                    signb = T.simd.vand(sh8, signmask_u, full)
                    if scale_mode == 1:
                        xc = T.simd.vmin(
                            T.simd.vmax(value, neglimv, full), limv, full
                        )
                        qloc[0] = T.simd.vmul(xc, lov, full)
                        T.simd.vmula(qloc[0], xc, invv, full)
                        enc = T.simd.vcvt(
                            qloc[0], "float8_e4m3fn", full,
                            round="ROUND_R", sat=True, part=0
                        )
                        fixed = T.simd.vsel(
                            ncode, T.reinterpret(enc, "uint32x64"), nan
                        )
                        fixed = T.simd.vsel(zcode, fixed, isz)
                        T.simd.vsts(
                            codes[latent_dim],
                            T.reinterpret(fixed, "uint8x256"),
                            full,
                            "PK4_B32",
                        )
                    elif scale_mode == 0:
                        maxc = T.simd.vsel(
                            code_ne, code_pe,
                            T.simd.vcmp(signb, zero_u, full, op="ne")
                        )
                        fixed = T.simd.vsel(zero_u, maxc, isz)
                        fixed = T.simd.vsel(ncode, fixed, nan)
                        T.simd.vsts(
                            codes[latent_dim],
                            T.reinterpret(fixed, "uint8x256"),
                            full,
                            "PK4_B32",
                        )
                    elif scale_mode == 2:
                        fixed = T.simd.vsel(ncode, zero_u, nan)
                        T.simd.vsts(
                            codes[latent_dim],
                            T.reinterpret(fixed, "uint8x256"),
                            full,
                            "PK4_B32",
                        )
                    else:
                        base = T.simd.vxor(signb, zero_xor_v, full)
                        isinfn = T.simd.vcmp(
                            T.simd.vsub(value, value, full), zero_v,
                            full, op="ne"
                        )
                        fixed = T.simd.vsel(zero_u, base, isinfn)
                        fixed = T.simd.vsel(ncode, fixed, nan)
                        T.simd.vsts(
                            codes[latent_dim],
                            T.reinterpret(fixed, "uint8x256"),
                            full,
                            "PK4_B32",
                        )
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                if slot >= 0:
                    T.assume(slot < physical_tokens)
                    T.assume_no_conflict(Cache)
                    T.copy(
                        codes[0:width],
                        Cache[slot, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )

    return tilelang.compile(
        _mla_cache_write_fp8_rope2d_single,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        },
    )


@functools.lru_cache(maxsize=64)
def _mla_cache_write_fp8_rope2d_kernel(
    latent_dim: int,
    rope_dim: int,
    physical_tokens: int,
    in_dtype: str,
    cache_dtype: str,
    rope_layout: Optional[str],
    cos_sin_dtype: Optional[str],
    max_position: int,
    rows: int,
    threads: int,
    blocks: int,
    gather_mode: int = _DEFAULT_MODE,
    store_mode: str = _DEFAULT_STORE_MODE,
    split: str = _DEFAULT_SPLIT,
    vers: int = _DEFAULT_VERS_FP8,
    store_l2: int = _STORE_L2_DEFAULT,
    load_l2: int = _LOAD_L2_NOTALLOC,
    single_row: bool = False,
    full_meta: bool = False,
    meta_pad: int = 0,
    pro_rows: int = 0,
    fixed_tokens: int = 0,
) -> Callable:
    tokens = fixed_tokens if fixed_tokens > 0 else T.dynamic("tokens")
    if single_row:
        rows = 1
    if pro_rows <= 0 or pro_rows > rows:
        pro_rows = rows
    row_pad = ((rows + 3) // 4) * 4
    width = latent_dim + rope_dim
    half = rope_dim // 2
    rope = rope_layout is not None and rope_dim > 0
    neox = rope_layout == "neox"
    stage_slots = store_mode in (_STORE_SLOT, _STORE_BOTH, _STORE_SEQ)
    no_store_conflict = store_mode in (_STORE_NOCONF, _STORE_BOTH, _STORE_SEQ)
    stored_dtype = "uint8"
    payload_elems = rows * width
    store_ctrl = int(store_l2)
    load_ctrl = int(load_l2)
    latent_chunks = latent_dim // _LANES
    rope_chunks = rope_dim // _LANES

    @T.macro
    def _gather_global(Positions, CosSin, cos_sin, base, count, positions_ub, max_position):
        for i in T.serial(rows):
            if i < count:
                T.copy(CosSin[Positions[base + i], :], cos_sin[i, :])

    @T.macro
    def _gather_none(Positions, CosSin, cos_sin, base, count, positions_ub, max_position):
        if count > 0:
            cos_sin[0, 0] = cos_sin[0, 0]

    @T.macro
    def _gather_flat(Positions, CosSin, cos_sin, base, count, positions_ub, max_position):
        T.copy(CosSin[base : base + count, :], cos_sin[:count, :])

    @T.macro
    def _stage_positions(Positions, positions_ub, base, count):
        # One small DMA for the step's positions.  The scalar loop that reads the staged
        # positions (the run check, or the per-row address) makes the scheduler insert the
        # MTE2->S sync before that loop, as it does for the staged slots; reading a staged
        # position only in a copy's base expression got no such sync in the earlier try.
        T.copy(Positions[base : base + count], positions_ub[:count])

    @T.macro
    def _gather_staged_run(Positions, CosSin, cos_sin, base, count, positions_ub, max_position):
        _stage_positions(Positions, positions_ub, base, count)
        # Consecutive positions: their cos/sin rows are one contiguous block, staged by
        # a single 2D DMA.  The check is scalar over UB, one compare a token; a step
        # that crosses a request boundary keeps the per-row gather.
        ok = T.alloc_var("int32", init=1)
        for i in T.serial(rows):
            if i < count and positions_ub[i] != positions_ub[0] + T.cast(i, "int64"):
                ok = 0
        if ok == 1 and positions_ub[0] >= 0 and positions_ub[0] + count <= max_position:
            T.copy(CosSin[positions_ub[0] : positions_ub[0] + count, :], cos_sin[:count, :])
        else:
            for i in T.serial(rows):
                if i < count:
                    T.copy(CosSin[positions_ub[i], :], cos_sin[i, :])

    _gather = (
        _gather_global
        if gather_mode == 0
        else _gather_none
        if gather_mode == 1
        else _gather_flat
        if gather_mode == 2
        else _gather_staged_run
    )

    manual = (
        gather_mode == 3
        and split == _SPLIT_BALANCED
        and rope
        and vers > 1
        and not single_row
    )
    fused_rot = (
        manual
        and rope_dim == 64
        and in_dtype == "bfloat16"
        and cos_sin_dtype == "float32"
    )
    manual_full = manual and full_meta and meta_pad > 0 and fused_rot
    @T.macro
    def _gather_from_ub(CosSin, cos_sin, positions_ub, count, buf, max_position):
        ok = T.alloc_var("int32", init=1)
        if count > 0:
            p0 = T.alloc_var("int64", init=positions_ub[buf, 0])
            if positions_ub[buf, count - 1] - p0 != T.cast(count - 1, "int64"):
                ok = 0
            else:
                ng = count // 8
                for g in T.serial(ng):
                    i0 = g * 8
                    vb = T.alloc_var("int64", init=p0 + T.cast(i0, "int64"))
                    d0 = positions_ub[buf, i0 + 0] - vb
                    d1 = positions_ub[buf, i0 + 1] - (vb + T.cast(1, "int64"))
                    d2 = positions_ub[buf, i0 + 2] - (vb + T.cast(2, "int64"))
                    d3 = positions_ub[buf, i0 + 3] - (vb + T.cast(3, "int64"))
                    d4 = positions_ub[buf, i0 + 4] - (vb + T.cast(4, "int64"))
                    d5 = positions_ub[buf, i0 + 5] - (vb + T.cast(5, "int64"))
                    d6 = positions_ub[buf, i0 + 6] - (vb + T.cast(6, "int64"))
                    d7 = positions_ub[buf, i0 + 7] - (vb + T.cast(7, "int64"))
                    if (d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7) != T.cast(0, "int64"):
                        ok = 0
                for r in T.serial(count - ng * 8):
                    i = ng * 8 + r
                    if positions_ub[buf, i] != p0 + T.cast(i, "int64"):
                        ok = 0
        if ok == 1 and positions_ub[buf, 0] >= 0 and positions_ub[buf, 0] + count <= max_position:
            T.copy(
                CosSin[positions_ub[buf, 0] : positions_ub[buf, 0] + count, :],
                cos_sin[buf, 0:count, :],
            )
        else:
            r = T.alloc_var("int32", init=0)
            while r < count:
                pstart = T.alloc_var("int64", init=positions_ub[buf, r])
                run = T.alloc_var("int32", init=1)
                while (
                    r + run < count
                    and positions_ub[buf, r + run] == pstart + T.cast(run, "int64")
                ):
                    run = run + 1
                T.copy(
                    CosSin[pstart : pstart + run, :],
                    cos_sin[buf, r : r + run, :],
                )
                r = r + run

    @T.macro
    def _compute_buffers(staged, rotated, cos_sin, codes, s, inv_s, lim, zero_xor, scale_mode, buf, count):
        if not fused_rot:
            with T.SimtVF(threads=threads):
                for i, j in T.Parallel(rows, half, coalesced_width=T.int32(1)):
                    if i < count:
                        if neox:
                            rl, rr = _rot_pair(
                                staged[buf, i, latent_dim + j],
                                staged[buf, i, latent_dim + half + j],
                                cos_sin[buf, i, j],
                                cos_sin[buf, i, half + j],
                                in_dtype,
                                cos_sin_dtype,
                            )
                            rotated[buf, i, j] = rl
                            rotated[buf, i, half + j] = rr
                        else:
                            rl, rr = _rot_pair(
                                staged[buf, i, latent_dim + 2 * j],
                                staged[buf, i, latent_dim + 2 * j + 1],
                                cos_sin[buf, i, j],
                                cos_sin[buf, i, half + j],
                                in_dtype,
                                cos_sin_dtype,
                            )
                            rotated[buf, i, 2 * j] = rl
                            rotated[buf, i, 2 * j + 1] = rr
        if fused_rot:
            if scale_mode == 1:
                with T.SimdVF():
                    full = T.simd.pset(32)
                    m16 = T.simd.pset(16)
                    sv = T.simd.vdup(s, "float32")
                    invv = T.simd.vdup(inv_s, "float32")
                    negsv = T.simd.vneg(sv, full)
                    limv = T.simd.vdup(lim, "float32")
                    neglimv = T.simd.vneg(limv, full)
                    signmask = T.simd.vdup(T.uint32(0x80), "uint32")
                    zero_xor_v = T.simd.vdup(zero_xor, "uint32")
                    zero_v = T.simd.vdup(T.float32(0.0), "float32")
                    qloc = T.simd.alloc_local((1,), "float32")
                    idxu = T.reinterpret(T.simd.vci(T.int32(0), "int32"), "uint32x64")
                    dup1u = T.simd.vdup(T.uint32(1), "uint32")
                    dup31u = T.simd.vdup(T.uint32(31), "uint32")
                    dup32u = T.simd.vdup(T.uint32(32), "uint32")
                    zero_u = T.simd.vdup(T.uint32(0), "uint32")
                    sign_u = T.simd.vdup(T.uint32(0x80000000), "uint32")
                    ffcode = T.simd.vdup(T.uint32(0xFF), "uint32")
                    qloc1 = T.simd.alloc_local((1,), "float32")
                    rloc = T.simd.alloc_local((1,), "float32")
                    rloc[0] = T.simd.vdup(T.float32(1.0), "float32")
                    T.simd.vmula(rloc[0], negsv, invv, full)
                    lov = T.simd.vmul(rloc[0], invv, full)
                    if neox:
                        idx_c = T.simd.vand(idxu, dup31u, full)
                        idx_s = T.simd.vor(idxu, dup32u, full)
                        idx_swap = T.simd.vxor(idxu, dup32u, full)
                        hi_mask = T.simd.vcmps(idxu, T.uint32(32), full, op="ge")
                        signflip = T.simd.vsel(sign_u, zero_u, hi_mask)
                    else:
                        pidx = T.simd.vshrs(idxu, 1, full)
                        idx_c = pidx
                        idx_s = T.simd.vor(pidx, dup32u, full)
                        idx_swap = T.simd.vxor(idxu, dup1u, full)
                        odd_mask = T.simd.vcmps(
                            T.simd.vand(idxu, dup1u, full), T.uint32(1), full, op="eq"
                        )
                        signflip = T.simd.vsel(sign_u, zero_u, odd_mask)
                    if zero_xor == 0:
                        for i in T.serial(count):
                            if latent_dim > 0:
                                for chunk2 in T.serial(latent_chunks // 2):
                                    c0 = chunk2 * 2
                                    c1 = c0 + 1
                                    src0 = T.simd.vld(
                                        staged[buf, i, c0 * _LANES], dist="UNPK_B16"
                                    )
                                    src1 = T.simd.vld(
                                        staged[buf, i, c1 * _LANES], dist="UNPK_B16"
                                    )
                                    raw0 = T.reinterpret(src0, "uint32x64")
                                    raw1 = T.reinterpret(src1, "uint32x64")
                                    value0 = T.simd.vcvt(src0, "float32", m16, part=0)
                                    value1 = T.simd.vcvt(src1, "float32", m16, part=0)
                                    sh80 = T.simd.vshrs(raw0, 8, full)
                                    sh81 = T.simd.vshrs(raw1, 8, full)
                                    xc0 = T.simd.vmin(
                                        T.simd.vmax(value0, neglimv, full), limv, full
                                    )
                                    xc1 = T.simd.vmin(
                                        T.simd.vmax(value1, neglimv, full), limv, full
                                    )
                                    qloc[0] = T.simd.vmul(xc0, lov, full)
                                    qloc1[0] = T.simd.vmul(xc1, lov, full)
                                    T.simd.vmula(qloc[0], xc0, invv, full)
                                    T.simd.vmula(qloc1[0], xc1, invv, full)
                                    enc0 = T.simd.vcvt(
                                        qloc[0], "float8_e4m3fn", full,
                                        round="ROUND_R", sat=True, part=0
                                    )
                                    enc1 = T.simd.vcvt(
                                        qloc1[0], "float8_e4m3fn", full,
                                        round="ROUND_R", sat=True, part=0
                                    )
                                    sb0 = T.simd.vand(sh80, signmask, full)
                                    sb1 = T.simd.vand(sh81, signmask, full)
                                    fixed0 = T.simd.vor(
                                        T.reinterpret(enc0, "uint32x64"), sb0, full
                                    )
                                    fixed1 = T.simd.vor(
                                        T.reinterpret(enc1, "uint32x64"), sb1, full
                                    )
                                    T.simd.vsts(
                                        codes[buf, i, c0 * _LANES],
                                        T.reinterpret(fixed0, "uint8x256"),
                                        full,
                                        "PK4_B32",
                                    )
                                    T.simd.vsts(
                                        codes[buf, i, c1 * _LANES],
                                        T.reinterpret(fixed1, "uint8x256"),
                                        full,
                                        "PK4_B32",
                                    )
                            if rope_dim > 0:
                                rsrc = T.simd.vld(
                                    staged[buf, i, latent_dim], dist="UNPK_B16"
                                )
                                xv = T.simd.vcvt(rsrc, "float32", m16, part=0)
                                csup = T.simd.vld(cos_sin[buf, i, 0])
                                cv = T.simd.vselr(csup, idx_c)
                                sraw = T.simd.vselr(csup, idx_s)
                                svec = T.reinterpret(
                                    T.simd.vxor(
                                        T.reinterpret(sraw, "uint32x64"), signflip, full
                                    ),
                                    "float32x64",
                                )
                                yv = T.simd.vselr(xv, idx_swap)
                                p1 = T.simd.vmul(xv, cv, full)
                                p2 = T.simd.vmul(yv, svec, full)
                                rv = T.simd.vsub(p1, p2, full)
                                r16 = T.simd.vcvt(rv, "bfloat16", m16, part=0, sat=False)
                                raw = T.reinterpret(r16, "uint32x64")
                                value = T.simd.vcvt(r16, "float32", m16, part=0)
                                sh8 = T.simd.vshrs(raw, 8, full)
                                xc = T.simd.vmin(
                                    T.simd.vmax(value, neglimv, full), limv, full
                                )
                                qloc[0] = T.simd.vmul(xc, lov, full)
                                T.simd.vmula(qloc[0], xc, invv, full)
                                enc = T.simd.vcvt(
                                    qloc[0], "float8_e4m3fn", full,
                                    round="ROUND_R", sat=True, part=0
                                )
                                nan = T.simd.vcmp(value, value, full, op="ne")
                                isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                fixed = T.simd.vsel(
                                    ffcode, T.reinterpret(enc, "uint32x64"), nan
                                )
                                fixed = T.simd.vsel(sh8, fixed, isz)
                                T.simd.vsts(
                                    codes[buf, i, latent_dim],
                                    T.reinterpret(fixed, "uint8x256"),
                                    full,
                                    "PK4_B32",
                                )
                    else:
                        for i in T.serial(count):
                            if latent_dim > 0:
                                for chunk2 in T.serial(latent_chunks // 2):
                                    c0 = chunk2 * 2
                                    c1 = c0 + 1
                                    src0 = T.simd.vld(
                                        staged[buf, i, c0 * _LANES], dist="UNPK_B16"
                                    )
                                    src1 = T.simd.vld(
                                        staged[buf, i, c1 * _LANES], dist="UNPK_B16"
                                    )
                                    raw0 = T.reinterpret(src0, "uint32x64")
                                    raw1 = T.reinterpret(src1, "uint32x64")
                                    value0 = T.simd.vcvt(src0, "float32", m16, part=0)
                                    value1 = T.simd.vcvt(src1, "float32", m16, part=0)
                                    sh80 = T.simd.vshrs(raw0, 8, full)
                                    sh81 = T.simd.vshrs(raw1, 8, full)
                                    zcode0 = T.simd.vxor(sh80, zero_xor_v, full)
                                    zcode1 = T.simd.vxor(sh81, zero_xor_v, full)
                                    xc0 = T.simd.vmin(
                                        T.simd.vmax(value0, neglimv, full), limv, full
                                    )
                                    xc1 = T.simd.vmin(
                                        T.simd.vmax(value1, neglimv, full), limv, full
                                    )
                                    qloc[0] = T.simd.vmul(xc0, lov, full)
                                    qloc1[0] = T.simd.vmul(xc1, lov, full)
                                    T.simd.vmula(qloc[0], xc0, invv, full)
                                    T.simd.vmula(qloc1[0], xc1, invv, full)
                                    enc0 = T.simd.vcvt(
                                        qloc[0], "float8_e4m3fn", full,
                                        round="ROUND_R", sat=True, part=0
                                    )
                                    enc1 = T.simd.vcvt(
                                        qloc1[0], "float8_e4m3fn", full,
                                        round="ROUND_R", sat=True, part=0
                                    )
                                    nan0 = T.simd.vcmp(value0, value0, full, op="ne")
                                    nan1 = T.simd.vcmp(value1, value1, full, op="ne")
                                    isz0 = T.simd.vcmp(value0, zero_v, full, op="eq")
                                    isz1 = T.simd.vcmp(value1, zero_v, full, op="eq")
                                    fixed0 = T.simd.vsel(
                                        sh80, T.reinterpret(enc0, "uint32x64"), nan0
                                    )
                                    fixed1 = T.simd.vsel(
                                        sh81, T.reinterpret(enc1, "uint32x64"), nan1
                                    )
                                    fixed0 = T.simd.vsel(zcode0, fixed0, isz0)
                                    fixed1 = T.simd.vsel(zcode1, fixed1, isz1)
                                    T.simd.vsts(
                                        codes[buf, i, c0 * _LANES],
                                        T.reinterpret(fixed0, "uint8x256"),
                                        full,
                                        "PK4_B32",
                                    )
                                    T.simd.vsts(
                                        codes[buf, i, c1 * _LANES],
                                        T.reinterpret(fixed1, "uint8x256"),
                                        full,
                                        "PK4_B32",
                                    )
                            if rope_dim > 0:
                                rsrc = T.simd.vld(
                                    staged[buf, i, latent_dim], dist="UNPK_B16"
                                )
                                xv = T.simd.vcvt(rsrc, "float32", m16, part=0)
                                csup = T.simd.vld(cos_sin[buf, i, 0])
                                cv = T.simd.vselr(csup, idx_c)
                                sraw = T.simd.vselr(csup, idx_s)
                                svec = T.reinterpret(
                                    T.simd.vxor(
                                        T.reinterpret(sraw, "uint32x64"), signflip, full
                                    ),
                                    "float32x64",
                                )
                                yv = T.simd.vselr(xv, idx_swap)
                                p1 = T.simd.vmul(xv, cv, full)
                                p2 = T.simd.vmul(yv, svec, full)
                                rv = T.simd.vsub(p1, p2, full)
                                r16 = T.simd.vcvt(rv, "bfloat16", m16, part=0, sat=False)
                                raw = T.reinterpret(r16, "uint32x64")
                                value = T.simd.vcvt(r16, "float32", m16, part=0)
                                sh8 = T.simd.vshrs(raw, 8, full)
                                zcode = T.simd.vxor(sh8, zero_xor_v, full)
                                xc = T.simd.vmin(
                                    T.simd.vmax(value, neglimv, full), limv, full
                                )
                                qloc[0] = T.simd.vmul(xc, lov, full)
                                T.simd.vmula(qloc[0], xc, invv, full)
                                enc = T.simd.vcvt(
                                    qloc[0], "float8_e4m3fn", full,
                                    round="ROUND_R", sat=True, part=0
                                )
                                nan = T.simd.vcmp(value, value, full, op="ne")
                                isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                fixed = T.simd.vsel(
                                    ffcode, T.reinterpret(enc, "uint32x64"), nan
                                )
                                fixed = T.simd.vsel(zcode, fixed, isz)
                                T.simd.vsts(
                                    codes[buf, i, latent_dim],
                                    T.reinterpret(fixed, "uint8x256"),
                                    full,
                                    "PK4_B32",
                                )
            else:
                with T.SimdVF():
                    full = T.simd.pset(32)
                    m16 = T.simd.pset(16)
                    zero_xor_v = T.simd.vdup(zero_xor, "uint32")
                    zero_v = T.simd.vdup(T.float32(0.0), "float32")
                    idxu = T.reinterpret(T.simd.vci(T.int32(0), "int32"), "uint32x64")
                    dup1u = T.simd.vdup(T.uint32(1), "uint32")
                    dup31u = T.simd.vdup(T.uint32(31), "uint32")
                    dup32u = T.simd.vdup(T.uint32(32), "uint32")
                    zero_u = T.simd.vdup(T.uint32(0), "uint32")
                    sign_u = T.simd.vdup(T.uint32(0x80000000), "uint32")
                    if neox:
                        idx_c = T.simd.vand(idxu, dup31u, full)
                        idx_s = T.simd.vor(idxu, dup32u, full)
                        idx_swap = T.simd.vxor(idxu, dup32u, full)
                        hi_mask = T.simd.vcmps(idxu, T.uint32(32), full, op="ge")
                        signflip = T.simd.vsel(sign_u, zero_u, hi_mask)
                    else:
                        pidx = T.simd.vshrs(idxu, 1, full)
                        idx_c = pidx
                        idx_s = T.simd.vor(pidx, dup32u, full)
                        idx_swap = T.simd.vxor(idxu, dup1u, full)
                        odd_mask = T.simd.vcmps(
                            T.simd.vand(idxu, dup1u, full), T.uint32(1), full, op="eq"
                        )
                        signflip = T.simd.vsel(sign_u, zero_u, odd_mask)
                    signmask_s = T.simd.vdup(T.uint32(0x80), "uint32")
                    code_pe_u = T.simd.vdup(T.uint32(0x7E), "uint32")
                    code_ne_u = T.simd.vdup(T.uint32(0xFE), "uint32")
                    floc0 = T.simd.alloc_local((1,), "uint32")
                    floc1 = T.simd.alloc_local((1,), "uint32")
                    for i in T.serial(count):
                        if latent_dim > 0:
                            for chunk in T.serial(latent_chunks):
                                src = T.simd.vld(
                                    staged[buf, i, chunk * _LANES], dist="UNPK_B16"
                                )
                                raw = T.reinterpret(src, "uint32x64")
                                value = T.simd.vcvt(src, "float32", m16, part=0)
                                sh8 = T.simd.vshrs(raw, 8, full)
                                nan = T.simd.vcmp(value, value, full, op="ne")
                                isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                signb = T.simd.vand(sh8, signmask_s, full)
                                if scale_mode == 0:
                                    maxc = T.simd.vsel(
                                        code_ne_u, code_pe_u,
                                        T.simd.vcmp(signb, zero_u, full, op="ne")
                                    )
                                    floc0[0] = T.simd.vsel(zero_u, maxc, isz)
                                    floc0[0] = T.simd.vsel(sh8, floc0[0], nan)
                                elif scale_mode == 2:
                                    floc0[0] = T.simd.vsel(sh8, zero_u, nan)
                                else:
                                    base = T.simd.vxor(signb, zero_xor_v, full)
                                    isinfn = T.simd.vcmp(
                                        T.simd.vsub(value, value, full), zero_v,
                                        full, op="ne"
                                    )
                                    floc0[0] = T.simd.vsel(zero_u, base, isinfn)
                                    floc0[0] = T.simd.vsel(sh8, floc0[0], nan)
                                T.simd.vsts(
                                    codes[buf, i, chunk * _LANES],
                                    T.reinterpret(floc0[0], "uint8x256"),
                                    full,
                                    "PK4_B32",
                                )
                        if rope_dim > 0:
                            rsrc = T.simd.vld(
                                staged[buf, i, latent_dim], dist="UNPK_B16"
                            )
                            xv = T.simd.vcvt(rsrc, "float32", m16, part=0)
                            csup = T.simd.vld(cos_sin[buf, i, 0])
                            cv = T.simd.vselr(csup, idx_c)
                            sraw = T.simd.vselr(csup, idx_s)
                            svec = T.reinterpret(
                                T.simd.vxor(
                                    T.reinterpret(sraw, "uint32x64"), signflip, full
                                ),
                                "float32x64",
                            )
                            yv = T.simd.vselr(xv, idx_swap)
                            p1 = T.simd.vmul(xv, cv, full)
                            p2 = T.simd.vmul(yv, svec, full)
                            rv = T.simd.vsub(p1, p2, full)
                            r16 = T.simd.vcvt(rv, "bfloat16", m16, part=0, sat=False)
                            raw = T.reinterpret(r16, "uint32x64")
                            value = T.simd.vcvt(r16, "float32", m16, part=0)
                            sh8 = T.simd.vshrs(raw, 8, full)
                            nan = T.simd.vcmp(value, value, full, op="ne")
                            isz = T.simd.vcmp(value, zero_v, full, op="eq")
                            signb = T.simd.vand(sh8, signmask_s, full)
                            if scale_mode == 0:
                                maxc = T.simd.vsel(
                                    code_ne_u, code_pe_u,
                                    T.simd.vcmp(signb, zero_u, full, op="ne")
                                )
                                floc1[0] = T.simd.vsel(zero_u, maxc, isz)
                                floc1[0] = T.simd.vsel(sh8, floc1[0], nan)
                            elif scale_mode == 2:
                                floc1[0] = T.simd.vsel(sh8, zero_u, nan)
                            else:
                                base = T.simd.vxor(signb, zero_xor_v, full)
                                isinfn = T.simd.vcmp(
                                    T.simd.vsub(value, value, full), zero_v,
                                    full, op="ne"
                                )
                                floc1[0] = T.simd.vsel(zero_u, base, isinfn)
                                floc1[0] = T.simd.vsel(sh8, floc1[0], nan)
                            T.simd.vsts(
                                codes[buf, i, latent_dim],
                                T.reinterpret(floc1[0], "uint8x256"),
                                full,
                                "PK4_B32",
                            )
        else:
            with T.SimdVF():
                fmax = T.simd.vdup(T.float32(_FP8_MAX), "float32")
                fmin = T.simd.vdup(T.float32(-_FP8_MAX), "float32")
                signmask = T.simd.vdup(T.uint32(0x80), "uint32")
                full = T.simd.pset(32)
                sv = T.simd.vdup(s, "float32")
                invv = T.simd.vdup(inv_s, "float32")
                negsv = T.simd.vneg(sv, full)
                limv = T.simd.vdup(lim, "float32")
                neglimv = T.simd.vneg(limv, full)
                fmax = T.simd.vdup(T.float32(_FP8_MAX), "float32")
                fmin = T.simd.vdup(T.float32(-_FP8_MAX), "float32")
                signmask = T.simd.vdup(T.uint32(0x80), "uint32")
                zero_xor_v = T.simd.vdup(zero_xor, "uint32")
                zero_v = T.simd.vdup(T.float32(0.0), "float32")
                qloc = T.simd.alloc_local((1,), "float32")
                if scale_mode == 1:
                    for i in T.serial(count):
                        if latent_dim > 0:
                            for chunk in T.serial(latent_chunks):
                                src = T.simd.vld(
                                    staged[buf, i, chunk * _LANES], dist="UNPK_B16"
                                )
                                raw = T.reinterpret(src, "uint32x64")
                                value = T.simd.vcvt(src, "float32", part=0)
                                sb = T.simd.vand(
                                    T.simd.vshrs(raw, 8, full), signmask, full
                                )
                                ncode = T.simd.vor(
                                    sb,
                                    T.simd.vdup(T.uint32(0x7F), "uint32"),
                                    full,
                                )
                                zcode = T.simd.vxor(sb, zero_xor_v, full)
                                xc = T.simd.vmin(
                                    T.simd.vmax(value, neglimv, full), limv, full
                                )
                                q0 = T.simd.vmul(xc, invv, full)
                                qloc[0] = q0
                                T.simd.vmadd(qloc[0], negsv, xc, full)
                                T.simd.vmadd(qloc[0], invv, q0, full)
                                qs = T.simd.vmin(
                                    T.simd.vmax(qloc[0], fmin, full), fmax, full
                                )
                                enc = T.simd.vcvt(
                                    qs, "float8_e4m3fn", full,
                                    round="ROUND_R", sat=True, part=0
                                )
                                nan = T.simd.vcmp(value, value, full, op="ne")
                                isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                fixed = T.simd.vsel(
                                    ncode, T.reinterpret(enc, "uint32x64"), nan
                                )
                                fixed = T.simd.vsel(zcode, fixed, isz)
                                T.simd.vsts(
                                    codes[buf, i, chunk * _LANES],
                                    T.reinterpret(fixed, "uint8x256"),
                                    full,
                                    "PK4_B32",
                                )
                        if rope_dim > 0:
                            for chunk in T.serial(rope_chunks):
                                if rope:
                                    src = T.simd.vld(
                                        rotated[buf, i, chunk * _LANES], dist="UNPK_B16"
                                    )
                                else:
                                    src = T.simd.vld(
                                        staged[buf, i, latent_dim + chunk * _LANES],
                                        dist="UNPK_B16",
                                    )
                                raw = T.reinterpret(src, "uint32x64")
                                value = T.simd.vcvt(src, "float32", part=0)
                                sb = T.simd.vand(
                                    T.simd.vshrs(raw, 8, full), signmask, full
                                )
                                ncode = T.simd.vor(
                                    sb,
                                    T.simd.vdup(T.uint32(0x7F), "uint32"),
                                    full,
                                )
                                zcode = T.simd.vxor(sb, zero_xor_v, full)
                                xc = T.simd.vmin(
                                    T.simd.vmax(value, neglimv, full), limv, full
                                )
                                q0 = T.simd.vmul(xc, invv, full)
                                qloc[0] = q0
                                T.simd.vmadd(qloc[0], negsv, xc, full)
                                T.simd.vmadd(qloc[0], invv, q0, full)
                                qs = T.simd.vmin(
                                    T.simd.vmax(qloc[0], fmin, full), fmax, full
                                )
                                enc = T.simd.vcvt(
                                    qs, "float8_e4m3fn", full,
                                    round="ROUND_R", sat=True, part=0
                                )
                                nan = T.simd.vcmp(value, value, full, op="ne")
                                isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                fixed = T.simd.vsel(
                                    ncode, T.reinterpret(enc, "uint32x64"), nan
                                )
                                fixed = T.simd.vsel(zcode, fixed, isz)
                                T.simd.vsts(
                                    codes[buf, i, latent_dim + chunk * _LANES],
                                    T.reinterpret(fixed, "uint8x256"),
                                    full,
                                    "PK4_B32",
                                )
                else:
                    zero_u = T.simd.vdup(T.uint32(0), "uint32")
                    code_pe_u = T.simd.vdup(T.uint32(0x7E), "uint32")
                    code_ne_u = T.simd.vdup(T.uint32(0xFE), "uint32")
                    floc = T.simd.alloc_local((1,), "uint32")
                    for i in T.serial(count):
                        if latent_dim > 0:
                            for chunk in T.serial(latent_chunks):
                                src = T.simd.vld(
                                    staged[buf, i, chunk * _LANES], dist="UNPK_B16"
                                )
                                raw = T.reinterpret(src, "uint32x64")
                                sh8 = T.simd.vshrs(raw, 8, full)
                                value = T.simd.vcvt(src, "float32", part=0)
                                sb = T.simd.vand(sh8, signmask, full)
                                ncode = T.simd.vor(
                                    sb, T.simd.vdup(T.uint32(0x7F), "uint32"), full
                                )
                                nan = T.simd.vcmp(value, value, full, op="ne")
                                isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                if scale_mode == 0:
                                    maxc = T.simd.vsel(
                                        code_ne_u, code_pe_u,
                                        T.simd.vcmp(sb, zero_u, full, op="ne")
                                    )
                                    floc[0] = T.simd.vsel(zero_u, maxc, isz)
                                    floc[0] = T.simd.vsel(ncode, floc[0], nan)
                                elif scale_mode == 2:
                                    floc[0] = T.simd.vsel(ncode, zero_u, nan)
                                else:
                                    base = T.simd.vxor(sb, zero_xor_v, full)
                                    isinfn = T.simd.vcmp(
                                        T.simd.vsub(value, value, full), zero_v,
                                        full, op="ne"
                                    )
                                    floc[0] = T.simd.vsel(zero_u, base, isinfn)
                                    floc[0] = T.simd.vsel(ncode, floc[0], nan)
                                T.simd.vsts(
                                    codes[buf, i, chunk * _LANES],
                                    T.reinterpret(floc[0], "uint8x256"),
                                    full,
                                    "PK4_B32",
                                )
                        if rope_dim > 0:
                            for chunk in T.serial(rope_chunks):
                                if rope:
                                    src = T.simd.vld(
                                        rotated[buf, i, chunk * _LANES], dist="UNPK_B16"
                                    )
                                else:
                                    src = T.simd.vld(
                                        staged[buf, i, latent_dim + chunk * _LANES],
                                        dist="UNPK_B16",
                                    )
                                raw = T.reinterpret(src, "uint32x64")
                                sh8 = T.simd.vshrs(raw, 8, full)
                                value = T.simd.vcvt(src, "float32", part=0)
                                sb = T.simd.vand(sh8, signmask, full)
                                ncode = T.simd.vor(
                                    sb, T.simd.vdup(T.uint32(0x7F), "uint32"), full
                                )
                                nan = T.simd.vcmp(value, value, full, op="ne")
                                isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                if scale_mode == 0:
                                    maxc = T.simd.vsel(
                                        code_ne_u, code_pe_u,
                                        T.simd.vcmp(sb, zero_u, full, op="ne")
                                    )
                                    floc[0] = T.simd.vsel(zero_u, maxc, isz)
                                    floc[0] = T.simd.vsel(ncode, floc[0], nan)
                                elif scale_mode == 2:
                                    floc[0] = T.simd.vsel(ncode, zero_u, nan)
                                else:
                                    base = T.simd.vxor(sb, zero_xor_v, full)
                                    isinfn = T.simd.vcmp(
                                        T.simd.vsub(value, value, full), zero_v,
                                        full, op="ne"
                                    )
                                    floc[0] = T.simd.vsel(zero_u, base, isinfn)
                                    floc[0] = T.simd.vsel(ncode, floc[0], nan)
                                T.simd.vsts(
                                    codes[buf, i, latent_dim + chunk * _LANES],
                                    T.reinterpret(floc[0], "uint8x256"),
                                    full,
                                    "PK4_B32",
                                )

    @T.macro
    def _store_step(Cache, Slots, slots_ub, codes, buf, base, count):
        T.assume(count >= 0)
        T.assume(count <= rows)
        if store_mode == _STORE_SEQ:
            for i in T.serial(count):
                slot = base + i
                if slot >= 0:
                    T.assume(slot < physical_tokens)
                    if no_store_conflict:
                        T.assume_no_conflict(Cache)
                    T.copy(
                        codes[buf, i, 0:width],
                        Cache[slot, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )
        elif stage_slots:
            ng = count // 4
            for g in T.serial(ng):
                i0 = g * 4
                s0 = slots_ub[buf, i0]
                s1 = slots_ub[buf, i0 + 1]
                s2 = slots_ub[buf, i0 + 2]
                s3 = slots_ub[buf, i0 + 3]
                if s0 >= 0:
                    T.assume(s0 < physical_tokens)
                    if no_store_conflict:
                        T.assume_no_conflict(Cache)
                    T.copy(
                        codes[buf, i0, 0:width],
                        Cache[s0, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )
                if s1 >= 0:
                    T.assume(s1 < physical_tokens)
                    if no_store_conflict:
                        T.assume_no_conflict(Cache)
                    T.copy(
                        codes[buf, i0 + 1, 0:width],
                        Cache[s1, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )
                if s2 >= 0:
                    T.assume(s2 < physical_tokens)
                    if no_store_conflict:
                        T.assume_no_conflict(Cache)
                    T.copy(
                        codes[buf, i0 + 2, 0:width],
                        Cache[s2, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )
                if s3 >= 0:
                    T.assume(s3 < physical_tokens)
                    if no_store_conflict:
                        T.assume_no_conflict(Cache)
                    T.copy(
                        codes[buf, i0 + 3, 0:width],
                        Cache[s3, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )
            for r in T.serial(count - ng * 4):
                i = ng * 4 + r
                slot = slots_ub[buf, i]
                if slot >= 0:
                    T.assume(slot < physical_tokens)
                    if no_store_conflict:
                        T.assume_no_conflict(Cache)
                    T.copy(
                        codes[buf, i, 0:width],
                        Cache[slot, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )
        else:
            for i in T.serial(count):
                slot = Slots[base + i]
                if slot >= 0:
                    T.assume(slot < physical_tokens)
                    if no_store_conflict:
                        T.assume_no_conflict(Cache)
                    T.copy(
                        codes[buf, i, 0:width],
                        Cache[slot, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )

    @T.macro
    def _write_manual(KvC, KPe, Cache, Slots, Scale, Positions, CosSin):
        with T.Kernel(blocks) as bx:
            staged = T.alloc_shared((2, rows, width), in_dtype)
            if stage_slots:
                slots_ub = T.alloc_shared((2, row_pad), "int64")
            if not fused_rot:
                rotated = T.alloc_shared((2, rows, rope_dim), in_dtype)
            cos_sin = T.alloc_shared((2, rows, rope_dim), cos_sin_dtype)
            positions_ub = T.alloc_shared((2, row_pad), "int64")
            codes = T.alloc_shared((2, rows, width), "uint8")
            s = T.alloc_var("float32", init=Scale[0])
            inv_s = T.alloc_var("float32", init=T.float32(1.0) / s)
            abs_s = T.alloc_var("float32", init=T.if_then_else(s < T.float32(0.0), -s, s))
            lim = T.alloc_var(
                "float32", init=T.float32(440.0) * abs_s
            )
            zero_xor = T.alloc_var(
                "uint32",
                init=T.if_then_else(s < T.float32(0.0), T.uint32(0x80), T.uint32(0)),
            )
            scale_mode = T.alloc_var("int32", init=1)
            if s == T.float32(0.0):
                scale_mode = 0
            if T.isnan(s):
                scale_mode = 2
            if inv_s == T.float32(0.0) and not T.isnan(s) and s != T.float32(0.0):
                scale_mode = 3
            base_rows = T.alloc_var("int32", init=tokens // blocks)
            rem_rows = T.alloc_var("int32", init=tokens % blocks)
            start_row = T.alloc_var(
                "int32", init=bx * base_rows + T.min(bx, rem_rows)
            )
            extent = T.alloc_var(
                "int32", init=base_rows + T.if_then_else(bx < rem_rows, 1, 0)
            )
            if extent > 0:
                count0 = T.min(rows, extent)
                T.copy(
                    Positions[start_row : start_row + count0],
                    positions_ub[0, 0:count0],
                )
                if stage_slots:
                    T.copy(
                        Slots[start_row : start_row + count0],
                        slots_ub[0, 0:count0],
                    )
                T.ascend_set_flag("MTE2_S", 0)
                if latent_dim > 0:
                    T.copy(
                        KvC[start_row : start_row + count0, :],
                        staged[0, 0:count0, 0:latent_dim],
                        l2_cache_ctrl=load_ctrl,
                    )
                if rope_dim > 0:
                    T.copy(
                        KPe[start_row : start_row + count0, :],
                        staged[0, 0:count0, latent_dim:width],
                        l2_cache_ctrl=load_ctrl,
                    )
                T.ascend_wait_flag("MTE2_S", 0)
                _gather_from_ub(
                    CosSin, cos_sin, positions_ub, count0, 0, max_position
                )
                T.ascend_set_flag("MTE2_V", 0)
                max_step = T.alloc_var("int32", init=T.ceildiv(extent, rows))
                if max_step > 1:
                    nbase0 = start_row + rows
                    ncount0 = T.min(rows, extent - rows)
                    T.copy(
                        Positions[nbase0 : nbase0 + ncount0],
                        positions_ub[1, 0:ncount0],
                    )
                    if stage_slots:
                        T.copy(
                            Slots[nbase0 : nbase0 + ncount0],
                            slots_ub[1, 0:ncount0],
                        )
                    T.ascend_set_flag("MTE2_S", 1)
                    if latent_dim > 0:
                        T.copy(
                            KvC[nbase0 : nbase0 + ncount0, :],
                            staged[1, 0:ncount0, 0:latent_dim],
                            l2_cache_ctrl=load_ctrl,
                        )
                    if rope_dim > 0:
                        T.copy(
                            KPe[nbase0 : nbase0 + ncount0, :],
                            staged[1, 0:ncount0, latent_dim:width],
                            l2_cache_ctrl=load_ctrl,
                        )
                for step in T.serial(max_step):
                    cur = step & 1
                    nxt = 1 - cur
                    base = start_row + step * rows
                    count = T.min(rows, extent - step * rows)
                    T.ascend_wait_flag("MTE2_V", cur)
                    if step >= 2:
                        T.ascend_wait_flag("MTE3_V", cur)
                    if fused_rot:
                        _compute_buffers(
                            staged, staged, cos_sin, codes,
                            s, inv_s, lim, zero_xor, scale_mode,
                            cur, count,
                        )
                    else:
                        _compute_buffers(
                            staged, rotated, cos_sin, codes,
                            s, inv_s, lim, zero_xor, scale_mode,
                            cur, count,
                        )
                    T.ascend_set_flag("V_MTE3", cur)
                    if step + 2 < max_step:
                        T.ascend_set_flag("V_MTE2", cur)
                    if step >= 1:
                        pbase = start_row + (step - 1) * rows
                        pcount = T.min(rows, extent - (step - 1) * rows)
                        T.ascend_wait_flag("V_MTE3", nxt)
                        _store_step(
                            Cache, Slots, slots_ub, codes,
                            nxt, pbase, pcount,
                        )
                        if step + 1 < max_step:
                            T.ascend_set_flag("MTE3_V", nxt)
                    if step + 1 < max_step:
                        nbase = start_row + (step + 1) * rows
                        ncount = T.min(rows, extent - (step + 1) * rows)
                        if step >= 1:
                            T.ascend_wait_flag("V_MTE2", nxt)
                            T.copy(
                                Positions[nbase : nbase + ncount],
                                positions_ub[nxt, 0:ncount],
                            )
                            if stage_slots:
                                T.copy(
                                    Slots[nbase : nbase + ncount],
                                    slots_ub[nxt, 0:ncount],
                                )
                            T.ascend_set_flag("MTE2_S", nxt)
                            if latent_dim > 0:
                                T.copy(
                                    KvC[nbase : nbase + ncount, :],
                                    staged[nxt, 0:ncount, 0:latent_dim],
                                    l2_cache_ctrl=load_ctrl,
                                )
                            if rope_dim > 0:
                                T.copy(
                                    KPe[nbase : nbase + ncount, :],
                                    staged[nxt, 0:ncount, latent_dim:width],
                                    l2_cache_ctrl=load_ctrl,
                                )
                        T.ascend_wait_flag("MTE2_S", nxt)
                        _gather_from_ub(
                            CosSin, cos_sin, positions_ub, ncount, nxt, max_position
                        )
                        T.ascend_set_flag("MTE2_V", nxt)
                    if step + 1 == max_step:
                        T.ascend_wait_flag("V_MTE3", cur)
                        _store_step(
                            Cache, Slots, slots_ub, codes,
                            cur, base, count,
                        )

    @T.macro
    def _write_manual_ring(KvC, KPe, Cache, Slots, Scale, Positions, CosSin):
        with T.Kernel(blocks) as bx:
            staged = T.alloc_shared((vers, rows, width), in_dtype)
            if stage_slots:
                slots_ub = T.alloc_shared((vers, row_pad), "int64")
            if not fused_rot:
                rotated = T.alloc_shared((vers, rows, rope_dim), in_dtype)
            cos_sin = T.alloc_shared((vers, rows, rope_dim), cos_sin_dtype)
            positions_ub = T.alloc_shared((vers, row_pad), "int64")
            codes = T.alloc_shared((vers, rows, width), "uint8")
            s = T.alloc_var("float32", init=Scale[0])
            inv_s = T.alloc_var("float32", init=T.float32(1.0) / s)
            abs_s = T.alloc_var("float32", init=T.if_then_else(s < T.float32(0.0), -s, s))
            lim = T.alloc_var("float32", init=T.float32(440.0) * abs_s)
            zero_xor = T.alloc_var(
                "uint32",
                init=T.if_then_else(s < T.float32(0.0), T.uint32(0x80), T.uint32(0)),
            )
            scale_mode = T.alloc_var("int32", init=1)
            if s == T.float32(0.0):
                scale_mode = 0
            if T.isnan(s):
                scale_mode = 2
            if inv_s == T.float32(0.0) and not T.isnan(s) and s != T.float32(0.0):
                scale_mode = 3
            base_rows = T.alloc_var("int32", init=tokens // blocks)
            rem_rows = T.alloc_var("int32", init=tokens % blocks)
            start_row = T.alloc_var(
                "int32", init=bx * base_rows + T.min(bx, rem_rows)
            )
            extent = T.alloc_var(
                "int32", init=base_rows + T.if_then_else(bx < rem_rows, 1, 0)
            )
            if extent > 0:
                count0 = T.min(rows, extent)
                T.copy(
                    Positions[start_row : start_row + count0],
                    positions_ub[0, 0:count0],
                )
                if stage_slots:
                    T.copy(
                        Slots[start_row : start_row + count0],
                        slots_ub[0, 0:count0],
                    )
                T.ascend_set_flag("MTE2_S", 0)
                if latent_dim > 0:
                    T.copy(
                        KvC[start_row : start_row + count0, :],
                        staged[0, 0:count0, 0:latent_dim],
                        l2_cache_ctrl=load_ctrl,
                    )
                if rope_dim > 0:
                    T.copy(
                        KPe[start_row : start_row + count0, :],
                        staged[0, 0:count0, latent_dim:width],
                        l2_cache_ctrl=load_ctrl,
                    )
                T.ascend_wait_flag("MTE2_S", 0)
                _gather_from_ub(
                    CosSin, cos_sin, positions_ub, count0, 0, max_position
                )
                T.ascend_set_flag("MTE2_V", 0)
                max_step = T.alloc_var("int32", init=T.ceildiv(extent, rows))
                for step in T.serial(max_step):
                    cur = step % vers
                    nxt = (step + 1) % vers
                    base = start_row + step * rows
                    count = T.min(rows, extent - step * rows)
                    T.ascend_wait_flag("MTE2_V", cur)
                    if step >= vers:
                        T.ascend_wait_flag("MTE3_V", cur)
                    if fused_rot:
                        _compute_buffers(
                            staged, staged, cos_sin, codes,
                            s, inv_s, lim, zero_xor, scale_mode,
                            cur, count,
                        )
                    else:
                        _compute_buffers(
                            staged, rotated, cos_sin, codes,
                            s, inv_s, lim, zero_xor, scale_mode,
                            cur, count,
                        )
                    T.ascend_set_flag("V_MTE3", cur)
                    if step + vers < max_step:
                        T.ascend_set_flag("V_MTE2", cur)
                    if step >= 1:
                        prev = (step - 1) % vers
                        pbase = start_row + (step - 1) * rows
                        pcount = T.min(rows, extent - (step - 1) * rows)
                        T.ascend_wait_flag("V_MTE3", prev)
                        _store_step(
                            Cache, Slots, slots_ub, codes,
                            prev, pbase, pcount,
                        )
                        if step - 1 + vers < max_step:
                            T.ascend_set_flag("MTE3_V", prev)
                    if step + 1 < max_step:
                        if step + 1 >= vers:
                            T.ascend_wait_flag("V_MTE2", nxt)
                        nbase = start_row + (step + 1) * rows
                        ncount = T.min(rows, extent - (step + 1) * rows)
                        T.copy(
                            Positions[nbase : nbase + ncount],
                            positions_ub[nxt, 0:ncount],
                        )
                        if stage_slots:
                            T.copy(
                                Slots[nbase : nbase + ncount],
                                slots_ub[nxt, 0:ncount],
                            )
                        T.ascend_set_flag("MTE2_S", nxt)
                        if latent_dim > 0:
                            T.copy(
                                KvC[nbase : nbase + ncount, :],
                                staged[nxt, 0:ncount, 0:latent_dim],
                                l2_cache_ctrl=load_ctrl,
                            )
                        if rope_dim > 0:
                            T.copy(
                                KPe[nbase : nbase + ncount, :],
                                staged[nxt, 0:ncount, latent_dim:width],
                                l2_cache_ctrl=load_ctrl,
                            )
                        T.ascend_wait_flag("MTE2_S", nxt)
                        _gather_from_ub(
                            CosSin, cos_sin, positions_ub, ncount, nxt, max_position
                        )
                        T.ascend_set_flag("MTE2_V", nxt)
                    if step + 1 == max_step:
                        T.ascend_wait_flag("V_MTE3", cur)
                        _store_step(
                            Cache, Slots, slots_ub, codes,
                            cur, base, count,
                        )

    @T.macro
    def _gather_all(CosSin, cos_sin, positions_all, off, count, buf, max_position):
        T.assume(count > 0)
        T.assume(count <= rows)
        ok = T.alloc_var("int32", init=1)
        if count > 0:
            p0 = T.alloc_var("int64", init=positions_all[off])
            if positions_all[off + count - 1] - p0 != T.cast(count - 1, "int64"):
                ok = 0
            else:
                ng = count // 8
                for g in T.serial(ng):
                    i0 = g * 8
                    vb = T.alloc_var("int64", init=p0 + T.cast(i0, "int64"))
                    d0 = positions_all[off + i0 + 0] - vb
                    d1 = positions_all[off + i0 + 1] - (vb + T.cast(1, "int64"))
                    d2 = positions_all[off + i0 + 2] - (vb + T.cast(2, "int64"))
                    d3 = positions_all[off + i0 + 3] - (vb + T.cast(3, "int64"))
                    d4 = positions_all[off + i0 + 4] - (vb + T.cast(4, "int64"))
                    d5 = positions_all[off + i0 + 5] - (vb + T.cast(5, "int64"))
                    d6 = positions_all[off + i0 + 6] - (vb + T.cast(6, "int64"))
                    d7 = positions_all[off + i0 + 7] - (vb + T.cast(7, "int64"))
                    if (d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7) != T.cast(0, "int64"):
                        ok = 0
                for r in T.serial(count - ng * 8):
                    i = ng * 8 + r
                    if positions_all[off + i] != p0 + T.cast(i, "int64"):
                        ok = 0
        if ok == 1 and positions_all[off] >= 0 and positions_all[off] + count <= max_position:
            T.assume(positions_all[off] >= 0)
            T.assume(positions_all[off] + count <= max_position)
            T.copy(
                CosSin[positions_all[off] : positions_all[off] + count, :],
                cos_sin[buf, 0:count, :],
            )
        else:
            r = T.alloc_var("int32", init=0)
            while r < count:
                pstart = T.alloc_var("int64", init=positions_all[off + r])
                run = T.alloc_var("int32", init=1)
                while (
                    r + run < count
                    and positions_all[off + r + run] == pstart + T.cast(run, "int64")
                ):
                    run = run + 1
                T.copy(
                    CosSin[pstart : pstart + run, :],
                    cos_sin[buf, r : r + run, :],
                )
                r = r + run

    @T.macro
    def _store_row_all(Cache, codes, slots_all, buf, i, off, slot):
        if slot >= 0:
            T.assume(slot < physical_tokens)
            T.assume_no_conflict(Cache)
            T.copy(
                codes[buf, i, 0:width],
                Cache[slot, 0:width],
                l2_cache_ctrl=store_ctrl,
            )

    @T.macro
    def _store_step_all(Cache, slots_all, codes, buf, off, count):
        T.assume(count >= 0)
        T.assume(count <= rows)
        ng = count // 4
        for g in T.serial(ng):
            i0 = g * 4
            s0 = slots_all[off + i0]
            s1 = slots_all[off + i0 + 1]
            s2 = slots_all[off + i0 + 2]
            s3 = slots_all[off + i0 + 3]
            _store_row_all(Cache, codes, slots_all, buf, i0, off, s0)
            _store_row_all(Cache, codes, slots_all, buf, i0 + 1, off, s1)
            _store_row_all(Cache, codes, slots_all, buf, i0 + 2, off, s2)
            _store_row_all(Cache, codes, slots_all, buf, i0 + 3, off, s3)
        for r in T.serial(count - ng * 4):
            i = ng * 4 + r
            _store_row_all(Cache, codes, slots_all, buf, i, off, slots_all[off + i])

    @T.macro
    def _write_manual_full(KvC, KPe, Cache, Slots, Scale, Positions, CosSin):
        with T.Kernel(blocks) as bx:
            staged = T.alloc_shared((vers, rows, width), in_dtype)
            cos_sin = T.alloc_shared((vers, rows, rope_dim), cos_sin_dtype)
            codes = T.alloc_shared((vers, rows, width), "uint8")
            positions_all = T.alloc_shared((meta_pad,), "int64")
            slots_all = T.alloc_shared((meta_pad,), "int64")
            s = T.alloc_var("float32", init=Scale[0])
            inv_s = T.alloc_var("float32", init=T.float32(1.0) / s)
            abs_s = T.alloc_var("float32", init=T.if_then_else(s < T.float32(0.0), -s, s))
            lim = T.alloc_var("float32", init=T.float32(440.0) * abs_s)
            zero_xor = T.alloc_var(
                "uint32",
                init=T.if_then_else(s < T.float32(0.0), T.uint32(0x80), T.uint32(0)),
            )
            scale_mode = T.alloc_var("int32", init=1)
            if s == T.float32(0.0):
                scale_mode = 0
            if T.isnan(s):
                scale_mode = 2
            if inv_s == T.float32(0.0) and not T.isnan(s) and s != T.float32(0.0):
                scale_mode = 3
            if fixed_tokens > 0:
                base_rows = fixed_tokens // blocks
                rem_rows = fixed_tokens % blocks
                start_row = T.alloc_var(
                    "int32", init=bx * base_rows + T.min(bx, rem_rows)
                )
                extent = T.alloc_var(
                    "int32", init=base_rows + T.if_then_else(bx < rem_rows, 1, 0)
                )
            else:
                base_rows = T.alloc_var("int32", init=tokens // blocks)
                rem_rows = T.alloc_var("int32", init=tokens % blocks)
                start_row = T.alloc_var(
                    "int32", init=bx * base_rows + T.min(bx, rem_rows)
                )
                extent = T.alloc_var(
                    "int32", init=base_rows + T.if_then_else(bx < rem_rows, 1, 0)
                )
            if extent > 0:
                T.assume(start_row >= 0)
                T.assume(extent > 0)
                T.assume(extent <= meta_pad)
                T.assume(start_row + extent <= tokens)
                T.copy(
                    Positions[start_row : start_row + extent],
                    positions_all[0:extent],
                )
                T.copy(
                    Slots[start_row : start_row + extent],
                    slots_all[0:extent],
                )
                T.ascend_set_flag("MTE2_S", 0)
                max_step = T.alloc_var(
                    "int32",
                    init=1 + T.ceildiv(T.max(extent - pro_rows, 0), rows),
                )
                count0 = T.min(pro_rows, extent)
                T.assume(count0 > 0)
                T.assume(count0 <= pro_rows)
                T.assume(start_row + count0 <= tokens)
                if latent_dim > 0:
                    T.copy(
                        KvC[start_row : start_row + count0, :],
                        staged[0, 0:count0, 0:latent_dim],
                        l2_cache_ctrl=load_ctrl,
                    )
                if rope_dim > 0:
                    T.copy(
                        KPe[start_row : start_row + count0, :],
                        staged[0, 0:count0, latent_dim:width],
                        l2_cache_ctrl=load_ctrl,
                    )
                T.ascend_wait_flag("MTE2_S", 0)
                _gather_all(CosSin, cos_sin, positions_all, 0, count0, 0, max_position)
                T.ascend_set_flag("MTE2_V", 0)
                for step in T.serial(max_step):
                    cur = step % vers
                    T.ascend_wait_flag("MTE2_V", cur)
                    if step >= vers:
                        T.ascend_wait_flag("MTE3_V", cur)
                    soff = T.alloc_var("int32", init=0)
                    scount = T.alloc_var("int32", init=0)
                    if step == 0:
                        scount = T.min(pro_rows, extent)
                    else:
                        soff = pro_rows + (step - 1) * rows
                        scount = T.min(rows, extent - soff)
                    _compute_buffers(
                        staged, staged, cos_sin, codes,
                        s, inv_s, lim, zero_xor, scale_mode,
                        cur, scount,
                    )
                    T.ascend_set_flag("V_MTE3", cur)
                    if step + vers < max_step:
                        T.ascend_set_flag("V_MTE2", cur)
                    if step >= 1:
                        prev = (step - 1) % vers
                        poff = T.alloc_var("int32", init=0)
                        pcount = T.alloc_var("int32", init=0)
                        if step == 1:
                            pcount = T.min(pro_rows, extent)
                        else:
                            poff = pro_rows + (step - 2) * rows
                            pcount = T.min(rows, extent - poff)
                        T.ascend_wait_flag("V_MTE3", prev)
                        _store_step_all(
                            Cache, slots_all, codes, prev, poff, pcount
                        )
                        if step - 1 + vers < max_step:
                            T.ascend_set_flag("MTE3_V", prev)
                    if step + 1 < max_step:
                        nstep = step + 1
                        nxt = (step + 1) % vers
                        noff = T.alloc_var("int32", init=pro_rows + (nstep - 1) * rows)
                        ncount = T.alloc_var("int32", init=T.min(rows, extent - noff))
                        if step + 1 >= vers:
                            T.ascend_wait_flag("V_MTE2", nxt)
                        nbase = start_row + noff
                        T.assume(nbase >= 0)
                        T.assume(ncount > 0)
                        T.assume(ncount <= rows)
                        T.assume(nbase + ncount <= tokens)
                        if latent_dim > 0:
                            T.copy(
                                KvC[nbase : nbase + ncount, :],
                                staged[nxt, 0:ncount, 0:latent_dim],
                                l2_cache_ctrl=load_ctrl,
                            )
                        if rope_dim > 0:
                            T.copy(
                                KPe[nbase : nbase + ncount, :],
                                staged[nxt, 0:ncount, latent_dim:width],
                                l2_cache_ctrl=load_ctrl,
                            )
                        _gather_all(
                            CosSin, cos_sin, positions_all, noff, ncount,
                            nxt, max_position,
                        )
                        T.ascend_set_flag("MTE2_V", nxt)
                    if step + 1 == max_step:
                        T.ascend_wait_flag("V_MTE3", cur)
                        _store_step_all(
                            Cache, slots_all, codes, cur, soff, scount
                        )

    @T.macro
    def _write(KvC, KPe, Cache, Slots, Scale, Positions, CosSin):
        with T.Kernel(blocks) as bx:
            staged = T.alloc_shared((rows, width), in_dtype)
            if stage_slots and not single_row:
                slots_ub = T.alloc_shared((rows,), "int64")
            if rope:
                rotated = T.alloc_shared((rows, rope_dim), in_dtype)
                cos_sin = T.alloc_shared((rows, rope_dim), cos_sin_dtype)
                if not single_row:
                    positions_ub = T.alloc_shared((rows,), "int64")
            codes = T.alloc_shared((payload_elems + _LANES,), "uint8")
            # Scalar prologue, once per block: the single-pass FMA quotient uses a reciprocal
            # and a saturation guard; extreme scales take the cold exact-division branch.
            s = T.alloc_var("float32", init=Scale[0])
            inv_s = T.alloc_var("float32", init=T.float32(1.0) / s)
            abs_s = T.alloc_var("float32", init=T.if_then_else(s < T.float32(0.0), -s, s))
            lim = T.alloc_var(
                "float32", init=T.float32(_FP8_MAX) * abs_s * T.float32(1.0625)
            )
            zero_xor = T.alloc_var(
                "uint32",
                init=T.if_then_else(s < T.float32(0.0), T.uint32(0x80), T.uint32(0)),
            )
            scale_mode = T.alloc_var("int32", init=1)
            if s == T.float32(0.0):
                scale_mode = 0
            if T.isnan(s):
                scale_mode = 2
            if inv_s == T.float32(0.0) and not T.isnan(s) and s != T.float32(0.0):
                scale_mode = 3
            if vers > 1 and not single_row:
                versioned = {staged: vers, codes: vers}
                if stage_slots:
                    versioned[slots_ub] = vers
                if rope:
                    versioned[rotated] = vers
                    versioned[cos_sin] = vers
                    if gather_mode == 3:
                        versioned[positions_ub] = vers
                T.annotate_buffer_versions(versioned)
            if single_row:
                step_bound = 1
            else:
                if split == _SPLIT_BALANCED:
                    base_rows = T.alloc_var("int32", init=tokens // blocks)
                    rem_rows = T.alloc_var("int32", init=tokens % blocks)
                    start_row = T.alloc_var(
                        "int32", init=bx * base_rows + T.min(bx, rem_rows)
                    )
                    extent = T.alloc_var(
                        "int32", init=base_rows + T.if_then_else(bx < rem_rows, 1, 0)
                    )
                    max_step = T.alloc_var("int32", init=T.ceildiv(base_rows + 1, rows))
                else:
                    max_step = T.alloc_var("int32", init=T.ceildiv(tokens, blocks * rows))
                step_bound = max_step
            for step in T.serial(step_bound):
                if single_row:
                    base = bx
                    count = T.if_then_else(bx < tokens, 1, 0)
                    count_eff = 1
                else:
                    if split == _SPLIT_BALANCED:
                        base = start_row + step * rows
                        count = T.min(T.min(rows, extent - step * rows), tokens - base)
                    else:
                        base = (step * blocks + bx) * rows
                        count = T.min(rows, tokens - base)
                    count_eff = count
                if count > 0:
                    if latent_dim > 0:
                        T.copy(
                            KvC[base : base + count_eff, :],
                            staged[:count_eff, 0:latent_dim],
                            l2_cache_ctrl=load_ctrl,
                        )
                    if rope_dim > 0:
                        T.copy(
                            KPe[base : base + count_eff, :],
                            staged[:count_eff, latent_dim:width],
                            l2_cache_ctrl=load_ctrl,
                        )
                        if rope:
                            if single_row:
                                if gather_mode == 0 or gather_mode == 3:
                                    T.copy(CosSin[Positions[base], :], cos_sin[0, :])
                                elif gather_mode == 2:
                                    T.copy(CosSin[base : base + 1, :], cos_sin[0:1, :])
                                else:
                                    cos_sin[0, 0] = cos_sin[0, 0]
                            else:
                                _gather(
                                    Positions, CosSin, cos_sin, base, count_eff,
                                    positions_ub, max_position
                                )
                    if rope:
                        with T.SimtVF(threads=threads):
                            for i, j in T.Parallel(rows, half, coalesced_width=T.int32(1)):
                                if i < count_eff:
                                    if neox:
                                        rl, rr = _rot_pair(
                                            staged[i, latent_dim + j],
                                            staged[i, latent_dim + half + j],
                                            cos_sin[i, j],
                                            cos_sin[i, half + j],
                                            in_dtype,
                                            cos_sin_dtype,
                                        )
                                        rotated[i, j] = rl
                                        rotated[i, half + j] = rr
                                    else:
                                        rl, rr = _rot_pair(
                                            staged[i, latent_dim + 2 * j],
                                            staged[i, latent_dim + 2 * j + 1],
                                            cos_sin[i, j],
                                            cos_sin[i, half + j],
                                            in_dtype,
                                            cos_sin_dtype,
                                        )
                                        rotated[i, 2 * j] = rl
                                        rotated[i, 2 * j + 1] = rr
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        sv = T.simd.vdup(s, "float32")
                        invv = T.simd.vdup(inv_s, "float32")
                        negsv = T.simd.vneg(sv, full)
                        limv = T.simd.vdup(lim, "float32")
                        neglimv = T.simd.vneg(limv, full)
                        fmax = T.simd.vdup(T.float32(_FP8_MAX), "float32")
                        fmin = T.simd.vdup(T.float32(-_FP8_MAX), "float32")
                        signmask = T.simd.vdup(T.uint32(0x80), "uint32")
                        zero_xor_v = T.simd.vdup(zero_xor, "uint32")
                        zero_v = T.simd.vdup(T.float32(0.0), "float32")
                        qloc = T.simd.alloc_local((1,), "float32")
                        if scale_mode == 1:
                            for i in T.serial(count_eff):
                                if latent_dim > 0:
                                    for chunk in T.serial(latent_chunks):
                                        src = T.simd.vld(
                                            staged[i, chunk * _LANES], dist="UNPK_B16"
                                        )
                                        raw = T.reinterpret(src, "uint32x64")
                                        value = T.simd.vcvt(src, "float32", part=0)
                                        sb = T.simd.vand(
                                            T.simd.vshrs(raw, 8, full), signmask, full
                                        )
                                        ncode = T.simd.vor(
                                            sb,
                                            T.simd.vdup(T.uint32(0x7F), "uint32"),
                                            full,
                                        )
                                        zcode = T.simd.vxor(sb, zero_xor_v, full)
                                        xc = T.simd.vmin(
                                            T.simd.vmax(value, neglimv, full), limv, full
                                        )
                                        q0 = T.simd.vmul(xc, invv, full)
                                        qloc[0] = q0
                                        T.simd.vmadd(qloc[0], negsv, xc, full)
                                        T.simd.vmadd(qloc[0], invv, q0, full)
                                        qs = T.simd.vmin(
                                            T.simd.vmax(qloc[0], fmin, full), fmax, full
                                        )
                                        enc = T.simd.vcvt(
                                            qs, "float8_e4m3fn", full,
                                            round="ROUND_R", sat=True, part=0
                                        )
                                        nan = T.simd.vcmp(value, value, full, op="ne")
                                        isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                        fixed = T.simd.vsel(
                                            ncode, T.reinterpret(enc, "uint32x64"), nan
                                        )
                                        fixed = T.simd.vsel(zcode, fixed, isz)
                                        T.simd.vsts(
                                            codes[i * width + chunk * _LANES],
                                            T.reinterpret(fixed, "uint8x256"),
                                            full,
                                            "PK4_B32",
                                        )
                                if rope_dim > 0:
                                    for chunk in T.serial(rope_chunks):
                                        if rope:
                                            src = T.simd.vld(
                                                rotated[i, chunk * _LANES], dist="UNPK_B16"
                                            )
                                        else:
                                            src = T.simd.vld(
                                                staged[i, latent_dim + chunk * _LANES],
                                                dist="UNPK_B16",
                                            )
                                        raw = T.reinterpret(src, "uint32x64")
                                        value = T.simd.vcvt(src, "float32", part=0)
                                        sb = T.simd.vand(
                                            T.simd.vshrs(raw, 8, full), signmask, full
                                        )
                                        ncode = T.simd.vor(
                                            sb,
                                            T.simd.vdup(T.uint32(0x7F), "uint32"),
                                            full,
                                        )
                                        zcode = T.simd.vxor(sb, zero_xor_v, full)
                                        xc = T.simd.vmin(
                                            T.simd.vmax(value, neglimv, full), limv, full
                                        )
                                        q0 = T.simd.vmul(xc, invv, full)
                                        qloc[0] = q0
                                        T.simd.vmadd(qloc[0], negsv, xc, full)
                                        T.simd.vmadd(qloc[0], invv, q0, full)
                                        qs = T.simd.vmin(
                                            T.simd.vmax(qloc[0], fmin, full), fmax, full
                                        )
                                        enc = T.simd.vcvt(
                                            qs, "float8_e4m3fn", full,
                                            round="ROUND_R", sat=True, part=0
                                        )
                                        nan = T.simd.vcmp(value, value, full, op="ne")
                                        isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                        fixed = T.simd.vsel(
                                            ncode, T.reinterpret(enc, "uint32x64"), nan
                                        )
                                        fixed = T.simd.vsel(zcode, fixed, isz)
                                        T.simd.vsts(
                                            codes[i * width + latent_dim + chunk * _LANES],
                                            T.reinterpret(fixed, "uint8x256"),
                                            full,
                                            "PK4_B32",
                                        )
                        else:
                            zero_u = T.simd.vdup(T.uint32(0), "uint32")
                            code_pe_u = T.simd.vdup(T.uint32(0x7E), "uint32")
                            code_ne_u = T.simd.vdup(T.uint32(0xFE), "uint32")
                            floc = T.simd.alloc_local((1,), "uint32")
                            for i in T.serial(count_eff):
                                if latent_dim > 0:
                                    for chunk in T.serial(latent_chunks):
                                        src = T.simd.vld(
                                            staged[i, chunk * _LANES], dist="UNPK_B16"
                                        )
                                        raw = T.reinterpret(src, "uint32x64")
                                        sh8 = T.simd.vshrs(raw, 8, full)
                                        value = T.simd.vcvt(src, "float32", part=0)
                                        sb = T.simd.vand(sh8, signmask, full)
                                        ncode = T.simd.vor(
                                            sb, T.simd.vdup(T.uint32(0x7F), "uint32"), full
                                        )
                                        nan = T.simd.vcmp(value, value, full, op="ne")
                                        isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                        if scale_mode == 0:
                                            maxc = T.simd.vsel(
                                                code_ne_u, code_pe_u,
                                                T.simd.vcmp(sb, zero_u, full, op="ne")
                                            )
                                            floc[0] = T.simd.vsel(zero_u, maxc, isz)
                                            floc[0] = T.simd.vsel(ncode, floc[0], nan)
                                        elif scale_mode == 2:
                                            floc[0] = T.simd.vsel(ncode, zero_u, nan)
                                        else:
                                            zbase = T.simd.vxor(sb, zero_xor_v, full)
                                            isinfn = T.simd.vcmp(
                                                T.simd.vsub(value, value, full), zero_v,
                                                full, op="ne"
                                            )
                                            floc[0] = T.simd.vsel(zero_u, zbase, isinfn)
                                            floc[0] = T.simd.vsel(ncode, floc[0], nan)
                                        T.simd.vsts(
                                            codes[i * width + chunk * _LANES],
                                            T.reinterpret(floc[0], "uint8x256"),
                                            full,
                                            "PK4_B32",
                                        )
                                if rope_dim > 0:
                                    for chunk in T.serial(rope_chunks):
                                        if rope:
                                            src = T.simd.vld(
                                                rotated[i, chunk * _LANES], dist="UNPK_B16"
                                            )
                                        else:
                                            src = T.simd.vld(
                                                staged[i, latent_dim + chunk * _LANES],
                                                dist="UNPK_B16",
                                            )
                                        raw = T.reinterpret(src, "uint32x64")
                                        sh8 = T.simd.vshrs(raw, 8, full)
                                        value = T.simd.vcvt(src, "float32", part=0)
                                        sb = T.simd.vand(sh8, signmask, full)
                                        ncode = T.simd.vor(
                                            sb, T.simd.vdup(T.uint32(0x7F), "uint32"), full
                                        )
                                        nan = T.simd.vcmp(value, value, full, op="ne")
                                        isz = T.simd.vcmp(value, zero_v, full, op="eq")
                                        if scale_mode == 0:
                                            maxc = T.simd.vsel(
                                                code_ne_u, code_pe_u,
                                                T.simd.vcmp(sb, zero_u, full, op="ne")
                                            )
                                            floc[0] = T.simd.vsel(zero_u, maxc, isz)
                                            floc[0] = T.simd.vsel(ncode, floc[0], nan)
                                        elif scale_mode == 2:
                                            floc[0] = T.simd.vsel(ncode, zero_u, nan)
                                        else:
                                            zbase = T.simd.vxor(sb, zero_xor_v, full)
                                            isinfn = T.simd.vcmp(
                                                T.simd.vsub(value, value, full), zero_v,
                                                full, op="ne"
                                            )
                                            floc[0] = T.simd.vsel(zero_u, zbase, isinfn)
                                            floc[0] = T.simd.vsel(ncode, floc[0], nan)
                                        T.simd.vsts(
                                            codes[i * width + latent_dim + chunk * _LANES],
                                            T.reinterpret(floc[0], "uint8x256"),
                                            full,
                                            "PK4_B32",
                                        )
                    if single_row:
                        slot = base if store_mode == _STORE_SEQ else Slots[base]
                        if slot >= 0:
                            if no_store_conflict:
                                T.assume_no_conflict(Cache)
                            T.copy(
                                codes[0:width],
                                Cache[slot, 0:width],
                                l2_cache_ctrl=store_ctrl,
                            )
                    else:
                        if stage_slots:
                            T.copy(Slots[base : base + count], slots_ub[:count])
                        for i in T.serial(rows):
                            if i < count:
                                if store_mode == _STORE_SEQ:
                                    slot = base + i
                                elif stage_slots:
                                    slot = slots_ub[i]
                                else:
                                    slot = Slots[base + i]
                                if slot >= 0:
                                    if no_store_conflict:
                                        T.assume_no_conflict(Cache)
                                    T.copy(
                                        codes[i * width : (i + 1) * width],
                                        Cache[slot, 0:width],
                                        l2_cache_ctrl=store_ctrl,
                                    )

    if rope:

        @T.prim_func
        def _mla_cache_write_fp8_rope2d_rope(
            KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
            KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
            Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
            Slots: T.Tensor((tokens,), "int64"),  # type: ignore
            Scale: T.Tensor((1,), "float32"),  # type: ignore
            Positions: T.Tensor((tokens,), "int64"),  # type: ignore
            CosSin: T.Tensor((max_position, rope_dim), cos_sin_dtype),  # type: ignore
        ) -> None:
            if manual_full:
                _write_manual_full(KvC, KPe, Cache, Slots, Scale, Positions, CosSin)
            elif manual:
                if vers > 2:
                    _write_manual_ring(KvC, KPe, Cache, Slots, Scale, Positions, CosSin)
                else:
                    _write_manual(KvC, KPe, Cache, Slots, Scale, Positions, CosSin)
            else:
                _write(KvC, KPe, Cache, Slots, Scale, Positions, CosSin)

        pass_configs = {tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True}
        if manual:
            pass_configs[tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE] = False
            pass_configs[tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE] = True
        return tilelang.compile(_mla_cache_write_fp8_rope2d_rope, target="ascend", out_idx=[], pass_configs=pass_configs)

    @T.prim_func
    def _mla_cache_write_fp8_rope2d(
        KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
        KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
        Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
        Slots: T.Tensor((tokens,), "int64"),  # type: ignore
        Scale: T.Tensor((1,), "float32"),  # type: ignore
    ) -> None:
        _write(KvC, KPe, Cache, Slots, Scale, None, None)

    return tilelang.compile(_mla_cache_write_fp8_rope2d, target="ascend", out_idx=[], pass_configs={tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True})


class AscendMLAKVCacheWriteFp8Rope2DKernel(AscendMLAKVCacheWriteKernel):
    """Aligned FP8 MLA cache write: single-pass FMA quant plus batched RoPE gather."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None
    preferred_over = frozenset({"ascend", "ascend-mla-fp8-simd", "ascend-mla-fp8-fastdiv"})

    @classmethod
    def refusal(cls, call: MLAKVCacheWriteCall) -> str | None:
        if not _enabled():
            return (
                f"{_GATE_ENV} is off; the fast-division image serves "
                f"(needs {_FASTDIV_ENV} and {_SIMD_ENV} on)"
            )
        if call.cache_dtype != torch.float8_e4m3fn:
            return "the SimdVF FP8 stage serves a float8_e4m3fn cache only"
        if call.latent_dim % _LANES or call.rope_dim % _LANES:
            return (
                "the SimdVF FP8 stage needs latent_dim and rope_dim divisible by "
                f"{_LANES}, got {call.latent_dim} and {call.rope_dim}"
            )
        if not (call.fuse_rope and call.rope_dim > 0):
            return "the batched RoPE gather serves a fused-RoPE call only"
        return AscendMLAKVCacheWriteKernel.refusal(call)

    def __init__(self, call: MLAKVCacheWriteCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        Kernel.__init__(self, device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.quantized = True
        self.rope = call.fuse_rope and call.rope_dim > 0
        self.physical_tokens = call.physical_tokens
        self.row_width = call.row_width
        mode = os.environ.get(_MODE_ENV, "").strip()
        blocks = _vector_blocks()
        rows = _ROWS or 16
        split = os.environ.get(_SPLIT_ENV, "") or _DEFAULT_SPLIT
        store_l2 = _l2_mode_from_env(_STORE_L2_ENV, _STORE_L2_DEFAULT, forbidden=(4, 6))
        load_l2 = _l2_mode_from_env(_LOAD_L2_ENV, _LOAD_L2_NOTALLOC)
        dstr = self.dtype_to_str(call.dtype)
        cdstr = self.dtype_to_str(call.cos_sin_dtype) if call.fuse_rope else None
        shape = (
            call.latent_dim,
            call.rope_dim,
            self.physical_tokens,
            dstr,
            self.dtype_to_str(call.cache_dtype),
            call.rope_layout if call.fuse_rope else None,
            cdstr,
            call.max_position if call.fuse_rope else 0,
            rows,
            _THREADS,
            blocks,
            int(mode) if mode else _DEFAULT_MODE,
            os.environ.get(_STORE_ENV, "") or _DEFAULT_STORE_MODE,
            split,
        )
        slim_tokens_factory = None
        if (
            self.rope
            and call.rope_dim == 64
            and call.latent_dim % _LANES == 0
            and dstr in ("bfloat16", "float16")
            and cdstr in ("float32", "float16", "bfloat16")
        ):
            def _single_slim_for_tokens(tokens):
                if tokens <= 0 or tokens > blocks:
                    return None
                return functools.partial(
                    _mla_cache_write_fp8_rope2d_single_kernel,
                    call.latent_dim,
                    call.rope_dim,
                    self.physical_tokens,
                    dstr,
                    self.dtype_to_str(call.cache_dtype),
                    call.rope_layout,
                    cdstr,
                    call.max_position,
                    min(blocks, tokens) if _SHRINK_SINGLE else blocks,
                    store_l2,
                    load_l2,
                )

            slim_tokens_factory = _single_slim_for_tokens
        select_factory = None
        if (
            self.rope
            and call.rope_dim == 64
            and dstr == "bfloat16"
            and cdstr == "float32"
        ):
            pro_env = _ROPE2D_PRO_ROWS

            def _select_full_meta(tokens, vers, single_row):
                if vers <= 1 or single_row:
                    return None
                max_rows = (tokens + blocks - 1) // blocks
                if max_rows > 256:
                    return None
                mpad = ((max_rows + 3) // 4) * 4
                pr = pro_env if 0 < pro_env <= rows else rows
                return _mla_cache_write_fp8_rope2d_kernel(
                    *shape,
                    vers,
                    store_l2,
                    load_l2,
                    False,
                    True,
                    mpad,
                    pr,
                    tokens if tokens == 4096 else 0,
                )

            select_factory = _select_full_meta
        self._run = _StepGatedRun(
            lambda vers, single_row: _mla_cache_write_fp8_rope2d_kernel(
                *shape,
                vers,
                store_l2,
                load_l2,
                single_row=single_row,
            ),
            _DEFAULT_VERS_FP8,
            os.environ.get(_VERS_ENV, ""),
            blocks,
            rows,
            split,
            select_factory=select_factory,
            slim_tokens_factory=slim_tokens_factory,
        )


register_kernel_type(
    "MLAKVCacheWriteFwdOp", "ascend-mla-fp8-rope2d", AscendMLAKVCacheWriteFp8Rope2DKernel
)
