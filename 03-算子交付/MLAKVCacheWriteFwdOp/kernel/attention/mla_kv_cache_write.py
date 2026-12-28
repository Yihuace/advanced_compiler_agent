"""Ascend 950 MLA latent cache write: stage a step's rows in UB and scatter them by slot.

A block stages a few tokens' whole rows in UB — ``kv_c`` beside ``k_pe``, which is the row the
cache stores — and then stores each row once, at the slot its token names, so the loads never
wait on a slot and a token costs one scatter store. A geometry whose row addresses are 32-byte
aligned moves both ways by DMA; any other moves them one lane at a time, because the scatter
store's DMA needs an aligned address and a cache row is not always one. Fused RoPE rotates the
staged rope columns in float32 and rounds them once to the payload dtype. An FP8 cache divides
each value by the scale in float32, saturates it at the E4M3FN maximum and encodes it with the
vector converter's round-to-nearest-even; a NaN is written as its own code, which the
hardware's saturating conversion does not do.
"""

import functools
import os
from typing import Callable, ClassVar, Optional

import tilelang
import tilelang.ascend.language as T
import torch

from tileops.backend import register_kernel_type
from tileops.kernels.attention.call_spec import (
    MLAKVCacheWriteCall,
    MLAKVCacheWriteFwdInterface,
)
from tileops.kernels.kernel_base import Kernel

__all__ = ["AscendMLAKVCacheWriteKernel"]

# Values one float32 vector instruction covers. The encoding pass runs unmasked, so the
# staged quotient is read a whole number of these at a time.
_LANES = 64
# The greatest finite E4M3FN magnitude: the stored quotient saturates here, as the reference
# clamps before its cast.
_FP8_MAX = 448.0
# Bytes one MTE transfer must start on: an unaligned scatter store raises a vector-core
# error, so a cache row that is not a whole number of these moves element by element.
_MTE_ALIGNMENT = 32
# Tokens one block stages per step. The scatter store is one DMA a token whatever the batch,
# so a step only reaches the memory system's throughput if it has enough stores in flight;
# the environment switch exists to measure that without rebuilding the batching in place.
# 64 rows is the 16-bit path's best measured step; an FP8 cache stages its quotient and its
# codes beside the row (about 111 KB more at 64 rows) and keeps 32 so the block stays inside
# the vector unit's memory.
_ROWS = int(os.environ.get("TILEOPS_VECA_MLA_ROWS", "0"))
_ROWS_16BIT = 24
_PRO_ROWS = int(os.environ.get("TILEOPS_VECA_MLA_PRO_ROWS", "16"))
_ROWS_FP8 = 32
# Threads one block runs its element-wise passes with.
_THREADS = 256
# A step's positions are usually consecutive, so the cos/sin rows they name form one
# two-dimensional run that a single transfer can stage (the previous program issued a gather a
# token). That path needs a transfer whose base is read from shared memory, which was never
# compiled on this round's cards, so it is off by default and enabled by the environment
# switch once it has passed the gate on a working device.
_ROPE_RUN_ENV = "TILEOPS_VECA_MLA_ROPE_RUN"
# Bytes of one element of each dtype the kernel stages or stores.
_ELEM_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float8_e4m3fn": 1}


# The launch count can be pinned instead of queried: the driver's property call blocks on a
# card whose device info cannot be read (4 on this machine never returns), and a card that
# cannot report its core count still runs the kernel.
_BLOCKS_ENV = "TILEOPS_VECA_MLA_BLOCKS"

# How the scatter store is issued. The program the original form generated drained the store
# pipe (``asc_sync_pipe(PIPE_MTE3)``) before every single row, because the store's
# destination is the slot the token names and the scheduler cannot prove that two of them
# miss each other; it also read each slot with a scalar load from global memory. Both cost
# the store loop its throughput: the rows went out one at a time instead of as a stream.
# The op's contract makes distinct non-negative slots the caller's obligation, so the
# disjointness is declarable, and a step's slots can be staged once like its payload. The
# switch picks which repairs a build carries so they can be measured apart; the default is
# the form that has passed the gate.
_STORE_ENV = "TILEOPS_W4_MLA_STORE"
_STORE_BASE = "base"
_STORE_SLOT = "slot"
_STORE_NOCONF = "noconf"
_STORE_BOTH = "both"
# Measurement only, and it stores the WRONG rows on purpose: ignore the slots and store row i
# to cache row base + i, so the run moves the same bytes in the same shapes through a
# sequential address pattern. Isolates how much of the remaining time is the scatter itself
# rather than the kernel's issue rate. Never use it for a correctness result.
_STORE_SEQ = "seq-timing-only"
_STORE_MODES = (_STORE_BASE, _STORE_SLOT, _STORE_NOCONF, _STORE_BOTH, _STORE_SEQ)
_DEFAULT_STORE_MODE = _STORE_BOTH

# How tokens are handed out to blocks. The flat form gives every block the same slice of a
# round, so the last round is thin: with 16384 tokens, 56 blocks and 32 rows a round it is
# 256 tokens wide, and 8 of the 56 blocks carry it while the rest idle. The balanced form
# fixes each block to the same number of rows first and then walks them in rows-sized
# steps, so every block has the same total and the last round still uses them all; the
# difference is the whole tail round's lost parallelism.
_SPLIT_ENV = "TILEOPS_W4_MLA_SPLIT"
_SPLIT_FLAT = "flat"
_SPLIT_BALANCED = "balanced"
_DEFAULT_SPLIT = _SPLIT_BALANCED

# Versions of the staged payload. One version makes a step's loads wait for the previous
# step's stores to finish reading the row buffer, so a block's read and write directions
# alternate; with two the next step's loads are issued while the previous step's stores are
# still draining, which is the last few percent between the current time and the memory
# system's copy speed.
_VERS_ENV = "TILEOPS_W4_MLA_VERS"
_DEFAULT_VERS = 1
# Non-RoPE 16-bit prefill overlaps steps with two staged versions; rope 16-bit
# (kimi) is single-step and keeps one version to avoid extra buffer indexing.
_DEFAULT_VERS_NOROPE = 2
# FP8 kernels use two versions by default (TILEOPS_W4_MLA_VERS overrides both).
_DEFAULT_VERS_FP8 = 2

# L2 cache policy of the two directions, for the same reason as the causal-conv update: the
# compiler's UB->GM default (`NOTALLOC_KEEP`, copy.h `kStoreDefaultL2CacheCtrl = 4`) sends the
# 18.9 MB the prefill case writes straight to HBM. This cache is 150 MB, so the write cannot
# all be absorbed, but the 1 GiB flush that precedes the timed window leaves L2 full of clean
# lines: a write that allocates (`WBH_FV` = 8) lands in L2 and evicts a clean line for free,
# so the HBM side of the kernel is the read. The payload loads are streaming and never
# re-read, so they are told not to allocate (`NOTALLOC_KEEP` = 4). 0 keeps the default.
_STORE_L2_ENV = "TILEOPS_W4_MLA_STORE_L2"
_LOAD_L2_ENV = "TILEOPS_W4_MLA_LOAD_L2"
_STORE_L2_WRITE_BACK = 8
_STORE_L2_DEFAULT = 0
_LOAD_L2_NOTALLOC = 4


@functools.lru_cache(maxsize=1)
def _vector_blocks(fallback: int = 56) -> int:
    """The SKU's live vector-core count, or *fallback* when the driver cannot report one."""
    forced = os.environ.get(_BLOCKS_ENV, "")
    if forced:
        return int(forced)
    from tilelang.carver.arch.driver import get_num_vector_cores

    try:
        queried = get_num_vector_cores(device_id=0)
    except Exception:
        queried = None
    return int(queried) if queried else fallback


def _row_aligned(*widths: int) -> bool:
    """Whether every named row width in bytes starts an MTE transfer on its alignment."""
    return all(width % _MTE_ALIGNMENT == 0 for width in widths)


def _l2_mode_from_env(name: str, default: int, forbidden: tuple[int, ...] = ()) -> int:
    """Read an explicit integer L2 hint; 0 must stay 0 rather than falling back to None."""
    raw = os.environ.get(name, "").strip()
    value = int(raw) if raw else int(default)
    if value in forbidden:
        raise ValueError(f"{name}={value} is forbidden: store NOTALLOC modes regress writes")
    return value


class _StepGatedRun:
    """Compile the staged-payload version count from the call's step count.

    A single step gets one staged version: there is no next step to overlap with, and the
    versioned addressing only adds prologue and event work.  A call that needs two or more
    steps gets two staged versions so a step's loads can issue while the previous store
    drains.  ``TILEOPS_W4_MLA_VERS`` still overrides the choice explicitly.
    """

    def __init__(self, factory, default_vers, env_value, blocks, rows, split,
                 slim_factory=None, slim_max_rows: int = 0,
                 select_factory=None, slim_tokens_factory=None):
        self._factory = factory
        self._default = int(default_vers)
        self._override = env_value.strip()
        self._blocks = int(blocks)
        self._rows = int(rows)
        self._split = split
        self._slim_factory = slim_factory
        self._slim_max_rows = int(slim_max_rows)
        self._select_factory = select_factory
        self._slim_tokens_factory = slim_tokens_factory

    def _vers_for(self, tokens: int) -> int:
        if self._override:
            return int(self._override)
        if self._split == _SPLIT_BALANCED:
            max_step = (tokens // self._blocks) // self._rows + 1
        else:
            span = self._blocks * self._rows
            max_step = (tokens + span - 1) // span
        return 1 if max_step <= 1 else 2

    def __call__(self, *args):
        tokens = int(args[0].shape[0])
        if self._slim_factory is not None and self._slim_max_rows > 0:
            max_rows = (tokens + self._blocks - 1) // self._blocks
            if max_rows <= self._slim_max_rows:
                return self._slim_factory()(*args)
        if self._slim_tokens_factory is not None:
            slim_factory_for_tokens = self._slim_tokens_factory(tokens)
            if slim_factory_for_tokens is not None:
                return slim_factory_for_tokens()(*args)
        vers = self._vers_for(tokens)
        single_row = (
            self._split == _SPLIT_BALANCED
            and vers == 1
            and tokens <= min(self._blocks, 56)
        )
        if self._select_factory is not None:
            selected = self._select_factory(tokens, vers, single_row)
            if selected is not None:
                return selected(*args)
        return self._factory(vers, single_row)(*args)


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
def _mla_cache_write_small_rope16_kernel(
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
    max_rows: int = 4,
    fixed_tokens: int = 0,
) -> Callable:
    tokens = T.dynamic("tokens")
    width = latent_dim + rope_dim
    neox = rope_layout == "neox"
    is_bf16 = in_dtype == "bfloat16"
    store_ctrl = int(store_l2)
    load_ctrl = int(load_l2)

    @T.macro
    def _gather_small(CosSin, cos_sin, positions_ub, count):
        r = T.alloc_var("int32", init=0)
        while r < count:
            pstart = T.alloc_var("int64", init=positions_ub[r])
            run = T.alloc_var("int32", init=1)
            while (
                r + run < count
                and positions_ub[r + run] == pstart + T.cast(run, "int64")
            ):
                run = run + 1
            T.copy(
                CosSin[pstart : pstart + run, :],
                cos_sin[r : r + run, :],
            )
            r = r + run

    @T.prim_func
    def _mla_cache_write_small_rope16(
        KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
        KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
        Cache: T.Tensor((physical_tokens, width), cache_dtype),  # type: ignore
        Slots: T.Tensor((tokens,), "int64"),  # type: ignore
        Positions: T.Tensor((tokens,), "int64"),  # type: ignore
        CosSin: T.Tensor((max_position, rope_dim), cos_sin_dtype),  # type: ignore
    ) -> None:
        with T.Kernel(blocks) as bx:
            staged = T.alloc_shared((max_rows, width), in_dtype)
            cos_sin = T.alloc_shared((max_rows, rope_dim), cos_sin_dtype)
            positions_ub = T.alloc_shared((max_rows,), "int64")
            slots_ub = T.alloc_shared((max_rows,), "int64")
            if fixed_tokens > 0 and fixed_tokens % blocks == 0 and fixed_tokens // blocks <= max_rows:
                bf = fixed_tokens // blocks
                start_row = bx * bf
                extent = bf
                count = bf
            else:
                if blocks == 56:
                    base_rows = T.alloc_var("int32", init=0)
                    if tokens >= 56:
                        base_rows = 1
                    if tokens >= 112:
                        base_rows = 2
                    if tokens >= 168:
                        base_rows = 3
                    if tokens >= 224:
                        base_rows = 4
                    rem_rows = T.alloc_var("int32", init=tokens - base_rows * 56)
                else:
                    base_rows = T.alloc_var("int32", init=tokens // blocks)
                    rem_rows = T.alloc_var("int32", init=tokens % blocks)
                start_row = T.alloc_var(
                    "int32", init=bx * base_rows + T.min(bx, rem_rows)
                )
                extent = T.alloc_var(
                    "int32", init=base_rows + T.if_then_else(bx < rem_rows, 1, 0)
                )
                count = T.alloc_var("int32", init=T.min(max_rows, extent))
            if extent > 0:
                T.copy(
                    Positions[start_row : start_row + count],
                    positions_ub[0:count],
                )
                T.ascend_set_flag("MTE2_S", 0)
                if latent_dim > 0:
                    T.copy(
                        KvC[start_row : start_row + count, :],
                        staged[0:count, 0:latent_dim],
                        l2_cache_ctrl=load_ctrl,
                    )
                if rope_dim > 0:
                    T.copy(
                        KPe[start_row : start_row + count, :],
                        staged[0:count, latent_dim:width],
                        l2_cache_ctrl=load_ctrl,
                    )
                T.ascend_wait_flag("MTE2_S", 0)
                _gather_small(CosSin, cos_sin, positions_ub, count)
                T.ascend_set_flag("MTE2_V", 0)
                T.copy(
                    Slots[start_row : start_row + count],
                    slots_ub[0:count],
                )
                T.ascend_set_flag("MTE2_S", 1)
                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    m16 = T.simd.pset(16)
                    idxu = T.reinterpret(
                        T.simd.vci(T.int32(0), "int32"), "uint32x64"
                    )
                    dup1u = T.simd.vdup(T.uint32(1), "uint32")
                    dup31u = T.simd.vdup(T.uint32(31), "uint32")
                    dup32u = T.simd.vdup(T.uint32(32), "uint32")
                    zero_u = T.simd.vdup(T.uint32(0), "uint32")
                    sign_u = T.simd.vdup(T.uint32(0x80000000), "uint32")
                    ffff = T.simd.vdup(T.uint32(0xFFFF), "uint32")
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
                    for i in T.serial(count):
                        rsrc = T.simd.vld(
                            staged[i, latent_dim], dist="UNPK_B16"
                        )
                        raw_in = T.reinterpret(rsrc, "uint32x64")
                        xv = T.simd.vcvt(rsrc, "float32", m16, part=0)
                        if cos_sin_dtype == "float32":
                            csin = T.simd.vld(cos_sin[i, 0])
                        else:
                            csrc = T.simd.vld(
                                cos_sin[i, 0], dist="UNPK_B16"
                            )
                            csin = T.simd.vcvt(
                                csrc, "float32", m16, part=0
                            )
                        cv = T.simd.vselr(csin, idx_c)
                        sraw = T.simd.vselr(csin, idx_s)
                        svec = T.reinterpret(
                            T.simd.vxor(
                                T.reinterpret(sraw, "uint32x64"),
                                signflip, full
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
                            fixed = T.simd.vsel(ffff, raw_rot, nanr)
                        else:
                            raw_swap = T.reinterpret(
                                T.simd.vselr(
                                    T.reinterpret(raw_in, "float32x64"),
                                    idx_swap
                                ),
                                "uint32x64",
                            )
                            mask16 = T.simd.vdup(T.uint32(0x7FFF), "uint32")
                            nanlim = T.simd.vdup(T.uint32(0x7C00), "uint32")
                            p_nan = T.simd.vcmp(
                                T.simd.vand(raw_swap, mask16, full),
                                nanlim, full, op="gt"
                            )
                            s_nan = T.simd.vcmp(
                                T.simd.vand(raw_in, mask16, full),
                                nanlim, full, op="gt"
                            )
                            p_code = T.simd.vor(
                                raw_swap,
                                T.simd.vdup(T.uint32(0x0200), "uint32"),
                                full,
                            )
                            s_code = T.simd.vor(
                                raw_in,
                                T.simd.vdup(T.uint32(0x0200), "uint32"),
                                full,
                            )
                            default_code = T.simd.vdup(
                                T.uint32(0xFE00), "uint32"
                            )
                            inner = T.simd.vsel(s_code, default_code, s_nan)
                            code_bits = T.simd.vsel(p_code, inner, p_nan)
                            fixed = T.simd.vsel(code_bits, raw_rot, nanr)
                        T.simd.vsts(
                            staged[i, latent_dim],
                            T.reinterpret(fixed, in_dtype + "x128"),
                            full,
                            dist="PK_B32",
                            extent=64,
                        )
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.ascend_wait_flag("MTE2_S", 1)
                s0 = T.alloc_var("int64", init=slots_ub[0])
                if s0 >= 0:
                    T.assume(s0 < physical_tokens)
                    T.assume_no_conflict(Cache)
                    T.copy(
                        staged[0, :],
                        Cache[s0, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )
                if count > 1:
                    s1 = T.alloc_var("int64", init=slots_ub[1])
                    if s1 >= 0:
                        T.assume(s1 < physical_tokens)
                        T.assume_no_conflict(Cache)
                        T.copy(
                            staged[1, :],
                            Cache[s1, 0:width],
                            l2_cache_ctrl=store_ctrl,
                        )
                if count > 2:
                    s2 = T.alloc_var("int64", init=slots_ub[2])
                    if s2 >= 0:
                        T.assume(s2 < physical_tokens)
                        T.assume_no_conflict(Cache)
                        T.copy(
                            staged[2, :],
                            Cache[s2, 0:width],
                            l2_cache_ctrl=store_ctrl,
                        )
                if count > 3:
                    s3 = T.alloc_var("int64", init=slots_ub[3])
                    if s3 >= 0:
                        T.assume(s3 < physical_tokens)
                        T.assume_no_conflict(Cache)
                        T.copy(
                            staged[3, :],
                            Cache[s3, 0:width],
                            l2_cache_ctrl=store_ctrl,
                        )
                if max_rows > 4 and count > 4:
                        s4 = T.alloc_var("int64", init=slots_ub[4])
                        if s4 >= 0:
                            T.assume(s4 < physical_tokens)
                            T.assume_no_conflict(Cache)
                            T.copy(
                                staged[4, :],
                                Cache[s4, 0:width],
                                l2_cache_ctrl=store_ctrl,
                            )
                if max_rows > 5 and count > 5:
                        s5 = T.alloc_var("int64", init=slots_ub[5])
                        if s5 >= 0:
                            T.assume(s5 < physical_tokens)
                            T.assume_no_conflict(Cache)
                            T.copy(
                                staged[5, :],
                                Cache[s5, 0:width],
                                l2_cache_ctrl=store_ctrl,
                            )
                if max_rows > 6 and count > 6:
                        s6 = T.alloc_var("int64", init=slots_ub[6])
                        if s6 >= 0:
                            T.assume(s6 < physical_tokens)
                            T.assume_no_conflict(Cache)
                            T.copy(
                                staged[6, :],
                                Cache[s6, 0:width],
                                l2_cache_ctrl=store_ctrl,
                            )
                if max_rows > 7 and count > 7:
                        s7 = T.alloc_var("int64", init=slots_ub[7])
                        if s7 >= 0:
                            T.assume(s7 < physical_tokens)
                            T.assume_no_conflict(Cache)
                            T.copy(
                                staged[7, :],
                                Cache[s7, 0:width],
                                l2_cache_ctrl=store_ctrl,
                            )

    return tilelang.compile(
        _mla_cache_write_small_rope16,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        },
    )


@functools.lru_cache(maxsize=64)
def _mla_cache_write_small_nonrope_kernel(
    latent_dim: int,
    rope_dim: int,
    physical_tokens: int,
    in_dtype: str,
    cache_dtype: str,
    blocks: int,
    store_l2: int,
    load_l2: int,
    max_rows: int = 2,
    fixed_tokens: int = 0,
) -> Callable:
    tokens = T.dynamic("tokens")
    width = latent_dim + rope_dim
    store_ctrl = int(store_l2)
    load_ctrl = int(load_l2)

    @T.macro
    def _write_small(KvC, KPe, Cache, Slots):
        with T.Kernel(blocks) as bx:
            staged = T.alloc_shared((max_rows, width), in_dtype)
            if fixed_tokens > 0 and fixed_tokens % blocks == 0 and fixed_tokens // blocks <= max_rows:
                base_rows_f = fixed_tokens // blocks
                start_row = bx * base_rows_f
                extent = base_rows_f
                count = base_rows_f
                T.assume(start_row >= 0)
                T.assume(count >= 1)
                T.assume(start_row + count <= tokens)
                T.assume(start_row < tokens)
            else:
                if blocks == 56:
                    base_rows = T.alloc_var(
                        "int32", init=T.if_then_else(tokens > 56, 1, 0)
                    )
                    rem_rows = T.alloc_var("int32", init=tokens - base_rows * 56)
                else:
                    base_rows = T.alloc_var("int32", init=tokens // blocks)
                    rem_rows = T.alloc_var("int32", init=tokens % blocks)
                start_row = T.alloc_var(
                    "int32", init=bx * base_rows + T.min(bx, rem_rows)
                )
                extent = T.alloc_var(
                    "int32", init=base_rows + T.if_then_else(bx < rem_rows, 1, 0)
                )
                count = T.alloc_var("int32", init=T.min(max_rows, extent))
            if extent > 0:
                T.assume(start_row >= 0)
                T.assume(count >= 1)
                T.assume(start_row + count <= tokens)
                T.assume(start_row < tokens)
                if latent_dim > 0:
                    T.copy(
                        KvC[start_row : start_row + count, :],
                        staged[0:count, 0:latent_dim],
                        l2_cache_ctrl=load_ctrl,
                    )
                if rope_dim > 0:
                    T.copy(
                        KPe[start_row : start_row + count, :],
                        staged[0:count, latent_dim:width],
                        l2_cache_ctrl=load_ctrl,
                    )
                T.ascend_set_flag("MTE2_MTE3", 0)
                s0 = T.alloc_var("int64", init=Slots[start_row])
                s1 = T.alloc_var("int64", init=0)
                if count > 1:
                    s1 = Slots[start_row + 1]
                T.ascend_wait_flag("MTE2_MTE3", 0)
                if s0 >= 0:
                    T.assume(s0 < physical_tokens)
                    T.assume_no_conflict(Cache)
                    T.copy(
                        staged[0, :],
                        Cache[s0, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )
                if count > 1 and s1 >= 0:
                    T.assume(s1 < physical_tokens)
                    T.assume_no_conflict(Cache)
                    T.copy(
                        staged[1, :],
                        Cache[s1, 0:width],
                        l2_cache_ctrl=store_ctrl,
                    )
                if max_rows > 2 and count > 2:
                        s2 = T.alloc_var("int64", init=Slots[start_row + 2])
                        if s2 >= 0:
                            T.assume(s2 < physical_tokens)
                            T.assume_no_conflict(Cache)
                            T.copy(
                                staged[2, :],
                                Cache[s2, 0:width],
                                l2_cache_ctrl=store_ctrl,
                            )
                if max_rows > 3 and count > 3:
                        s3 = T.alloc_var("int64", init=Slots[start_row + 3])
                        if s3 >= 0:
                            T.assume(s3 < physical_tokens)
                            T.assume_no_conflict(Cache)
                            T.copy(
                                staged[3, :],
                                Cache[s3, 0:width],
                                l2_cache_ctrl=store_ctrl,
                            )

    if rope_dim > 0:

        @T.prim_func
        def _mla_cache_write_small_nr_rope(
            KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
            KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
            Cache: T.Tensor((physical_tokens, width), cache_dtype),  # type: ignore
            Slots: T.Tensor((tokens,), "int64"),  # type: ignore
        ) -> None:
            _write_small(KvC, KPe, Cache, Slots)

        return tilelang.compile(
            _mla_cache_write_small_nr_rope,
            target="ascend",
            out_idx=[],
            pass_configs={
                tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
                tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
                tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            },
        )

    @T.prim_func
    def _mla_cache_write_small_nr(
        KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
        KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
        Cache: T.Tensor((physical_tokens, width), cache_dtype),  # type: ignore
        Slots: T.Tensor((tokens,), "int64"),  # type: ignore
    ) -> None:
        _write_small(KvC, KPe, Cache, Slots)

    return tilelang.compile(
        _mla_cache_write_small_nr,
        target="ascend",
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        },
    )


@functools.lru_cache(maxsize=64)
def _mla_cache_write_kernel(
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
    ablate: str = "",
    rope_run: bool = False,
    store_mode: str = _STORE_BASE,
    split: str = _SPLIT_FLAT,
    vers: int = _DEFAULT_VERS,
    store_l2: int = 0,
    load_l2: int = _LOAD_L2_NOTALLOC,
    full_slots: bool = False,
    slots_pad: int = 0,
    pro_rows: int = 0,
) -> Callable:
    tokens = T.dynamic("tokens")
    if pro_rows <= 0 or pro_rows > rows:
        pro_rows = rows
    width = latent_dim + rope_dim
    half = rope_dim // 2
    quantized = cache_dtype == "float8_e4m3fn"
    # A zero-column half writes nothing and has no extent to build a rotation loop on.
    rope = rope_layout is not None and rope_dim > 0
    neox = rope_layout == "neox"
    # A staged slot removes the store loop's scalar load from global memory; the conflict
    # hint removes the pipe drain the scheduler places before every store.
    stage_slots = store_mode in (_STORE_SLOT, _STORE_BOTH, _STORE_SEQ)
    no_store_conflict = store_mode in (_STORE_NOCONF, _STORE_BOTH, _STORE_SEQ)
    # The cache holds one byte per value when it is FP8 whatever the payload dtype, and the
    # kernel writes it through a uint8 view, so every staged tile has one stored dtype.
    stored_dtype = "uint8" if quantized else in_dtype
    slot_pad = ((rows + 3) // 4) * 4
    payload_elems = rows * width
    groups = (payload_elems + _LANES - 1) // _LANES
    # Resolved here, not inside the traced body: an explicit integer 0 is NORMAL and must
    # not be turned into None (the compiler's UB->GM default is store 4, NOTALLOC_KEEP).
    store_ctrl = int(store_l2)
    load_ctrl = int(load_l2)
    # Both directions of a row move by DMA only where each of them starts a 32-byte-aligned
    # transfer: the token's rows of the payload and of the cos/sin table, and the cache row
    # its slot names.
    vectorized = _row_aligned(
        latent_dim * _ELEM_BYTES[in_dtype],
        rope_dim * _ELEM_BYTES[in_dtype],
        width * _ELEM_BYTES[cache_dtype],
        rope_dim * _ELEM_BYTES[cos_sin_dtype] if rope else _MTE_ALIGNMENT,
    )
    manual16 = (
        not rope
        and not quantized
        and vectorized
        and split == _SPLIT_BALANCED
        and vers > 1
        and stage_slots
        and no_store_conflict
    )
    manual16_full = manual16 and full_slots and slots_pad > 0

    @T.macro
    def _load16_initial(KvC, KPe, Slots, staged, slots_ub, k, base, count):
        T.copy(Slots[base : base + count], slots_ub[k, 0:count])
        T.ascend_set_flag("MTE2_S", k)
        if latent_dim > 0:
            T.copy(
                KvC[base : base + count, :],
                staged[k, 0:count, 0:latent_dim],
                l2_cache_ctrl=load_ctrl,
            )
        if rope_dim > 0:
            T.copy(
                KPe[base : base + count, :],
                staged[k, 0:count, latent_dim:width],
                l2_cache_ctrl=load_ctrl,
            )
        T.ascend_set_flag("MTE2_MTE3", k)

    @T.macro
    def _store16_row(Cache, staged, cur, i, slot):
        if slot >= 0:
            T.assume(slot < physical_tokens)
            T.assume_no_conflict(Cache)
            T.copy(
                staged[cur, i, :],
                Cache[slot, 0:width],
                l2_cache_ctrl=store_ctrl,
            )

    @T.macro
    def _store16_full(Cache, staged, slots_ub, cur):
        ng = rows // 4
        for g in T.serial(ng):
            i0 = g * 4
            s0 = slots_ub[cur, i0]
            s1 = slots_ub[cur, i0 + 1]
            s2 = slots_ub[cur, i0 + 2]
            s3 = slots_ub[cur, i0 + 3]
            _store16_row(Cache, staged, cur, i0, s0)
            _store16_row(Cache, staged, cur, i0 + 1, s1)
            _store16_row(Cache, staged, cur, i0 + 2, s2)
            _store16_row(Cache, staged, cur, i0 + 3, s3)
        for r in T.serial(rows - ng * 4):
            i = ng * 4 + r
            _store16_row(Cache, staged, cur, i, slots_ub[cur, i])

    @T.macro
    def _store16_tail(Cache, staged, slots_ub, cur, count):
        ng = count // 4
        for g in T.serial(ng):
            i0 = g * 4
            s0 = slots_ub[cur, i0]
            s1 = slots_ub[cur, i0 + 1]
            s2 = slots_ub[cur, i0 + 2]
            s3 = slots_ub[cur, i0 + 3]
            _store16_row(Cache, staged, cur, i0, s0)
            _store16_row(Cache, staged, cur, i0 + 1, s1)
            _store16_row(Cache, staged, cur, i0 + 2, s2)
            _store16_row(Cache, staged, cur, i0 + 3, s3)
        for r in T.serial(count - ng * 4):
            i = ng * 4 + r
            _store16_row(Cache, staged, cur, i, slots_ub[cur, i])

    @T.macro
    def _write16_manual(KvC, KPe, Cache, Slots):
        with T.Kernel(blocks) as bx:
            staged = T.alloc_shared((vers, rows, width), in_dtype)
            slots_ub = T.alloc_shared((vers, slot_pad), "int64")
            base_rows = T.alloc_var("int32", init=tokens // blocks)
            rem_rows = T.alloc_var("int32", init=tokens % blocks)
            start_row = T.alloc_var(
                "int32", init=bx * base_rows + T.min(bx, rem_rows)
            )
            extent = T.alloc_var(
                "int32", init=base_rows + T.if_then_else(bx < rem_rows, 1, 0)
            )
            if extent > 0:
                max_step = T.alloc_var("int32", init=T.ceildiv(extent, rows))
                _load16_initial(
                    KvC, KPe, Slots, staged, slots_ub, 0,
                    start_row, T.min(rows, extent),
                )
                if vers > 1 and max_step > 1:
                    _load16_initial(
                        KvC, KPe, Slots, staged, slots_ub, 1,
                        start_row + rows,
                        T.min(rows, extent - rows),
                    )
                if vers > 2 and max_step > 2:
                    _load16_initial(
                        KvC, KPe, Slots, staged, slots_ub, 2,
                        start_row + 2 * rows,
                        T.min(rows, extent - 2 * rows),
                    )
                for step in T.serial(max_step):
                    cur = step % vers
                    count = T.min(rows, extent - step * rows)
                    T.ascend_wait_flag("MTE2_S", cur)
                    T.ascend_wait_flag("MTE2_MTE3", cur)
                    if count == rows:
                        _store16_full(Cache, staged, slots_ub, cur)
                    else:
                        _store16_tail(Cache, staged, slots_ub, cur, count)
                    nstep = step + vers
                    if nstep < max_step:
                        nbase = start_row + nstep * rows
                        ncount = T.min(rows, extent - nstep * rows)
                        T.copy(
                            Slots[nbase : nbase + ncount],
                            slots_ub[cur, 0:ncount],
                        )
                        T.ascend_set_flag("MTE2_S", cur)
                        T.ascend_set_flag("MTE3_MTE2", cur)
                        T.ascend_wait_flag("MTE3_MTE2", cur)
                        if latent_dim > 0:
                            T.copy(
                                KvC[nbase : nbase + ncount, :],
                                staged[cur, 0:ncount, 0:latent_dim],
                                l2_cache_ctrl=load_ctrl,
                            )
                        if rope_dim > 0:
                            T.copy(
                                KPe[nbase : nbase + ncount, :],
                                staged[cur, 0:ncount, latent_dim:width],
                                l2_cache_ctrl=load_ctrl,
                            )
                        T.ascend_set_flag("MTE2_MTE3", cur)

    @T.macro
    def _load16_payload(KvC, KPe, staged, k, base, count):
        if latent_dim > 0:
            T.copy(
                KvC[base : base + count, :],
                staged[k, 0:count, 0:latent_dim],
                l2_cache_ctrl=load_ctrl,
            )
        if rope_dim > 0:
            T.copy(
                KPe[base : base + count, :],
                staged[k, 0:count, latent_dim:width],
                l2_cache_ctrl=load_ctrl,
            )
        T.ascend_set_flag("MTE2_MTE3", k)

    @T.macro
    def _store16_row_slot(Cache, staged, cur, i, slot):
        if slot >= 0:
            T.assume(slot < physical_tokens)
            T.assume_no_conflict(Cache)
            T.copy(
                staged[cur, i, :],
                Cache[slot, 0:width],
                l2_cache_ctrl=store_ctrl,
            )

    @T.macro
    def _store16_full_all(Cache, staged, slots_all, cur, off):
        ng = rows // 4
        for g in T.serial(ng):
            i0 = g * 4
            s0 = slots_all[off + i0]
            s1 = slots_all[off + i0 + 1]
            s2 = slots_all[off + i0 + 2]
            s3 = slots_all[off + i0 + 3]
            _store16_row_slot(Cache, staged, cur, i0, s0)
            _store16_row_slot(Cache, staged, cur, i0 + 1, s1)
            _store16_row_slot(Cache, staged, cur, i0 + 2, s2)
            _store16_row_slot(Cache, staged, cur, i0 + 3, s3)
        for r in T.serial(rows - ng * 4):
            i = ng * 4 + r
            _store16_row_slot(Cache, staged, cur, i, slots_all[off + i])

    @T.macro
    def _store16_tail_all(Cache, staged, slots_all, cur, off, count):
        ng = count // 4
        for g in T.serial(ng):
            i0 = g * 4
            s0 = slots_all[off + i0]
            s1 = slots_all[off + i0 + 1]
            s2 = slots_all[off + i0 + 2]
            s3 = slots_all[off + i0 + 3]
            _store16_row_slot(Cache, staged, cur, i0, s0)
            _store16_row_slot(Cache, staged, cur, i0 + 1, s1)
            _store16_row_slot(Cache, staged, cur, i0 + 2, s2)
            _store16_row_slot(Cache, staged, cur, i0 + 3, s3)
        for r in T.serial(count - ng * 4):
            i = ng * 4 + r
            _store16_row_slot(Cache, staged, cur, i, slots_all[off + i])

    @T.macro
    def _write16_full(KvC, KPe, Cache, Slots):
        with T.Kernel(blocks) as bx:
            staged = T.alloc_shared((vers, rows, width), in_dtype)
            slots_all = T.alloc_shared((slots_pad,), "int64")
            base_rows = T.alloc_var("int32", init=tokens // blocks)
            rem_rows = T.alloc_var("int32", init=tokens % blocks)
            start_row = T.alloc_var(
                "int32", init=bx * base_rows + T.min(bx, rem_rows)
            )
            extent = T.alloc_var(
                "int32", init=base_rows + T.if_then_else(bx < rem_rows, 1, 0)
            )
            if extent > 0:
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
                _load16_payload(KvC, KPe, staged, 0, start_row, count0)
                if vers > 1 and max_step > 1:
                    off1 = pro_rows
                    _load16_payload(
                        KvC, KPe, staged, 1, start_row + off1,
                        T.min(rows, extent - off1),
                    )
                if vers > 2 and max_step > 2:
                    off2 = pro_rows + rows
                    _load16_payload(
                        KvC, KPe, staged, 2, start_row + off2,
                        T.min(rows, extent - off2),
                    )
                T.ascend_wait_flag("MTE2_S", 0)
                for step in T.serial(max_step):
                    cur = step % vers
                    T.ascend_wait_flag("MTE2_MTE3", cur)
                    soff = T.alloc_var("int32", init=0)
                    scount = T.alloc_var("int32", init=0)
                    if step == 0:
                        scount = T.min(pro_rows, extent)
                    else:
                        soff = pro_rows + (step - 1) * rows
                        scount = T.min(rows, extent - soff)
                    if scount == rows:
                        _store16_full_all(
                            Cache, staged, slots_all, cur, soff
                        )
                    else:
                        _store16_tail_all(
                            Cache, staged, slots_all, cur, soff, scount
                        )
                    nstep = step + vers
                    if nstep < max_step:
                        noff = pro_rows + (nstep - 1) * rows
                        nbase = start_row + noff
                        ncount = T.min(rows, extent - noff)
                        T.ascend_set_flag("MTE3_MTE2", cur)
                        T.ascend_wait_flag("MTE3_MTE2", cur)
                        _load16_payload(
                            KvC, KPe, staged, cur, nbase, ncount
                        )

    @T.macro
    def _write(KvC, KPe, Cache, Slots, Scale, Positions, CosSin):
        with T.Kernel(blocks) as bx:
            # One staged row: the latent columns, then the rope columns the rotation replaces.
            staged = T.alloc_shared((rows, width), in_dtype)
            if stage_slots:
                # One step's slots, moved by a single transfer instead of a scalar load a row.
                slots_ub = T.alloc_shared((rows,), "int64")
            if rope:
                if quantized:
                    rotated = T.alloc_shared((rows, rope_dim), in_dtype)
                cos_sin = T.alloc_shared((rows, rope_dim), cos_sin_dtype)
                if rope_run:
                    # Consecutive positions name one contiguous cos/sin run moved by a single
                    # 2D transfer; positions are staged once per step for the run check.
                    positions_ub = T.alloc_shared((rows,), "int64")
            if quantized:
                # A whole number of vectors, so the encoder reads no lane of a shorter tile.
                quotient = T.alloc_shared((payload_elems + _LANES,), "float32")
                codes = T.alloc_shared((payload_elems + _LANES,), "uint8")
                factor = T.alloc_shared((1,), "float32")
                T.copy(Scale, factor)
            if vers > 1:
                # Let a step's loads be issued while the previous step's stores still drain.
                versioned = {staged: vers}
                if stage_slots:
                    versioned[slots_ub] = vers
                T.annotate_buffer_versions(versioned)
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
            for step in T.serial(max_step):
                if split == _SPLIT_BALANCED:
                    base = start_row + step * rows
                    count = T.min(T.min(rows, extent - step * rows), tokens - base)
                else:
                    base = (step * blocks + bx) * rows
                    count = T.min(rows, tokens - base)
                if count > 0:
                    if vectorized:
                        if latent_dim > 0:
                            T.copy(
                                KvC[base : base + count, :],
                                staged[:count, 0:latent_dim],
                                l2_cache_ctrl=load_ctrl,
                            )
                        if rope_dim > 0:
                            T.copy(
                                KPe[base : base + count, :],
                                staged[:count, latent_dim:width],
                                l2_cache_ctrl=load_ctrl,
                            )
                            if rope:
                                if rope_run:
                                    T.copy(Positions[base : base + count], positions_ub[:count])
                                    contig = T.alloc_var("int32", init=1)
                                    for i in T.serial(count):
                                        if positions_ub[i] != positions_ub[0] + T.cast(i, "int64"):
                                            contig = 0
                                    if (
                                        contig == 1
                                        and positions_ub[0] >= 0
                                        and positions_ub[0] + count <= max_position
                                    ):
                                        T.copy(
                                            CosSin[
                                                positions_ub[0] : positions_ub[0] + count,
                                                :,
                                            ],
                                            cos_sin[:count, :],
                                        )
                                    else:
                                        for i in T.serial(count):
                                            T.copy(
                                                CosSin[Positions[base + i], :],
                                                cos_sin[i, :],
                                            )
                                else:
                                    for i in T.serial(count):
                                        T.copy(
                                            CosSin[Positions[base + i], :],
                                            cos_sin[i, :],
                                        )
                    else:
                        with T.SimtVF(threads=threads):
                            if latent_dim > 0:
                                for i, c in T.Parallel(
                                    rows, latent_dim, coalesced_width=T.int32(1)
                                ):
                                    if i < count:
                                        staged[i, c] = KvC[base + i, c]
                            if rope_dim > 0:
                                for i, c in T.Parallel(rows, rope_dim, coalesced_width=T.int32(1)):
                                    if i < count:
                                        staged[i, latent_dim + c] = KPe[base + i, c]
                                        if rope:
                                            cos_sin[i, c] = CosSin[Positions[base + i], c]
                    if rope:
                        # Each product and the sum round once in float32, and the pair's
                        # result rounds once to the payload dtype, as the reference evaluates
                        # it. A 16-bit row is rotated in place in staged so one scatter store
                        # carries the whole row and no second pass copies it back.
                        if quantized:
                            with T.SimtVF(threads=threads):
                                for i, j in T.Parallel(rows, half, coalesced_width=T.int32(1)):
                                    if i < count:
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
                        else:
                            with T.SimtVF(threads=threads):
                                for tx in T.Parallel(threads, coalesced_width=T.int32(1)):
                                    nrounds = T.ceildiv(count * half, threads)
                                    for rnd in T.serial(nrounds):
                                        item = rnd * threads + tx
                                        if item < count * half:
                                            i = item // half
                                            j = item % half
                                            if neox:
                                                rl, rr = _rot_pair(
                                                    staged[i, latent_dim + j],
                                                    staged[i, latent_dim + half + j],
                                                    cos_sin[i, j],
                                                    cos_sin[i, half + j],
                                                    in_dtype,
                                                    cos_sin_dtype,
                                                )
                                                staged[i, latent_dim + j] = rl
                                                staged[i, latent_dim + half + j] = rr
                                            else:
                                                rl, rr = _rot_pair(
                                                    staged[i, latent_dim + 2 * j],
                                                    staged[i, latent_dim + 2 * j + 1],
                                                    cos_sin[i, j],
                                                    cos_sin[i, half + j],
                                                    in_dtype,
                                                    cos_sin_dtype,
                                                )
                                                staged[i, latent_dim + 2 * j] = rl
                                                staged[i, latent_dim + 2 * j + 1] = rr
                    if quantized:
                        # Division, not a multiply by the reciprocal: the two round
                        # differently before the E4M3FN encode, and the stored code must be
                        # the one of value / scale.
                        with T.SimtVF(threads=threads):
                            if latent_dim > 0:
                                for i, c in T.Parallel(
                                    rows, latent_dim, coalesced_width=T.int32(1)
                                ):
                                    quotient[i * width + c] = T.min(
                                        T.max(
                                            T.cast(staged[i, c], "float32") / factor[0],
                                            T.float32(-_FP8_MAX),
                                        ),
                                        T.float32(_FP8_MAX),
                                    )
                            if rope_dim > 0:
                                for i, c in T.Parallel(rows, rope_dim, coalesced_width=T.int32(1)):
                                    if rope:
                                        held = T.cast(rotated[i, c], "float32")
                                    else:
                                        held = T.cast(staged[i, latent_dim + c], "float32")
                                    quotient[i * width + latent_dim + c] = T.min(
                                        T.max(held / factor[0], T.float32(-_FP8_MAX)),
                                        T.float32(_FP8_MAX),
                                    )
                        with T.SimdVF():
                            full = T.simd.pset(32)
                            for group in T.serial(groups):
                                encoded = T.simd.vcvt(
                                    T.simd.vld(quotient[group * _LANES]),
                                    "float8_e4m3fn",
                                    full,
                                    round="ROUND_R",
                                    sat=True,
                                    part=0,
                                )
                                T.simd.vsts(
                                    codes[group * _LANES],
                                    T.reinterpret(encoded, "uint8x256"),
                                    full,
                                    "PK4_B32",
                                )
                        # The saturating conversion encodes an overflow as the NaN code, so a
                        # NaN keeps its own code only where it is written back from the value.
                        with T.SimtVF(threads=threads):
                            if latent_dim > 0:
                                for i, c in T.Parallel(
                                    rows, latent_dim, coalesced_width=T.int32(1)
                                ):
                                    value = T.cast(staged[i, c], "float32")
                                    if T.isnan(value):
                                        bits = T.reinterpret(value, "uint32")
                                        codes[i * width + c] = T.cast(
                                            ((bits >> 24) & T.uint32(128)) | T.uint32(127),
                                            "uint8",
                                        )
                            if rope_dim > 0:
                                for i, c in T.Parallel(rows, rope_dim, coalesced_width=T.int32(1)):
                                    if rope:
                                        value = T.cast(rotated[i, c], "float32")
                                    else:
                                        value = T.cast(staged[i, latent_dim + c], "float32")
                                    if T.isnan(value):
                                        bits = T.reinterpret(value, "uint32")
                                        codes[i * width + latent_dim + c] = T.cast(
                                            ((bits >> 24) & T.uint32(128)) | T.uint32(127),
                                            "uint8",
                                        )
                    if vectorized:
                        if stage_slots:
                            # One transfer for the whole step's slots, issued with the loads
                            # so its latency overlaps the payload's rather than stalling a
                            # row at a time inside the store loop.
                            T.copy(Slots[base : base + count], slots_ub[:count])
                        if rope and not quantized:
                            for i in T.serial(count):
                                if store_mode == _STORE_SEQ:
                                    slot = base + i
                                elif stage_slots:
                                    slot = slots_ub[i]
                                else:
                                    slot = Slots[base + i]
                                if slot >= 0:
                                    if no_store_conflict:
                                        # The caller owes distinct non-negative slots, so no
                                        # two stores of this call write the same cache row;
                                        # saying so lets them be issued back to back instead of
                                        # draining the store pipe one row at a time. Stated on
                                        # the buffer rather than on the region, because the
                                        # dependency analysis compares a region's symbolic
                                        # bounds and the row index here is a value read at
                                        # run time.
                                        T.assume_no_conflict(Cache)
                                    if quantized:
                                        T.copy(
                                            codes[i * width : (i + 1) * width],
                                            Cache[slot, 0:width],
                                            l2_cache_ctrl=store_ctrl,
                                        )
                                    else:
                                        T.copy(
                                            staged[i, :],
                                            Cache[slot, 0:width],
                                            l2_cache_ctrl=store_ctrl,
                                        )
                        else:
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
                                            # The caller owes distinct non-negative slots, so no
                                            # two stores of this call write the same cache row;
                                            # saying so lets them be issued back to back instead of
                                            # draining the store pipe one row at a time. Stated on
                                            # the buffer rather than on the region, because the
                                            # dependency analysis compares a region's symbolic
                                            # bounds and the row index here is a value read at
                                            # run time.
                                            T.assume_no_conflict(Cache)
                                        if quantized:
                                            T.copy(
                                                codes[i * width : (i + 1) * width],
                                                Cache[slot, 0:width],
                                                l2_cache_ctrl=store_ctrl,
                                            )
                                        else:
                                            T.copy(
                                                staged[i, :],
                                                Cache[slot, 0:width],
                                                l2_cache_ctrl=store_ctrl,
                                            )
                    else:
                        with T.SimtVF(threads=threads):
                            for i, c in T.Parallel(rows, width, coalesced_width=T.int32(1)):
                                if i < count:
                                    slot = Slots[base + i]
                                    if slot >= 0:
                                        if quantized:
                                            Cache[slot, c] = codes[i * width + c]
                                        else:
                                            Cache[slot, c] = staged[i, c]

    if rope and quantized:

        @T.prim_func
        def _mla_cache_write_fp8_rope(
            KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
            KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
            Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
            Slots: T.Tensor((tokens,), "int64"),  # type: ignore
            Scale: T.Tensor((1,), "float32"),  # type: ignore
            Positions: T.Tensor((tokens,), "int64"),  # type: ignore
            CosSin: T.Tensor((max_position, rope_dim), cos_sin_dtype),  # type: ignore
        ) -> None:
            _write(KvC, KPe, Cache, Slots, Scale, Positions, CosSin)

        return tilelang.compile(_mla_cache_write_fp8_rope, target="ascend", out_idx=[], pass_configs={tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True})

    if rope:

        @T.prim_func
        def _mla_cache_write_rope(
            KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
            KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
            Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
            Slots: T.Tensor((tokens,), "int64"),  # type: ignore
            Positions: T.Tensor((tokens,), "int64"),  # type: ignore
            CosSin: T.Tensor((max_position, rope_dim), cos_sin_dtype),  # type: ignore
        ) -> None:
            _write(KvC, KPe, Cache, Slots, None, Positions, CosSin)

        return tilelang.compile(_mla_cache_write_rope, target="ascend", out_idx=[], pass_configs={tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True})

    if quantized:

        @T.prim_func
        def _mla_cache_write_fp8(
            KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
            KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
            Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
            Slots: T.Tensor((tokens,), "int64"),  # type: ignore
            Scale: T.Tensor((1,), "float32"),  # type: ignore
        ) -> None:
            _write(KvC, KPe, Cache, Slots, Scale, None, None)

        return tilelang.compile(_mla_cache_write_fp8, target="ascend", out_idx=[], pass_configs={tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True})

    @T.prim_func
    def _mla_cache_write_16bit(
        KvC: T.Tensor((tokens, latent_dim), in_dtype),  # type: ignore
        KPe: T.Tensor((tokens, rope_dim), in_dtype),  # type: ignore
        Cache: T.Tensor((physical_tokens, width), stored_dtype),  # type: ignore
        Slots: T.Tensor((tokens,), "int64"),  # type: ignore
    ) -> None:
        if manual16_full:
            _write16_full(KvC, KPe, Cache, Slots)
        elif manual16:
            _write16_manual(KvC, KPe, Cache, Slots)
        else:
            _write(KvC, KPe, Cache, Slots, None, None, None)

    if manual16:
        pass_configs = {
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        }
    else:
        pass_configs = {tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True}
    return tilelang.compile(_mla_cache_write_16bit, target="ascend", out_idx=[], pass_configs=pass_configs)


class AscendMLAKVCacheWriteKernel(Kernel, MLAKVCacheWriteFwdInterface):
    """Stage one step's whole rows in UB, then write each into the row its slot names."""

    devices: ClassVar[frozenset[str]] = frozenset({"npu"})
    supported_archs = None

    @classmethod
    def refusal(cls, call: MLAKVCacheWriteCall) -> str | None:
        if call.dtype not in (torch.float16, torch.bfloat16):
            return f"serves float16 or bfloat16 payloads, got {call.dtype}"
        if call.cache_dtype not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn):
            return f"serves a float16, bfloat16 or float8_e4m3fn cache, got {call.cache_dtype}"
        if call.cache_dtype != torch.float8_e4m3fn and call.cache_dtype != call.dtype:
            return "a 16-bit cache needs the payload's dtype"
        if call.latent_dim < 0 or call.rope_dim < 0 or call.row_width <= 0:
            return "requires non-negative column counts and at least one column"
        if call.num_pages <= 0 or call.page_size <= 0:
            return "requires a cache of at least one row"
        if call.fuse_rope and call.rope_dim % 2:
            return "a rotated k_pe needs an even rope_dim"
        if call.fuse_rope and call.cos_sin_dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            return f"serves a float16, bfloat16 or float32 cos/sin table, got {call.cos_sin_dtype}"
        return super().refusal(call)

    def __init__(self, call: MLAKVCacheWriteCall) -> None:
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.quantized = call.quantized
        self.rope = call.fuse_rope and call.rope_dim > 0
        self.physical_tokens = call.physical_tokens
        self.row_width = call.row_width
        default_vers = _DEFAULT_VERS if self.rope else _DEFAULT_VERS_NOROPE
        blocks = _vector_blocks()
        rows = _ROWS or (_ROWS_FP8 if call.quantized else _ROWS_16BIT)
        split = os.environ.get(_SPLIT_ENV, "") or _DEFAULT_SPLIT
        shape = (
            call.latent_dim,
            call.rope_dim,
            self.physical_tokens,
            self.dtype_to_str(call.dtype),
            self.dtype_to_str(call.cache_dtype),
            call.rope_layout if call.fuse_rope else None,
            self.dtype_to_str(call.cos_sin_dtype) if call.fuse_rope else None,
            call.max_position if call.fuse_rope else 0,
            rows,
            _THREADS,
            blocks,
            os.environ.get("TILEOPS_VECA_MLA_ABLATE", ""),
            os.environ.get(_ROPE_RUN_ENV, "") == "1",
            os.environ.get(_STORE_ENV, "") or _DEFAULT_STORE_MODE,
            split,
        )
        store_l2 = _l2_mode_from_env(_STORE_L2_ENV, _STORE_L2_DEFAULT, forbidden=(4, 6))
        load_l2 = _l2_mode_from_env(_LOAD_L2_ENV, _LOAD_L2_NOTALLOC)
        dstr = self.dtype_to_str(call.dtype)
        aligned_nr = (
            not self.rope
            and not self.quantized
            and call.latent_dim * _ELEM_BYTES[dstr] % _MTE_ALIGNMENT == 0
            and call.rope_dim * _ELEM_BYTES[dstr] % _MTE_ALIGNMENT == 0
            and call.row_width * _ELEM_BYTES[dstr] % _MTE_ALIGNMENT == 0
        )
        aligned_rope = (
            self.rope
            and not self.quantized
            and call.rope_dim == 64
            and call.latent_dim >= 0
            and call.latent_dim * _ELEM_BYTES[dstr] % _MTE_ALIGNMENT == 0
            and call.rope_dim * _ELEM_BYTES[dstr] % _MTE_ALIGNMENT == 0
            and call.row_width * _ELEM_BYTES[dstr] % _MTE_ALIGNMENT == 0
            and dstr in ("bfloat16", "float16")
            and self.dtype_to_str(call.cos_sin_dtype) in (
                "bfloat16", "float16", "float32"
            )
        )
        slim_tokens_factory = None
        cand_nr = int(os.environ.get("TILEOPS_VECA_MLA_SLIM_BLOCKS_NR", "16"))
        cand_rope = int(os.environ.get("TILEOPS_VECA_MLA_SLIM_BLOCKS_ROPE", "16"))
        cap_nr = int(os.environ.get("TILEOPS_VECA_MLA_SLIM_CAP_NR", "4"))
        cap_rope = int(os.environ.get("TILEOPS_VECA_MLA_SLIM_CAP_ROPE", "8"))
        if aligned_rope:
            def _slim_rope_for_tokens(tokens):
                if tokens <= 0 or tokens > blocks * 4:
                    return None
                sb = cand_rope if 0 < cand_rope <= blocks else blocks
                if tokens > sb * cap_rope:
                    sb = blocks
                    cap = 4
                else:
                    cap = cap_rope
                if tokens > sb * cap:
                    return None
                ftok = tokens if (tokens == 128 and sb == 16 and cap == 8) else 0
                return functools.partial(
                    _mla_cache_write_small_rope16_kernel,
                    call.latent_dim,
                    call.rope_dim,
                    self.physical_tokens,
                    dstr,
                    self.dtype_to_str(call.cache_dtype),
                    call.rope_layout,
                    self.dtype_to_str(call.cos_sin_dtype),
                    call.max_position,
                    sb,
                    store_l2,
                    load_l2,
                    cap,
                    ftok,
                )
            slim_tokens_factory = _slim_rope_for_tokens
        elif aligned_nr:
            def _slim_nr_for_tokens(tokens):
                if tokens <= 0 or tokens > blocks * 2:
                    return None
                sb = cand_nr if 0 < cand_nr <= blocks else blocks
                if tokens > sb * cap_nr:
                    sb = blocks
                    cap = 2
                else:
                    cap = cap_nr
                if tokens > sb * cap:
                    return None
                ftok = tokens if (tokens == 64 and sb == 16 and cap == 4) else 0
                return functools.partial(
                    _mla_cache_write_small_nonrope_kernel,
                    call.latent_dim,
                    call.rope_dim,
                    self.physical_tokens,
                    dstr,
                    self.dtype_to_str(call.cache_dtype),
                    sb,
                    store_l2,
                    load_l2,
                    cap,
                    ftok,
                )
            slim_tokens_factory = _slim_nr_for_tokens
        select_factory = None
        if aligned_nr:
            pro_env = _PRO_ROWS

            def _select_full_slots(tokens, vers, single_row):
                if vers <= 1 or single_row:
                    return None
                max_rows = (tokens + blocks - 1) // blocks
                if max_rows > 512:
                    return None
                spad = ((max_rows + 3) // 4) * 4
                pr = pro_env if 0 < pro_env <= rows else rows
                return _mla_cache_write_kernel(
                    *shape,
                    vers,
                    store_l2,
                    load_l2,
                    True,
                    spad,
                    pr,
                )

            select_factory = _select_full_slots
        self._run = _StepGatedRun(
            lambda vers, single_row: _mla_cache_write_kernel(
                *shape,
                vers,
                store_l2,
                load_l2,
            ),
            default_vers,
            os.environ.get(_VERS_ENV, ""),
            blocks,
            rows,
            split,
            slim_factory=None,
            slim_max_rows=0,
            select_factory=select_factory,
            slim_tokens_factory=slim_tokens_factory,
        )

    def forward(
        self,
        kv_c: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        scale: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
    ) -> None:
        """Write the rows the slots name; see the interface for the contract."""
        # A call of no tokens writes nothing, and the cache it is handed still holds
        # elements, so the launch is skipped here rather than given a zero-row step.
        if kv_c.shape[0] == 0:
            return
        self._require_devices(kv_c=kv_c, k_pe=k_pe, kv_cache=kv_cache, slot_mapping=slot_mapping)
        # A slot indexes the cache as one flat run of rows, so the kernel reads the
        # three-dimensional cache the manifest declares as rows of row_width elements. An
        # FP8 cache is stored one byte per value, which the kernel writes as uint8.
        cache = kv_cache.view(self.physical_tokens, self.row_width)
        args = [kv_c, k_pe, cache.view(torch.uint8) if self.quantized else cache, slot_mapping]
        if self.quantized:
            args.append(scale)
        if self.rope:
            args += [positions, cos_sin_cache]
        self._run(*args)


register_kernel_type("MLAKVCacheWriteFwdOp", "ascend", AscendMLAKVCacheWriteKernel)
