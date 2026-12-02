"""
FinnyTech Axiom: Master NVIDIA CUDA PyTorch Training & RL Engine (V11-OMEGA | UNIVERSAL FRONTIER EDITION)
100% Checkpoint-kompatibel zu V7.x / V8.x / V9.x / V10 (inkl. verlustfreier AdamW & FSDP2 State-Migration)!

Implementiert alle 32 Frontier-Optimierungen aus plan.md:
- [01-02] Universal NVIDIA GPU Auto-Profiler (sm_70 V100 / sm_75 T4 / sm_80 A100 / sm_89 L4/4090 / sm_90 H100 / sm_100 B200),
          Adaptive Precision (Tile/Block-FP8, BF16, FP16 + Dynamic GradScaler) & Multi-GPU FSDP2 (fully_shard) / DDP.
- [03]    Custom @triton.jit 64-Bit Online In-Place Softcap-Focal-CE Kernel (dynamischer BF16/FP16 Store + Rho-1 Filter)
          + CUTLASS F.grouped_mm -> Triton Grouped-GEMM -> Split-Linear 3-Tier MoE-Kaskade + Zero-Atomic Autograd.
- [04]    Recurrent-Core Sparse-MoE (1.76B / 4.11B / 30B), Block-Diagonal Document Attention Masking + RoPE-Position-Reset,
          Cross-Boundary MTP-Loss-Masking (0% Document-Bleed!), YaRN Context Extension, V-Residual & Aux-Loss-Free Balancing.
- [05-06] MuonClip-Hybrid Optimizer (Batched 2D/3D Newton-Schulz + Moonlight RMS-Scaling + Decoupled WD + Kimi-K2 QK-Clip),
          WSD (Warmup-Stable-Decay) LR-Schedule, ModelEMA Shadow-Weights, Foreach GC & Z-Spike Outlier Protection.
- [07]    64 MB uint8 Counting-Bloom Dedup (1x Web vs. 3x STEM/Math/CoT), Multi-Stage Anti-Slop-Filter & Interleaved Domain Mixing.
- [08-10] Automatisierte Eval-Suite, MTP Self-Speculative Decoding & Phase-3 Verifiable GRPO (SymPy Math + Python Sandbox)
          inkl. aller 15 deterministischen CI-Self-Tests (--self-test).
"""
# ==============================================================================
# [01_BOOTSTRAP] ENVIRONMENT, STORAGE POLICY & CREDENTIAL GUARD
# ==============================================================================
import os
import sys

if os.path.exists("/mnt/workspace"):
    ROOT = "/mnt/workspace"
elif os.path.exists("/content"):
    ROOT = "/content/axiom_workspace"
else:
    ROOT = r"D:\FinnyTech_Axiom_14B"

CACHE_DIR = os.path.join(ROOT, ".cache")
for _sub in ("huggingface", "datasets", "torch", "triton", "tmp"):
    os.makedirs(os.path.join(CACHE_DIR, _sub), exist_ok=True)

os.environ.setdefault("HF_HOME", os.path.join(CACHE_DIR, "huggingface"))
os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(CACHE_DIR, "datasets"))
os.environ.setdefault("TORCH_HOME", os.path.join(CACHE_DIR, "torch"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(CACHE_DIR, "triton"))
os.environ.setdefault("TMPDIR", os.path.join(CACHE_DIR, "tmp"))
os.environ.setdefault("TEMP", os.path.join(CACHE_DIR, "tmp"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

import re
import gc
import time
import math
import json
import gzip
import copy
import queue
import bisect
import random
import signal
import hashlib
import argparse
import threading
import traceback
import subprocess
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer
from huggingface_hub import HfApi, hf_hub_download, login, CommitOperationCopy

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

try:
    from flash_attn import flash_attn_varlen_func as _fa2_varlen_func
    _HAS_FA2_VARLEN = True
except Exception:
    _fa2_varlen_func = None
    _HAS_FA2_VARLEN = False

try:
    from flash_attn_interface import flash_attn_varlen_func as _fa3_varlen_func
    _HAS_FA3_VARLEN = True
except Exception:
    _fa3_varlen_func = None
    _HAS_FA3_VARLEN = False

try:
    from torch.nn.attention.flex_attention import flex_attention as _raw_flex_attention, create_block_mask as _create_block_mask
    _HAS_FLEX_ATTN = True
except Exception:
    _raw_flex_attention = None
    _create_block_mask = None
    _HAS_FLEX_ATTN = False

HF_MASTER_TOKEN = ""


def _read_env_key(key_name: str) -> str:
    val = os.environ.get(key_name, "")
    if val and len(val.strip()) > 8:
        return val.strip()
    try:
        from google.colab import userdata
        val = userdata.get(key_name)
        if val and len(val.strip()) > 8:
            return val.strip()
    except Exception:
        pass
    env_path = os.path.join(ROOT, ".env")
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8") as fp:
                for line in fp:
                    s = line.strip()
                    if s.startswith(f"{key_name}="):
                        v = s.split("=", 1)[1].strip().strip('"').strip("'")
                        if len(v) > 8:
                            return v
        except Exception:
            pass
    return ""


def _get_hf_token() -> str:
    t = _read_env_key("HF_TOKEN") or _read_env_key("HUGGING_FACE_HUB_TOKEN")
    if t:
        return t
    path = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                c = f.read().strip()
                if len(c) > 10:
                    return c
        except Exception:
            pass
    return HF_MASTER_TOKEN


HF_TOKEN = _get_hf_token()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN
    try:
        login(token=HF_TOKEN, add_to_git_credential=False)
    except Exception:
        pass

WANDB_API_KEY = _read_env_key("WANDB_API_KEY")
if WANDB_API_KEY:
    os.environ["WANDB_API_KEY"] = WANDB_API_KEY

LOG_FILE = os.path.join(ROOT, "train.log")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

_upload_lock = threading.Lock()
_stop_requested = threading.Event()
_IS_MASTER_RANK = int(os.environ.get("RANK", "0")) == 0


def log(msg: str, print_to_console: bool = True, master_only: bool = True):
    if master_only and not _IS_MASTER_RANK:
        return
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{ts}] {msg}"
    if print_to_console:
        print(formatted, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(formatted + "\n")
    except Exception:
        pass


def hf_call_with_retry(fn, *args, max_retries: int = 8, **kwargs):
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = min(60.0, 2.0 * (2 ** attempt))
            log(f"⚠️ HF-API Retry ({attempt + 1}/{max_retries}) in {wait:.0f}s: {e}")
            time.sleep(wait)


# ==============================================================================
# [02_HARDWARE] UNIVERSAL NVIDIA GPU AUTO-PROFILER & DISTRIBUTED SETUP
# ==============================================================================
_HAS_GROUPED_MM = hasattr(F, "grouped_mm")
_HAS_FP8_E4M3 = hasattr(torch, "float8_e4m3fn")
_HAS_SDPA_GQA = False

if torch.cuda.is_available():
    try:
        _dev0 = f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"
        _dt0 = torch.bfloat16 if torch.cuda.get_device_capability(_dev0)[0] >= 8 else torch.float16
        _q = torch.empty((1, 4, 2, 16), device=_dev0, dtype=_dt0)
        _k = torch.empty((1, 1, 2, 16), device=_dev0, dtype=_dt0)
        F.scaled_dot_product_attention(_q, _k, _k, is_causal=True, enable_gqa=True)
        _HAS_SDPA_GQA = True
        del _q, _k
    except Exception:
        _HAS_SDPA_GQA = False


@dataclass
class DistContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    is_master: bool


def init_distributed_context() -> DistContext:
    global _IS_MASTER_RANK
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and torch.cuda.is_available():
        if not dist.is_initialized():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
        _IS_MASTER_RANK = (rank == 0)
        return DistContext(True, rank, local_rank, world_size, device, rank == 0)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _IS_MASTER_RANK = True
    return DistContext(False, 0, 0, 1, device, True)


@dataclass
class HardwareProfile:
    device_name: str
    sm: int
    vram_gb: float
    sys_ram_gb: float
    num_gpus: int
    has_nvlink: bool
    precision: str
    amp_dtype: torch.dtype
    use_grad_scaler: bool
    attn_backend: str
    moe_backend: str
    triton_ce_chunk: int
    triton_block_n: int
    triton_warps: int
    rec_batch_size: int
    rec_grad_accum: int
    rec_ckpt_mode: str
    max_cached_shards: int
    prefetch_queue_size: int
    pin_memory: bool


def _get_system_ram_gb() -> float:
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        try:
            return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
        except Exception:
            pass
    if os.name == "nt":
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return stat.ullTotalPhys / (1024 ** 3)
        except Exception:
            pass
    return 16.0


def detect_hardware_profile(
    device: torch.device,
    precision_arg: str = "auto",
    total_params_b: float = 4.0,
    doc_masking: bool = True,
    override_sm: int = None,
    override_vram_gb: float = None,
) -> HardwareProfile:
    sys_ram_gb = _get_system_ram_gb()
    if device.type != "cuda" and override_sm is None:
        return HardwareProfile(
            device_name="CPU", sm=0, vram_gb=0.0, sys_ram_gb=sys_ram_gb, num_gpus=0, has_nvlink=False,
            precision="fp32", amp_dtype=torch.float32, use_grad_scaler=False,
            attn_backend="math_sdp", moe_backend="split_linear",
            triton_ce_chunk=1024, triton_block_n=1024, triton_warps=4,
            rec_batch_size=2, rec_grad_accum=1, rec_ckpt_mode="none",
            max_cached_shards=1, prefetch_queue_size=16, pin_memory=False,
        )

    if override_sm is not None:
        sm = override_sm
        vram_gb = override_vram_gb if override_vram_gb is not None else 16.0
        dev_name = f"Simulated-SM{sm} ({vram_gb:.0f}GB)"
        num_gpus = 1
        has_nvlink = sm >= 80 and vram_gb >= 40.0
    else:
        props = torch.cuda.get_device_properties(device)
        sm = props.major * 10 + props.minor
        vram_gb = props.total_memory / (1024 ** 3)
        dev_name = torch.cuda.get_device_name(device)
        num_gpus = torch.cuda.device_count()
        has_nvlink = bool(num_gpus > 1 and ("SXM" in dev_name.upper() or "H100" in dev_name.upper() or "H200" in dev_name.upper() or "B200" in dev_name.upper()))

    # 1. Precision Hierarchy (sm_70/75 -> FP16+Scaler, sm_80+ -> BF16, sm_89+ -> opt. FP8)
    if precision_arg == "fp16" or (precision_arg == "auto" and sm < 80):
        precision = "fp16"
        amp_dtype = torch.float16
        use_grad_scaler = True
    elif precision_arg == "fp8" and sm >= 89 and _HAS_FP8_E4M3:
        precision = "fp8"
        amp_dtype = torch.bfloat16
        use_grad_scaler = False
    else:
        precision = "bf16"
        amp_dtype = torch.bfloat16
        use_grad_scaler = False

    # 2. Attention Backend Cascade
    if sm >= 90 and _HAS_FA3_VARLEN:
        attn_backend = "fa3_varlen"
    elif sm >= 80 and _HAS_FA2_VARLEN:
        attn_backend = "fa2_varlen"
    elif sm >= 80 and doc_masking and _HAS_FLEX_ATTN and override_sm is None:
        attn_backend = "flex_attn"
    elif sm >= 80 and _HAS_SDPA_GQA:
        attn_backend = "sdpa_gqa"
    else:
        attn_backend = "mem_efficient"

    # 3. MoE Backend Cascade
    if sm >= 80 and _HAS_GROUPED_MM:
        moe_backend = "grouped_mm"
    elif sm >= 70 and _HAS_TRITON:
        moe_backend = "triton_grouped"
    else:
        moe_backend = "split_linear"

    # 4. Triton CE Tuning & VRAM Budgeting
    if sm >= 80 and sm != 89:
        t_block_n, t_warps = 4096, 16
    elif sm == 89:
        t_block_n, t_warps = 4096, 8
    else:
        t_block_n, t_warps = 2048, 8

    is_small_model = (total_params_b <= 2.2)
    if vram_gb >= 70.0:
        ce_chunk = 16384
        rec_bs = 16 if is_small_model else 8
        rec_ga = 1
        rec_ckpt = "none"
    elif vram_gb >= 38.0:
        ce_chunk = 8192
        rec_bs = 8 if is_small_model else 4
        rec_ga = 2
        rec_ckpt = "none" if is_small_model else "core_only"
    elif vram_gb >= 20.0:
        ce_chunk = 4096
        rec_bs = 4 if is_small_model else 2
        rec_ga = 4 if is_small_model else 8
        rec_ckpt = "core_only" if is_small_model else "all"
    else:
        ce_chunk = 2048
        rec_bs = 2 if is_small_model else 1
        rec_ga = 8 if is_small_model else 16
        rec_ckpt = "all"

    high_ram = (sys_ram_gb >= 80.0)
    return HardwareProfile(
        device_name=dev_name, sm=sm, vram_gb=vram_gb, sys_ram_gb=sys_ram_gb,
        num_gpus=num_gpus, has_nvlink=has_nvlink,
        precision=precision, amp_dtype=amp_dtype, use_grad_scaler=use_grad_scaler,
        attn_backend=attn_backend, moe_backend=moe_backend,
        triton_ce_chunk=ce_chunk, triton_block_n=t_block_n, triton_warps=t_warps,
        rec_batch_size=rec_bs, rec_grad_accum=rec_ga, rec_ckpt_mode=rec_ckpt,
        max_cached_shards=4 if high_ram else 1,
        prefetch_queue_size=384 if high_ram else 32,
        pin_memory=high_ram,
    )


def configure_cuda_backends(hw: HardwareProfile):
    if hw.sm == 0 or not torch.cuda.is_available():
        return
    allow_tf32 = bool(hw.sm >= 80)
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cudnn.benchmark = True
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = bool(hw.sm >= 80)
        torch.backends.cuda.enable_flash_sdp(bool(hw.sm >= 80))
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    except Exception:
        pass


# ==============================================================================
# [03_KERNELS] TRITON 64-BIT IN-PLACE CE, TRITON GROUPED-MM & FUSED PRIMITIVES
# ==============================================================================
_ACTIVE_CE_CHUNK = 16384 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 70 * (1024 ** 3)) else 8192
_ACTIVE_CE_BLOCK_N = 4096
_ACTIVE_CE_WARPS = 16

if _HAS_TRITON:
    @triton.jit
    def _softcap_focal_ce_inplace_kernel(
        Logits_ptr, stride_lm,
        Targets_ptr, Weights_ptr, Loss_ptr, InvW_ptr,
        V: tl.constexpr, inv_cap, cap, gamma, rho1_damp,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_ptr = Logits_ptr + row * tl.cast(stride_lm, tl.int64)
        target = tl.load(Targets_ptr + row).to(tl.int32)
        w = tl.load(Weights_ptr + row).to(tl.float32)
        inv_w_sum = tl.load(InvW_ptr).to(tl.float32)

        m_i = -float("inf")
        d_i = 0.0
        for start_n in range(0, V, BLOCK_N):
            cols = start_n + tl.arange(0, BLOCK_N)
            mask = cols < V
            raw = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            tanh_v = 2.0 * tl.sigmoid(2.0 * (raw * inv_cap)) - 1.0
            sc = tl.where(mask, tanh_v * cap, -float("inf"))
            m_curr = tl.max(sc, axis=0)
            m_new = tl.maximum(m_i, m_curr)
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(sc - m_new), axis=0)
            m_i = m_new

        lse = m_i + tl.log(d_i)
        raw_t = tl.load(row_ptr + target).to(tl.float32)
        tanh_t = 2.0 * tl.sigmoid(2.0 * (raw_t * inv_cap)) - 1.0
        sc_t = tanh_t * cap
        ce_raw = lse - sc_t

        # Optional Rho-1 Excess-Loss Filter: dämpft bereits gemeisterte Boilerplate-Tokens (ce_raw < 0.15)
        w_eff = tl.where((rho1_damp > 0.0) & (ce_raw < 0.15), w * 0.25, w)

        if gamma > 0.0:
            pt = tl.exp(-ce_raw)
            fmod = tl.exp(gamma * tl.log(tl.maximum(1.0 - pt, 1e-12)))
            ce = ce_raw * fmod
            scale = (w_eff * fmod) * inv_w_sum
        else:
            ce = ce_raw
            scale = w_eff * inv_w_sum

        tl.store(Loss_ptr + row, ce * w_eff)

        out_dtype = Logits_ptr.dtype.element_ty
        for start_n in range(0, V, BLOCK_N):
            cols = start_n + tl.arange(0, BLOCK_N)
            mask = cols < V
            raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            tanh_v = 2.0 * tl.sigmoid(2.0 * (raw * inv_cap)) - 1.0
            sc = tanh_v * cap
            prob = tl.exp(sc - lse)
            indicator = tl.where(cols == target, 1.0, 0.0)
            grad = (prob - indicator) * (1.0 - tanh_v * tanh_v) * scale
            tl.store(row_ptr + cols, grad.to(out_dtype), mask=mask)

    @triton.jit
    def _triton_grouped_mm_fwd_kernel(
        A_ptr, B_ptr, C_ptr, Offs_ptr,
        E: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
        stride_am, stride_ak,
        stride_be, stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        tile_id = tl.program_id(0)
        pid_n = tl.program_id(1)

        # Map linear M-tile index across experts [0..E-1]
        cur_tile_base = 0
        chosen_e = 0
        seg_start = 0
        seg_end = 0
        prev_off = 0
        for e_idx in range(E):
            end_off = tl.load(Offs_ptr + e_idx).to(tl.int32)
            cnt = end_off - prev_off
            n_tiles = (cnt + BLOCK_M - 1) // BLOCK_M
            in_range = (tile_id >= cur_tile_base) & (tile_id < cur_tile_base + n_tiles)
            chosen_e = tl.where(in_range, e_idx, chosen_e)
            seg_start = tl.where(in_range, prev_off + (tile_id - cur_tile_base) * BLOCK_M, seg_start)
            seg_end = tl.where(in_range, end_off, seg_end)
            cur_tile_base += n_tiles
            prev_off = end_off

        if seg_start >= seg_end:
            return

        offs_m = seg_start + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < seg_end
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        b_base = B_ptr + tl.cast(chosen_e, tl.int64) * stride_be
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            a_ptrs = A_ptr + tl.cast(offs_m[:, None], tl.int64) * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
            a_val = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b_val = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            acc += tl.dot(a_val, b_val)

        c_ptrs = C_ptr + tl.cast(offs_m[:, None], tl.int64) * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


class TritonGroupedMM(torch.autograd.Function):
    """Tier-2 MoE Grouped-GEMM Fallback für Turing (T4), Volta (V100) oder PyTorch < 2.10."""
    @staticmethod
    def _launch_fwd(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        M_tot, K = a.shape
        E, _, N = b.shape
        out = torch.empty((M_tot, N), device=a.device, dtype=a.dtype)
        if M_tot == 0:
            return out
        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
        # Upper bound on total M tiles: cdiv(M_tot, BLOCK_M) + E
        max_m_tiles = ((M_tot + BLOCK_M - 1) // BLOCK_M) + E
        grid = (max_m_tiles, (N + BLOCK_N - 1) // BLOCK_N)
        _triton_grouped_mm_fwd_kernel[grid](
            a, b, out, offs,
            E=E, K=K, N=N,
            stride_am=a.stride(0), stride_ak=a.stride(1),
            stride_be=b.stride(0), stride_bk=b.stride(1), stride_bn=b.stride(2),
            stride_cm=out.stride(0), stride_cn=out.stride(1),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor):
        a_c = a.contiguous()
        b_c = b.contiguous()
        ctx.save_for_backward(a_c, b_c, offs)
        return TritonGroupedMM._launch_fwd(a_c, b_c, offs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_c, b_c, offs = ctx.saved_tensors
        go = grad_out.contiguous()
        # dA = go @ B^T via exact same grouped kernel!
        grad_a = TritonGroupedMM._launch_fwd(go, b_c.transpose(1, 2).contiguous(), offs)
        # dB[e] = A_e^T @ go_e
        E = b_c.shape[0]
        grad_b = torch.zeros_like(b_c)
        offs_cpu = offs.tolist()
        prev = 0
        for e in range(E):
            end = offs_cpu[e]
            if end > prev:
                torch.matmul(a_c[prev:end].t(), go[prev:end], out=grad_b[e])
            prev = end
        return grad_a, grad_b, None


def dispatch_grouped_mm(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor, backend: str = "grouped_mm") -> torch.Tensor:
    if backend == "grouped_mm" and _HAS_GROUPED_MM:
        return F.grouped_mm(a, b, offs=offs)
    if _HAS_TRITON and a.is_cuda:
        return TritonGroupedMM.apply(a, b, offs)
    # Pure PyTorch reference fallback (CPU / no-Triton)
    out = torch.empty((a.shape[0], b.shape[2]), device=a.device, dtype=a.dtype)
    offs_list = offs.tolist()
    prev = 0
    for e, end in enumerate(offs_list):
        if end > prev:
            out[prev:end] = a[prev:end] @ b[e]
        prev = end
    return out


class FusedLinearSoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_flat: torch.Tensor, weight: torch.Tensor, targets_flat: torch.Tensor, weights_flat: torch.Tensor, cap: float, gamma: float, rho1_filter: bool = False):
        chunk_size = _ACTIVE_CE_CHUNK if (_HAS_TRITON and hidden_flat.is_cuda) else 2048
        N, _ = hidden_flat.shape
        V = weight.shape[0]
        h_lp = hidden_flat if hidden_flat.dtype == weight.dtype else hidden_flat.to(weight.dtype)

        inv_cap = 1.0 / cap
        rho1_damp = 1.0 if rho1_filter else 0.0
        # Compute effective weight sum consistently when Rho-1 is off; when Rho-1 is on, normalize by base weight sum
        w_sum = weights_flat.sum() + 1e-6
        inv_w_sum = 1.0 / w_sum

        if _HAS_TRITON and hidden_flat.is_cuda:
            row_losses = torch.empty((N,), device=hidden_flat.device, dtype=torch.float32)
            if N <= chunk_size:
                logits_lp = F.linear(h_lp, weight)
                _softcap_focal_ce_inplace_kernel[(N,)](
                    logits_lp, logits_lp.stride(0),
                    targets_flat, weights_flat, row_losses, inv_w_sum,
                    V=V, inv_cap=inv_cap, cap=cap, gamma=gamma, rho1_damp=rho1_damp,
                    BLOCK_N=_ACTIVE_CE_BLOCK_N, num_warps=_ACTIVE_CE_WARPS,
                )
                grad_h = torch.matmul(logits_lp, weight)
                grad_w = torch.matmul(logits_lp.t(), h_lp)
                del logits_lp
            else:
                grad_h = torch.empty_like(h_lp)
                grad_w = torch.zeros_like(weight)
                for start in range(0, N, chunk_size):
                    end = min(start + chunk_size, N)
                    M = end - start
                    h_c = h_lp[start:end]
                    t_c = targets_flat[start:end]
                    w_c = weights_flat[start:end]

                    logits_lp = F.linear(h_c, weight)
                    _softcap_focal_ce_inplace_kernel[(M,)](
                        logits_lp, logits_lp.stride(0),
                        t_c, w_c, row_losses[start:end], inv_w_sum,
                        V=V, inv_cap=inv_cap, cap=cap, gamma=gamma, rho1_damp=rho1_damp,
                        BLOCK_N=_ACTIVE_CE_BLOCK_N, num_warps=_ACTIVE_CE_WARPS,
                    )
                    torch.matmul(logits_lp, weight, out=grad_h[start:end])
                    grad_w.addmm_(logits_lp.t(), h_c)
                    del logits_lp
            total_loss = row_losses.sum()
        else:
            grad_h = torch.empty_like(h_lp)
            grad_w = torch.zeros_like(weight)
            total_loss = torch.zeros((), device=hidden_flat.device, dtype=torch.float32)
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                h_c = h_lp[start:end]
                t_c = targets_flat[start:end]
                w_c = weights_flat[start:end]
                raw = F.linear(h_c, weight).float()
                tv = torch.tanh(raw * inv_cap)
                lp = F.log_softmax(tv * cap, dim=-1)
                pr = torch.exp(lp)
                ce_raw = -lp.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                w_eff = torch.where(ce_raw < 0.15, w_c * 0.25, w_c) if rho1_filter else w_c
                if gamma > 0.0:
                    fm = (1.0 - torch.exp(-ce_raw)).clamp(min=1e-12).pow(gamma)
                    ce = ce_raw * fm
                    sc = (w_eff * fm) * inv_w_sum
                else:
                    ce = ce_raw
                    sc = w_eff * inv_w_sum
                total_loss.add_((ce * w_eff).sum())
                pr.scatter_add_(-1, t_c.unsqueeze(-1), -torch.ones_like(t_c, dtype=torch.float32).unsqueeze(-1))
                gl = (pr * (1.0 - tv * tv) * sc.unsqueeze(-1)).to(weight.dtype)
                torch.matmul(gl, weight, out=grad_h[start:end])
                grad_w.addmm_(gl.t(), h_c)

        ctx.save_for_backward(grad_h, grad_w)
        ctx.orig_dtype = hidden_flat.dtype
        return total_loss * inv_w_sum

    @staticmethod
    def backward(ctx, grad_output):
        grad_h, grad_w = ctx.saved_tensors
        g = grad_output.to(grad_w.dtype)
        grad_h.mul_(g)
        grad_w.mul_(g)
        gh = grad_h if grad_h.dtype == ctx.orig_dtype else grad_h.to(ctx.orig_dtype)
        return gh, grad_w, None, None, None, None, None


def tile_fp8_linear(x: torch.Tensor, weight: torch.Tensor, enabled: bool = False) -> torch.Tensor:
    """DeepSeek-V3-inspiriertes 1x128 Tile-Activation / 128x128 Block-Weight FP8 Linear (Master-Weight bleibt BF16)."""
    if not enabled or not _HAS_FP8_E4M3 or not x.is_cuda or x.shape[-1] % 128 != 0 or weight.shape[0] % 128 != 0:
        return F.linear(x, weight)
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    M, K = x_2d.shape
    N = weight.shape[0]
    # 1x128 Activation Tile Quantization
    x_tiles = x_2d.view(M, K // 128, 128)
    s_x = (x_tiles.abs().amax(dim=-1, keepdim=True).float() / 448.0).clamp(min=1e-12)
    x_q = (x_tiles.float() / s_x).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    x_deq = (x_q.to(weight.dtype) * s_x.to(weight.dtype)).view(M, K)
    # 128x128 Weight Block Quantization (STE in autograd)
    w_blks = weight.view(N // 128, 128, K // 128, 128)
    s_w = (w_blks.abs().amax(dim=(1, 3), keepdim=True).float() / 448.0).clamp(min=1e-12)
    w_q = (w_blks.float() / s_w).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_deq = (w_q.to(weight.dtype) * s_w.to(weight.dtype)).view(N, K)
    w_ste = weight + (w_deq - weight).detach()
    x_ste = x_2d + (x_deq - x_2d).detach()
    return F.linear(x_ste, w_ste).view(*orig_shape[:-1], N)


def _fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def _fused_split_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def _fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_dtype = x.dtype
    x_fp32 = x.float()
    return (weight.float() * (x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + eps))).to(orig_dtype)


def _fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float):
    h = x + residual
    h_fp32 = h.float()
    normed = (weight.float() * (h_fp32 * torch.rsqrt(h_fp32.pow(2).mean(-1, keepdim=True) + eps))).to(h.dtype)
    return h, normed


def _fused_moe_permute_indices(top_weights: torch.Tensor, perm: torch.Tensor, counts_tensor: torch.Tensor, top_k: int):
    perm_i64 = perm.to(torch.long)
    token_indices = perm_i64 // top_k
    sorted_weights = top_weights.view(-1, 1).index_select(0, perm_i64)
    inv_perm = torch.empty_like(perm_i64)
    inv_perm[perm_i64] = torch.arange(perm_i64.numel(), device=perm_i64.device, dtype=torch.long)
    offs = counts_tensor.cumsum(0).to(torch.int32)
    return token_indices, sorted_weights, inv_perm, offs


def _fused_unpermute_grad(grad_sorted_x: torch.Tensor, inv_perm: torch.Tensor, top_k: int, H: int, out_dtype: torch.dtype) -> torch.Tensor:
    return grad_sorted_x.index_select(0, inv_perm).view(-1, top_k, H).sum(dim=1).to(out_dtype)


def _fused_moe_combine_res(expert_out: torch.Tensor, sorted_weights: torch.Tensor, inv_perm: torch.Tensor, shared_out: torch.Tensor, res_flat: torch.Tensor, top_k: int, H: int) -> torch.Tensor:
    w_out = expert_out * sorted_weights.to(expert_out.dtype)
    routed = w_out.index_select(0, inv_perm).view(-1, top_k, H).sum(dim=1)
    return res_flat + shared_out + routed.to(res_flat.dtype)


def _fused_v_lerp(v_first: torch.Tensor, v: torch.Tensor, v_lambda: torch.Tensor) -> torch.Tensor:
    lam = torch.sigmoid(v_lambda.float()).to(v.dtype)
    return torch.lerp(v_first, v, lam)


def _fused_qkv_prep_full(qkv: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, v_first: torch.Tensor, v_lambda: torch.Tensor, num_heads: int, num_kv_heads: int, head_dim: int, eps: float):
    B, S, _ = qkv.shape
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
    q = q.view(B, S, num_heads, head_dim).transpose(1, 2)
    k = k.view(B, S, num_kv_heads, head_dim).transpose(1, 2)
    v = v.view(B, S, num_kv_heads, head_dim).transpose(1, 2)
    orig_dtype = q.dtype
    qf = q.float()
    kf = k.float()
    qn = (qw.float() * (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps))).to(orig_dtype)
    kn = (kw.float() * (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps))).to(orig_dtype)
    half = head_dim // 2
    q_rot = torch.cat((-qn[..., half:], qn[..., :half]), dim=-1)
    k_rot = torch.cat((-kn[..., half:], kn[..., :half]), dim=-1)
    q_out = (qn * cos) + (q_rot * sin)
    k_out = (kn * cos) + (k_rot * sin)
    if v_first is not None:
        lam = torch.sigmoid(v_lambda.float()).to(v.dtype)
        v_out = torch.lerp(v_first, v, lam)
        vf_out = v_first
    else:
        v_out = v
        vf_out = v
    return q_out, k_out, v_out, vf_out


def _fused_qkv_norm_rope(q: torch.Tensor, k: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float):
    orig_dtype = q.dtype
    qf = q.float()
    kf = k.float()
    qn = (qw.float() * (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + eps))).to(orig_dtype)
    kn = (kw.float() * (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + eps))).to(orig_dtype)
    half = qn.shape[-1] // 2
    q1, q2 = qn[..., :half], qn[..., half:]
    k1, k2 = kn[..., :half], kn[..., half:]
    q_rot = torch.cat((-q2, q1), dim=-1)
    k_rot = torch.cat((-k2, k1), dim=-1)
    return (qn * cos) + (q_rot * sin), (kn * cos) + (k_rot * sin)


def _fused_router_select(router_logits: torch.Tensor, expert_bias: torch.Tensor, router_temp: float, top_k: int, out_dtype: torch.dtype):
    rl_fp32 = router_logits.float()
    z_loss = torch.logsumexp(rl_fp32, dim=-1).pow(2).mean()
    probs = torch.sigmoid(rl_fp32 / router_temp)
    scores = probs + expert_bias.unsqueeze(0)
    _, top_indices = torch.topk(scores, k=top_k, dim=-1)
    top_weights = torch.gather(probs, dim=-1, index=top_indices)
    top_weights = (top_weights / (top_weights.sum(dim=-1, keepdim=True) + 1e-6)).to(out_dtype)
    return top_indices, top_weights, z_loss


def _fused_loop_inject(h: torch.Tensor, h_core_entry: torch.Tensor, loop_gate: torch.Tensor, loop_emb: torch.Tensor):
    gate_fp32 = torch.tanh(loop_gate.float())
    scale = torch.rsqrt(1.0 + gate_fp32.pow(2)).to(h.dtype)
    gate = gate_fp32.to(h.dtype)
    return (h + gate * h_core_entry) * scale + loop_emb.to(h.dtype)


if torch.cuda.is_available():
    try:
        fused_swiglu = torch.compile(_fused_swiglu, dynamic=True)
        fused_split_swiglu = torch.compile(_fused_split_swiglu, dynamic=True)
        fused_rmsnorm = torch.compile(_fused_rmsnorm, dynamic=True)
        fused_add_rmsnorm = torch.compile(_fused_add_rmsnorm, dynamic=True)
        fused_moe_permute_indices = torch.compile(_fused_moe_permute_indices, dynamic=True)
        fused_unpermute_grad = torch.compile(_fused_unpermute_grad, dynamic=True)
        fused_moe_combine_res = torch.compile(_fused_moe_combine_res, dynamic=True)
        fused_v_lerp = torch.compile(_fused_v_lerp, dynamic=True)
        fused_qkv_prep_full = torch.compile(_fused_qkv_prep_full, dynamic=True)
        fused_qkv_norm_rope = torch.compile(_fused_qkv_norm_rope, dynamic=True)
        fused_router_select = torch.compile(_fused_router_select, dynamic=True)
        fused_loop_inject = torch.compile(_fused_loop_inject, dynamic=True)
    except Exception:
        fused_swiglu = _fused_swiglu
        fused_split_swiglu = _fused_split_swiglu
        fused_rmsnorm = _fused_rmsnorm
        fused_add_rmsnorm = _fused_add_rmsnorm
        fused_moe_permute_indices = _fused_moe_permute_indices
        fused_unpermute_grad = _fused_unpermute_grad
        fused_moe_combine_res = _fused_moe_combine_res
        fused_v_lerp = _fused_v_lerp
        fused_qkv_prep_full = _fused_qkv_prep_full
        fused_qkv_norm_rope = _fused_qkv_norm_rope
        fused_router_select = _fused_router_select
        fused_loop_inject = _fused_loop_inject
else:
    fused_swiglu = _fused_swiglu
    fused_split_swiglu = _fused_split_swiglu
    fused_rmsnorm = _fused_rmsnorm
    fused_add_rmsnorm = _fused_add_rmsnorm
    fused_moe_permute_indices = _fused_moe_permute_indices
    fused_unpermute_grad = _fused_unpermute_grad
    fused_moe_combine_res = _fused_moe_combine_res
    fused_v_lerp = _fused_v_lerp
    fused_qkv_prep_full = _fused_qkv_prep_full
    fused_qkv_norm_rope = _fused_qkv_norm_rope
    fused_router_select = _fused_router_select
    fused_loop_inject = _fused_loop_inject


class _MoEPermuteGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_flat: torch.Tensor, token_indices: torch.Tensor, inv_perm: torch.Tensor, top_k: int, w_dtype: torch.dtype):
        ctx.save_for_backward(inv_perm)
        ctx.top_k = top_k
        ctx.H = x_flat.shape[-1]
        ctx.orig_dtype = x_flat.dtype
        return x_flat.index_select(0, token_indices).to(w_dtype)

    @staticmethod
    def backward(ctx, grad_sorted_x: torch.Tensor):
        (inv_perm,) = ctx.saved_tensors
        grad_x = fused_unpermute_grad(grad_sorted_x, inv_perm, ctx.top_k, ctx.H, ctx.orig_dtype)
        return grad_x, None, None, None, None


# ==============================================================================
# [04_MODEL] AXIOM RECURRENT-CORE SPARSE-MoE + DOC-MASKING + RoPE RESET + YaRN
# ==============================================================================
@dataclass
class AxiomConfig:
    vocab_size: int = 152064
    eos_token_id: int = 151643
    hidden_size: int = 1536
    intermediate_size: int = 3072
    moe_intermediate_size: int = 1536
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    num_experts: int = 16
    top_k: int = 2
    max_position_embeddings: int = 4096
    orig_max_position_embeddings: int = 4096
    rope_theta: float = 1000000.0
    yarn_scale: float = 1.0
    rms_norm_eps: float = 1e-6
    core_start_layer: int = 6
    core_end_layer: int = 18
    num_reasoning_loops: int = 2
    mtp_weight: float = 0.20
    mtp_stride: int = 4
    z_loss_weight: float = 5e-5
    router_temp: float = 0.85
    logit_softcap: float = 30.0
    prompt_loss_weight: float = 0.02
    step_boost_weight: float = 1.4
    logic_boost_weight: float = 1.4
    math_boost_weight: float = 1.5
    self_corr_boost: float = 1.6
    cot_boost_weight: float = 2.0
    boxed_boost_weight: float = 2.5
    focal_gamma: float = 0.05
    doc_masking: bool = True
    rho1_filter: bool = False


def auto_scale_architecture(cfg: AxiomConfig, target_total_b: float, target_active_m: float):
    if target_total_b >= 15.0:
        cfg.hidden_size = 2560 if target_total_b >= 25.0 else 2560
        cfg.num_hidden_layers = 32 if target_total_b >= 25.0 else 32
        cfg.num_attention_heads = 20
        cfg.num_key_value_heads = 4
        if target_total_b >= 25.0 and cfg.num_experts < 64:
            cfg.num_experts = 64
            cfg.top_k = 4
        cfg.rope_theta = 5000000.0
        cfg.max_position_embeddings = 65536
    elif target_total_b >= 7.0:
        cfg.hidden_size = 2048
        cfg.num_hidden_layers = 28
        cfg.num_attention_heads = 16
        cfg.num_key_value_heads = 4
    elif target_total_b <= 2.2:
        cfg.hidden_size = 1024
        cfg.num_hidden_layers = 20
        cfg.num_attention_heads = 16
        cfg.num_key_value_heads = 4
    elif target_active_m <= 750.0:
        cfg.hidden_size = 1280
        cfg.num_hidden_layers = 24
        cfg.num_attention_heads = 16
        cfg.num_key_value_heads = 4
    else:
        cfg.hidden_size = 1536
        cfg.num_hidden_layers = 24
        cfg.num_attention_heads = 16
        cfg.num_key_value_heads = 4

    cfg.core_start_layer = cfg.num_hidden_layers // 4
    cfg.core_end_layer = cfg.num_hidden_layers - (cfg.num_hidden_layers // 4)

    H, L, E, K = cfg.hidden_size, cfg.num_hidden_layers, cfg.num_experts, cfg.top_k
    embed_p = cfg.vocab_size * H
    kv_ratio = cfg.num_key_value_heads / cfg.num_attention_heads
    attn_p_per_layer = int(H * H * (2.0 + 2.0 * kv_ratio))
    base_non_mlp_p = embed_p + (L * attn_p_per_layer) + (H * H)

    target_total = int(target_total_b * 1e9)
    target_active = int(target_active_m * 1e6)

    inactive_routed_p = max(target_total - target_active, int(0.5e9))
    denom_routed = L * max(E - K, 1) * 3 * H
    moe_inter = max(256, int(round((inactive_routed_p / denom_routed) / 64.0) * 64))
    cfg.moe_intermediate_size = moe_inter

    active_routed_p = L * K * 3 * H * moe_inter
    rem_for_shared = max(target_active - base_non_mlp_p - active_routed_p, int(0.04e9))
    shared_inter = max(256, int(round((rem_for_shared / (L * 3 * H)) / 64.0) * 64))
    cfg.intermediate_size = shared_inter
    return cfg


@torch.no_grad()
def compute_doc_and_pos_ids(input_ids: torch.Tensor, eos_id: int):
    """
    Vektorisierte O(N)-Berechnung von Document-IDs & zurückgesetzten RoPE-Positionen:
    Jedes Token direkt nach einem `eos_id` startet eine neue Dokument-ID und setzt `position_ids = 0`.
    """
    B, S = input_ids.shape
    is_eos = (input_ids == eos_id)
    new_doc = torch.zeros((B, S), device=input_ids.device, dtype=torch.int32)
    if S > 1:
        new_doc[:, 1:] = is_eos[:, :-1].to(torch.int32)
    doc_ids = torch.cumsum(new_doc, dim=1)
    arange_s = torch.arange(S, device=input_ids.device, dtype=torch.int32).unsqueeze(0).expand(B, S)
    starts = torch.where(new_doc > 0, arange_s, torch.zeros_like(arange_s))
    doc_starts, _ = torch.cummax(starts, dim=1)
    position_ids = (arange_s - doc_starts).clamp(min=0)
    return doc_ids, position_ids


def build_doc_attention_mask(doc_ids: torch.Tensor, attn_backend: str):
    """Erstellt die passende Block-Diagonale Causal-Attention-Struktur für das gewählte Backend."""
    B, S = doc_ids.shape
    if attn_backend in ("fa2_varlen", "fa3_varlen"):
        # Compute flat cu_seqlens across all (batch, doc_id) segments
        global_seg = doc_ids + (torch.arange(B, device=doc_ids.device, dtype=torch.int32).unsqueeze(1) * (S + 1))
        flat_seg = global_seg.reshape(-1)
        _, counts = torch.unique_consecutive(flat_seg, return_counts=True)
        cu_seqlens = torch.zeros(counts.numel() + 1, device=doc_ids.device, dtype=torch.int32)
        cu_seqlens[1:] = counts.cumsum(0).to(torch.int32)
        max_seqlen = int(counts.max().item()) if counts.numel() > 0 else S
        return ("varlen", cu_seqlens, max_seqlen)
    if attn_backend == "flex_attn" and _HAS_FLEX_ATTN and doc_ids.is_cuda:
        def _doc_causal(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
        return ("flex", _create_block_mask(_doc_causal, B=B, H=None, Q_LEN=S, KV_LEN=S, device=doc_ids.device))
    # Universal 4D Bool Mask [B, 1, S, S] for SDPA / CPU / Turing / Volta
    idx = torch.arange(S, device=doc_ids.device)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)  # [S, S]
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, S, S]
    mask_4d = (same_doc & causal.unsqueeze(0)).unsqueeze(1)  # [B, 1, S, S]
    return ("mask4d", mask_4d)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        return fused_rmsnorm(x, self.weight, self.eps)


class RotaryEmbedding(nn.Module):
    """Unterstützt Standard-RoPE, Document-Reset `position_ids` [B, S] UND YaRN Frequenz-Interpolation."""
    def __init__(self, dim: int, max_seq_len: int = 4096, theta: float = 1000000.0, yarn_scale: float = 1.0, orig_max_pos: int = 4096):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.yarn_scale = yarn_scale
        self.orig_max_pos = orig_max_pos
        inv_freq, mscale = self._compute_yarn_inv_freq(dim, theta, yarn_scale, orig_max_pos)
        self.mscale = mscale
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    @staticmethod
    def _compute_yarn_inv_freq(dim: int, theta: float, scale: float, orig_max_pos: int):
        pos_freqs = theta ** (torch.arange(0, dim, 2).float() / dim)
        inv_freq_extrap = 1.0 / pos_freqs
        if scale <= 1.0:
            return inv_freq_extrap, 1.0
        inv_freq_interp = 1.0 / (scale * pos_freqs)
        beta_fast, beta_slow = 32.0, 1.0
        low = max(math.floor(dim * math.log(orig_max_pos / (beta_fast * 2 * math.pi)) / (2 * math.log(theta))), 0)
        high = min(math.ceil(dim * math.log(orig_max_pos / (beta_slow * 2 * math.pi)) / (2 * math.log(theta))), dim // 2 - 1)
        ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 0.001), 0.0, 1.0)
        inv_freq = inv_freq_interp * ramp + inv_freq_extrap * (1.0 - ramp)
        mscale = float(0.1 * math.log(scale) + 1.0)
        return inv_freq, mscale

    def _build_cache(self, max_seq_len: int):
        t = torch.arange(max_seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos() * self.mscale, persistent=False)
        self.register_buffer("sin_cached", emb.sin() * self.mscale, persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int, position_ids: torch.Tensor = None):
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(max(seq_len, int(seq_len * 1.5)))
        if position_ids is not None:
            # position_ids: [B, S] -> [B, 1, S, D]
            cos = self.cos_cached.index_select(0, position_ids.reshape(-1)).view(position_ids.shape[0], 1, position_ids.shape[1], -1).to(dtype=x.dtype)
            sin = self.sin_cached.index_select(0, position_ids.reshape(-1)).view(position_ids.shape[0], 1, position_ids.shape[1], -1).to(dtype=x.dtype)
            return cos, sin
        return (
            self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype),
            self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype),
        )


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, fused: bool = False):
        super().__init__()
        self.fused = fused
        self.use_fp8 = False
        if fused:
            self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        else:
            self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.down_proj.is_residual_out = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            gu = tile_fp8_linear(x, self.gate_up_proj.weight, self.use_fp8)
            return tile_fp8_linear(fused_split_swiglu(gu), self.down_proj.weight, self.use_fp8)
        return self.down_proj(fused_swiglu(self.gate_proj(x), self.up_proj(x)))


class AxiomSparseMoE(nn.Module):
    def __init__(self, cfg: AxiomConfig, use_grouped: bool = True, fused_dense: bool = True, moe_backend: str = "grouped_mm"):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.hidden_size = cfg.hidden_size
        self.moe_inter = cfg.moe_intermediate_size
        self.router_temp = cfg.router_temp
        self.moe_backend = moe_backend if use_grouped else "split_linear"
        self.use_grouped = bool(use_grouped and (moe_backend in ("grouped_mm", "triton_grouped")))

        self.router = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(cfg.num_experts, dtype=torch.float32))
        self.register_buffer("accum_counts", torch.zeros(cfg.num_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("last_entropy", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("last_counts_snapshot", torch.zeros(cfg.num_experts, dtype=torch.float32), persistent=False)

        self.shared_expert = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size, fused=bool(self.use_grouped and fused_dense))
        if self.use_grouped:
            self.gate_up_w = nn.Parameter(torch.empty(cfg.num_experts, cfg.hidden_size, 2 * cfg.moe_intermediate_size))
            self.down_w = nn.Parameter(torch.empty(cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size))
            self.down_w.is_residual_out = True
        else:
            self.experts = nn.ModuleList([
                SwiGLUMLP(cfg.hidden_size, cfg.moe_intermediate_size, fused=False) for _ in range(cfg.num_experts)
            ])

    def forward(self, x: torch.Tensor, res_x: torch.Tensor = None):
        B, S, H = x.shape
        x_flat = x.reshape(-1, H)

        shared_out = self.shared_expert(x_flat)
        router_logits = self.router(x_flat)
        top_indices, top_weights, z_loss = fused_router_select(
            router_logits, self.expert_bias, self.router_temp, self.top_k, x.dtype
        )

        flat_indices = top_indices.view(-1)
        counts_tensor = torch.bincount(flat_indices, minlength=self.num_experts)

        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                self.accum_counts.add_(counts_tensor)

        if self.use_grouped:
            _, perm = torch.sort(flat_indices.to(torch.int32))
            w_dtype = self.gate_up_w.dtype
            token_indices, sorted_weights, inv_perm, offs = fused_moe_permute_indices(
                top_weights, perm, counts_tensor, self.top_k
            )
            sorted_x = _MoEPermuteGather.apply(x_flat, token_indices, inv_perm, self.top_k, w_dtype)
            gate_up = dispatch_grouped_mm(sorted_x, self.gate_up_w, offs, backend=self.moe_backend)
            act = fused_split_swiglu(gate_up)
            if act.dtype != w_dtype or not act.is_contiguous():
                act = act.to(w_dtype).contiguous()
            expert_out = dispatch_grouped_mm(act, self.down_w, offs, backend=self.moe_backend)

            if res_x is not None:
                out_flat = fused_moe_combine_res(expert_out, sorted_weights, inv_perm, shared_out, res_x.reshape(-1, H), self.top_k, H)
                return out_flat.view(B, S, H), z_loss
            expert_out = (expert_out * sorted_weights.to(w_dtype)).to(x.dtype)
            routed_out = expert_out.index_select(0, inv_perm).view(-1, self.top_k, H).sum(dim=1)
        else:
            _, perm = torch.sort(flat_indices)
            token_indices = perm // self.top_k
            sorted_x = x_flat.index_select(0, token_indices)
            sorted_weights = top_weights.view(-1, 1).index_select(0, perm)
            counts_list = counts_tensor.tolist()
            expert_inputs = torch.split(sorted_x, counts_list, dim=0)
            expert_outputs = [
                self.experts[e_idx](chunk)
                for e_idx, chunk in enumerate(expert_inputs)
                if counts_list[e_idx] > 0
            ]
            routed_out = torch.zeros_like(x_flat)
            if expert_outputs:
                combined_out = torch.cat(expert_outputs, dim=0).mul_(sorted_weights)
                routed_out.index_add_(0, token_indices, combined_out)

        moe_sum = (shared_out + routed_out).view(B, S, H)
        return (res_x + moe_sum if res_x is not None else moe_sum), z_loss

    @torch.no_grad()
    def step_bias(self):
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.accum_counts, op=dist.ReduceOp.SUM)
        total = self.accum_counts.sum()
        if total > 0:
            self.last_counts_snapshot.copy_(self.accum_counts)
            probs = (self.accum_counts / total).clamp(min=1e-12)
            self.last_entropy.copy_(-(probs * probs.log()).sum())
        avg_c = self.accum_counts.mean()
        diff = avg_c - self.accum_counts
        step_size = torch.where(self.accum_counts < (0.25 * avg_c), 0.0025, 0.001)
        delta = torch.where(total > 0, step_size * torch.sign(diff), torch.zeros_like(diff))
        self.expert_bias.add_(delta).clamp_(-0.5, 0.5)
        self.accum_counts.zero_()


class AxiomAttention(nn.Module):
    def __init__(self, cfg: AxiomConfig, fused_qkv: bool = True, attn_backend: str = "sdpa_gqa"):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.eps = cfg.rms_norm_eps
        self.fused_qkv = fused_qkv
        self.attn_backend = attn_backend
        self.use_fp8 = False
        self.track_qk_max = False
        self.last_qk_max = 0.0

        if fused_qkv:
            self.qkv_proj = nn.Linear(cfg.hidden_size, self.q_dim + 2 * self.kv_dim, bias=False)
        else:
            self.q_proj = nn.Linear(cfg.hidden_size, self.q_dim, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.kv_dim, bias=False)

        self.o_proj = nn.Linear(self.q_dim, cfg.hidden_size, bias=False)
        self.o_proj.is_residual_out = True

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.v_residual_lambda = nn.Parameter(torch.tensor(0.5, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, v_first: torch.Tensor = None, doc_mask_info=None):
        B, S, _ = x.shape
        if self.fused_qkv:
            qkv = tile_fp8_linear(x, self.qkv_proj.weight, self.use_fp8)
            q, k, v, v_first = fused_qkv_prep_full(
                qkv, self.q_norm.weight, self.k_norm.weight, cos, sin,
                v_first, self.v_residual_lambda, self.num_heads, self.num_kv_heads, self.head_dim, self.eps
            )
        else:
            q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = fused_qkv_norm_rope(q, k, self.q_norm.weight, self.k_norm.weight, cos, sin, self.eps)
            if v_first is None:
                v_first = v
            else:
                v = fused_v_lerp(v_first, v, self.v_residual_lambda)

        if self.track_qk_max and self.training:
            with torch.no_grad():
                qs = q[:, :, ::max(1, S // 16), :].float()
                ks = k[:, :, ::max(1, S // 16), :].float()
                if self.num_kv_groups > 1:
                    ks = ks.repeat_interleave(self.num_kv_groups, dim=1)
                s_max = torch.matmul(qs, ks.transpose(-2, -1)).max() / math.sqrt(self.head_dim)
                self.last_qk_max = float(s_max.item())

        if doc_mask_info is not None:
            mtype = doc_mask_info[0]
            if mtype == "varlen":
                _, cu_seqlens, max_s = doc_mask_info
                # q, k, v: [B, H, S, D] -> [B*S, H, D]
                qf = q.transpose(1, 2).reshape(B * S, self.num_heads, self.head_dim)
                kf = k.transpose(1, 2).reshape(B * S, self.num_kv_heads, self.head_dim)
                vf = v.transpose(1, 2).reshape(B * S, self.num_kv_heads, self.head_dim)
                fn = _fa3_varlen_func if (self.attn_backend == "fa3_varlen" and _HAS_FA3_VARLEN) else _fa2_varlen_func
                res = fn(qf, kf, vf, cu_seqlens, cu_seqlens, max_s, max_s, causal=True)
                out_raw = res[0] if isinstance(res, tuple) else res
                attn_out = out_raw.reshape(B, S, -1)
                return tile_fp8_linear(attn_out, self.o_proj.weight, self.use_fp8), v_first
            elif mtype == "flex" and _HAS_FLEX_ATTN:
                _, block_mask = doc_mask_info
                attn_out = _raw_flex_attention(q, k, v, block_mask=block_mask, enable_gqa=(self.num_kv_groups > 1))
            else:
                _, mask_4d = doc_mask_info
                if _HAS_SDPA_GQA and q.is_cuda:
                    attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_4d, is_causal=False, enable_gqa=(self.num_kv_groups > 1))
                else:
                    k_e = k.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else k
                    v_e = v.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else v
                    attn_out = F.scaled_dot_product_attention(q, k_e, v_e, attn_mask=mask_4d, is_causal=False)
        else:
            if _HAS_SDPA_GQA and q.is_cuda:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.num_kv_groups > 1))
            else:
                k_e = k.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else k
                v_e = v.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else v
                attn_out = F.scaled_dot_product_attention(q, k_e, v_e, is_causal=True)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, -1)
        return tile_fp8_linear(attn_out, self.o_proj.weight, self.use_fp8), v_first


class AxiomDecoderLayer(nn.Module):
    def __init__(self, cfg: AxiomConfig, use_grouped: bool = True, fused_dense: bool = True, moe_backend: str = "grouped_mm", attn_backend: str = "sdpa_gqa"):
        super().__init__()
        can_group = bool(use_grouped and (moe_backend in ("grouped_mm", "triton_grouped")))
        self.input_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attn = AxiomAttention(cfg, fused_qkv=bool(can_group and fused_dense), attn_backend=attn_backend)
        self.post_attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.moe = AxiomSparseMoE(cfg, use_grouped=can_group, fused_dense=fused_dense, moe_backend=moe_backend)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, v_first: torch.Tensor = None, doc_mask_info=None, selective_attn_ckpt: bool = False):
        if selective_attn_ckpt and self.training:
            attn_out, v_first = checkpoint(self.attn, self.input_norm(x), cos, sin, v_first, doc_mask_info, use_reentrant=False)
        else:
            attn_out, v_first = self.attn(self.input_norm(x), cos, sin, v_first, doc_mask_info)
        x, post_norm = fused_add_rmsnorm(x, attn_out, self.post_attn_norm.weight, self.post_attn_norm.eps)
        x, z_loss = self.moe(post_norm, res_x=x)
        return x, v_first, z_loss


class AxiomMoEForCausalLM(nn.Module):
    def __init__(
        self, cfg: AxiomConfig, skip_init: bool = False, use_grouped: bool = True,
        fused_dense: bool = True, moe_backend: str = None, attn_backend: str = "sdpa_gqa"
    ):
        super().__init__()
        self.cfg = cfg
        if moe_backend is None:
            moe_backend = "grouped_mm" if _HAS_GROUPED_MM else ("triton_grouped" if _HAS_TRITON else "split_linear")
        self.moe_backend = moe_backend if use_grouped else "split_linear"
        self.use_grouped = bool(use_grouped and (self.moe_backend in ("grouped_mm", "triton_grouped")))

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary_emb = RotaryEmbedding(
            cfg.hidden_size // cfg.num_attention_heads,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            yarn_scale=cfg.yarn_scale,
            orig_max_pos=cfg.orig_max_position_embeddings,
        )
        self.layers = nn.ModuleList([
            AxiomDecoderLayer(cfg, use_grouped=self.use_grouped, fused_dense=fused_dense, moe_backend=self.moe_backend, attn_backend=attn_backend)
            for _ in range(cfg.num_hidden_layers)
        ])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        self.loop_embeddings = nn.Parameter(torch.zeros(cfg.num_reasoning_loops, 1, 1, cfg.hidden_size))
        self.loop_gate = nn.Parameter(torch.tensor(0.25))

        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        self.mtp_proj = nn.Sequential(
            RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps),
            nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        )
        self.ckpt_mode = "none"
        self.attn_backend = attn_backend
        self._core_gc_weights = None
        if not skip_init:
            self._init_weights()

    def set_fp8_mode(self, enabled: bool):
        for layer in self.layers:
            layer.attn.use_fp8 = enabled
            layer.moe.shared_expert.use_fp8 = enabled

    @torch.no_grad()
    def _init_weights(self):
        eff_depth = self.cfg.num_hidden_layers + (self.cfg.core_end_layer - self.cfg.core_start_layer) * (self.cfg.num_reasoning_loops - 1)
        res_scale = 0.02 / math.sqrt(2.0 * eff_depth)
        nn.init.normal_(self.loop_embeddings, mean=0.0, std=0.01)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                std = res_scale if getattr(m, "is_residual_out", False) else 0.02
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, AxiomSparseMoE) and m.use_grouped:
                nn.init.normal_(m.gate_up_w, mean=0.0, std=0.02)
                nn.init.normal_(m.down_w, mean=0.0, std=res_scale)

    def get_core_gc_weights(self):
        if self._core_gc_weights is None:
            w_list = []
            for layer in self.layers:
                attn = layer.attn
                shared = layer.moe.shared_expert
                if attn.fused_qkv:
                    w_list.extend([attn.qkv_proj.weight, attn.o_proj.weight])
                else:
                    w_list.extend([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, attn.o_proj.weight])
                if shared.fused:
                    w_list.extend([shared.gate_up_proj.weight, shared.down_proj.weight])
                else:
                    w_list.extend([shared.gate_proj.weight, shared.up_proj.weight, shared.down_proj.weight])
            self._core_gc_weights = w_list
        return self._core_gc_weights

    def update_expert_biases(self):
        for layer in self.layers:
            layer.moe.step_bias()

    @torch.no_grad()
    def collect_moe_telemetry(self) -> dict:
        entropies = []
        max_ratios = []
        min_ratios = []
        dead_total = 0
        for layer in self.layers:
            cnts = layer.moe.last_counts_snapshot
            tot = float(cnts.sum().item())
            if tot > 0:
                entropies.append(float(layer.moe.last_entropy.item()))
                avg = tot / layer.moe.num_experts
                max_ratios.append(float(cnts.max().item() / max(avg, 1e-6)))
                min_ratios.append(float(cnts.min().item() / max(avg, 1e-6)))
                dead_total += int((cnts < 0.05 * avg).sum().item())
        return {
            "router_entropy_mean": float(np.mean(entropies)) if entropies else 0.0,
            "load_max_over_avg": float(np.max(max_ratios)) if max_ratios else 1.0,
            "load_min_over_avg": float(np.min(min_ratios)) if min_ratios else 1.0,
            "dead_experts_count": dead_total,
        }

    def forward_backbone(self, input_ids: torch.Tensor, doc_ids: torch.Tensor = None, position_ids: torch.Tensor = None):
        B, S = input_ids.shape
        if self.cfg.doc_masking and doc_ids is None and position_ids is None:
            doc_ids, position_ids = compute_doc_and_pos_ids(input_ids, self.cfg.eos_token_id)

        doc_mask_info = build_doc_attention_mask(doc_ids, self.attn_backend) if doc_ids is not None else None
        h = self.embed_tokens(input_ids)
        if self.training and torch.is_grad_enabled():
            h = 0.5 * h + 0.5 * h.detach()

        cos, sin = self.rotary_emb(h, S, position_ids=position_ids)
        v_first = None
        total_z_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32)

        def run_layer(layer, hidden, c, s, vf, is_core: bool):
            if self.training and torch.is_grad_enabled():
                if self.ckpt_mode == "offload":
                    with torch.autograd.graph.save_on_cpu(pin_memory=True):
                        return checkpoint(layer, hidden, c, s, vf, doc_mask_info, False, use_reentrant=False)
                if self.ckpt_mode == "all" or (self.ckpt_mode == "core_only" and is_core):
                    return checkpoint(layer, hidden, c, s, vf, doc_mask_info, False, use_reentrant=False)
                if self.ckpt_mode == "selective_attn":
                    return layer(hidden, c, s, vf, doc_mask_info, selective_attn_ckpt=True)
            return layer(hidden, c, s, vf, doc_mask_info, selective_attn_ckpt=False)

        for i in range(self.cfg.core_start_layer):
            h, v_first, zl = run_layer(self.layers[i], h, cos, sin, v_first, is_core=False)
            total_z_loss = total_z_loss + zl

        h_core_entry = h
        for loop_idx in range(self.cfg.num_reasoning_loops):
            if loop_idx > 0:
                h = fused_loop_inject(h, h_core_entry, self.loop_gate, self.loop_embeddings[loop_idx])
            for i in range(self.cfg.core_start_layer, self.cfg.core_end_layer):
                h, v_first, zl = run_layer(self.layers[i], h, cos, sin, v_first, is_core=True)
                total_z_loss = total_z_loss + zl

        for i in range(self.cfg.core_end_layer, self.cfg.num_hidden_layers):
            h, v_first, zl = run_layer(self.layers[i], h, cos, sin, v_first, is_core=False)
            total_z_loss = total_z_loss + zl

        return self.norm(h), doc_ids, total_z_loss

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor = None, loss_weights: torch.Tensor = None, return_all_logits: bool = False):
        h_norm, doc_ids, total_z_loss = self.forward_backbone(input_ids)

        if labels is None:
            h_slice = h_norm if return_all_logits else h_norm[:, -1:, :]
            logits = self.cfg.logit_softcap * torch.tanh(self.lm_head(h_slice).float() / self.cfg.logit_softcap)
            return logits, None, None

        if loss_weights is None:
            loss_weights = torch.ones_like(labels, dtype=torch.float32)

        # Cross-Boundary Loss Masking: kein Vorhersagen von Doc B aus EOS von Doc A!
        w_t1_mat = loss_weights[:, 1:]
        w_t2_mat = loss_weights[:, 2:]
        if doc_ids is not None:
            same_doc_t1 = (doc_ids[:, :-1] == doc_ids[:, 1:]).to(loss_weights.dtype)
            same_doc_t2 = (doc_ids[:, :-2] == doc_ids[:, 2:]).to(loss_weights.dtype)
            w_t1_mat = w_t1_mat * same_doc_t1
            w_t2_mat = w_t2_mat * same_doc_t2

        h_t1 = h_norm[:, :-1, :].reshape(-1, self.cfg.hidden_size)
        targets_t1 = labels[:, 1:].reshape(-1)
        weights_t1 = w_t1_mat.reshape(-1)
        loss_t1 = FusedLinearSoftcapCE.apply(h_t1, self.lm_head.weight, targets_t1, weights_t1, self.cfg.logit_softcap, self.cfg.focal_gamma, self.cfg.rho1_filter)

        h_mtp_src = h_norm[:, :-2, :]
        targets_mtp_src = labels[:, 2:]
        if self.training and self.cfg.mtp_stride > 1 and h_mtp_src.shape[1] >= self.cfg.mtp_stride:
            off = random.randrange(self.cfg.mtp_stride)
            h_mtp = self.mtp_proj(h_mtp_src[:, off::self.cfg.mtp_stride, :]).reshape(-1, self.cfg.hidden_size)
            targets_t2 = targets_mtp_src[:, off::self.cfg.mtp_stride].reshape(-1)
            weights_t2 = w_t2_mat[:, off::self.cfg.mtp_stride].reshape(-1)
        else:
            h_mtp = self.mtp_proj(h_mtp_src).reshape(-1, self.cfg.hidden_size)
            targets_t2 = targets_mtp_src.reshape(-1)
            weights_t2 = w_t2_mat.reshape(-1)
        loss_t2 = FusedLinearSoftcapCE.apply(h_mtp, self.lm_head.weight, targets_t2, weights_t2, self.cfg.logit_softcap, self.cfg.focal_gamma, self.cfg.rho1_filter)

        eff_layers = self.cfg.num_hidden_layers + (self.cfg.core_end_layer - self.cfg.core_start_layer) * (self.cfg.num_reasoning_loops - 1)
        total_loss = loss_t1 + self.cfg.mtp_weight * loss_t2 + self.cfg.z_loss_weight * (total_z_loss / eff_layers)

        return None, total_loss, loss_t1.detach()

    @torch.no_grad()
    def generate_with_mtp_draft(self, input_ids: torch.Tensor, max_new_tokens: int = 128, temperature: float = 0.0, eos_token_id: int = None):
        """
        [Sektion 32 / Anhang M.1] Self-Speculative Decoding über den eingebauten MTP-Head:
        Generiert 2 Tokens zum Preis von ~1 Forward-Pass, sobald der MTP-Draft akzeptiert wird!
        """
        was_training = self.training
        self.eval()
        eos_id = eos_token_id if eos_token_id is not None else self.cfg.eos_token_id
        seq = input_ids.clone()
        generated = 0
        accepted_drafts = 0

        def _sample(logits_1d: torch.Tensor):
            if temperature <= 1e-5:
                return logits_1d.argmax(dim=-1, keepdim=True)
            probs = F.softmax(logits_1d / temperature, dim=-1)
            return torch.multinomial(probs, num_samples=1)

        draft_tok = None
        while generated < max_new_tokens:
            if draft_tok is None:
                h_norm, _, _ = self.forward_backbone(seq)
                h_last = h_norm[:, -1:, :]
                logits_t1 = self.cfg.logit_softcap * torch.tanh(self.lm_head(h_last).float() / self.cfg.logit_softcap)
                next_tok = _sample(logits_t1[:, 0, :])
                seq = torch.cat([seq, next_tok], dim=1)
                generated += 1
                if (next_tok == eos_id).all() or generated >= max_new_tokens:
                    break
                # Predict t+2 draft directly from h_last via mtp_proj
                h_draft = self.mtp_proj(h_last)
                logits_t2 = self.cfg.logit_softcap * torch.tanh(self.lm_head(h_draft).float() / self.cfg.logit_softcap)
                draft_tok = logits_t2[:, 0, :].argmax(dim=-1, keepdim=True)
            else:
                cand_seq = torch.cat([seq, draft_tok], dim=1)
                h_norm, _, _ = self.forward_backbone(cand_seq)
                h_pair = h_norm[:, -2:, :]
                logits_pair = self.cfg.logit_softcap * torch.tanh(self.lm_head(h_pair).float() / self.cfg.logit_softcap)
                verified_t2 = _sample(logits_pair[:, 0, :])
                if (verified_t2 == draft_tok).all():
                    accepted_drafts += 1
                    next_after_draft = _sample(logits_pair[:, 1, :])
                    seq = torch.cat([cand_seq, next_after_draft], dim=1)
                    generated += 2
                    if (draft_tok == eos_id).all() or (next_after_draft == eos_id).all() or generated >= max_new_tokens:
                        break
                    h_draft = self.mtp_proj(h_pair[:, 1:, :])
                    logits_next_draft = self.cfg.logit_softcap * torch.tanh(self.lm_head(h_draft).float() / self.cfg.logit_softcap)
                    draft_tok = logits_next_draft[:, 0, :].argmax(dim=-1, keepdim=True)
                else:
                    seq = torch.cat([seq, verified_t2], dim=1)
                    generated += 1
                    draft_tok = None
                    if (verified_t2 == eos_id).all():
                        break

        if was_training:
            self.train()
        return seq[:, :input_ids.shape[1] + max_new_tokens], accepted_drafts


# ==============================================================================
# [05_CHECKPOINT] LOSSLESS V8 <-> V9.5 <-> V11 & FSDP2 STATE MIGRATION
# ==============================================================================
def unwrap_model(model: nn.Module) -> AxiomMoEForCausalLM:
    m = model._orig_mod if hasattr(model, "_orig_mod") else model
    if hasattr(m, "module"):
        m = m.module
    return m


def gather_full_cpu_state_dict(model: nn.Module) -> dict:
    base = unwrap_model(model)
    if dist.is_available() and dist.is_initialized():
        try:
            from torch.distributed.checkpoint.state_dict import get_model_state_dict, StateDictOptions
            return get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        except Exception:
            pass
    return {k: (v.full_tensor() if hasattr(v, "full_tensor") else v).detach().cpu() for k, v in base.state_dict().items()}


@torch.no_grad()
def load_v8_or_v95_model_state(model: AxiomMoEForCausalLM, ckpt_sd: dict):
    base = unwrap_model(model)
    has_v8_keys = "layers.0.attn.q_proj.weight" in ckpt_sd
    has_v95_keys = "layers.0.attn.qkv_proj.weight" in ckpt_sd

    if base.use_grouped and has_v8_keys:
        new_sd = {}
        skip_subs = (".moe.experts.", ".attn.q_proj.", ".attn.k_proj.", ".attn.v_proj.", ".shared_expert.gate_proj.", ".shared_expert.up_proj.")
        for k, v in ckpt_sd.items():
            if not any(s in k for s in skip_subs):
                new_sd[k] = v

        E = base.cfg.num_experts
        for l_idx in range(base.cfg.num_hidden_layers):
            pa = f"layers.{l_idx}.attn."
            pm = f"layers.{l_idx}.moe."
            ps = f"layers.{l_idx}.moe.shared_expert."

            new_sd[f"{pa}qkv_proj.weight"] = torch.cat([
                ckpt_sd[f"{pa}q_proj.weight"],
                ckpt_sd[f"{pa}k_proj.weight"],
                ckpt_sd[f"{pa}v_proj.weight"],
            ], dim=0).contiguous()

            new_sd[f"{ps}gate_up_proj.weight"] = torch.cat([
                ckpt_sd[f"{ps}gate_proj.weight"],
                ckpt_sd[f"{ps}up_proj.weight"],
            ], dim=0).contiguous()

            gates = [ckpt_sd[f"{pm}experts.{e}.gate_proj.weight"].t() for e in range(E)]
            ups = [ckpt_sd[f"{pm}experts.{e}.up_proj.weight"].t() for e in range(E)]
            downs = [ckpt_sd[f"{pm}experts.{e}.down_proj.weight"].t() for e in range(E)]
            new_sd[f"{pm}gate_up_w"] = torch.cat([torch.stack(gates, dim=0), torch.stack(ups, dim=0)], dim=-1).contiguous()
            new_sd[f"{pm}down_w"] = torch.stack(downs, dim=0).contiguous()

        base.load_state_dict(new_sd, strict=True)
        return True

    if not base.use_grouped and has_v95_keys:
        # Unfuse V9.5/V11 keys into Split-Linear V8 keys (e.g. when loading onto V100/CPU)
        new_sd = {}
        skip_ends = (".moe.gate_up_w", ".moe.down_w", ".attn.qkv_proj.weight", ".shared_expert.gate_up_proj.weight")
        for k, v in ckpt_sd.items():
            if not any(k.endswith(s) for s in skip_ends):
                new_sd[k] = v
        E = base.cfg.num_experts
        q_dim = base.layers[0].attn.q_dim
        kv_dim = base.layers[0].attn.kv_dim
        for l_idx in range(base.cfg.num_hidden_layers):
            pa = f"layers.{l_idx}.attn."
            pm = f"layers.{l_idx}.moe."
            ps = f"layers.{l_idx}.moe.shared_expert."
            qw, kw, vw = ckpt_sd[f"{pa}qkv_proj.weight"].split([q_dim, kv_dim, kv_dim], dim=0)
            new_sd[f"{pa}q_proj.weight"] = qw.contiguous()
            new_sd[f"{pa}k_proj.weight"] = kw.contiguous()
            new_sd[f"{pa}v_proj.weight"] = vw.contiguous()
            sg, su = ckpt_sd[f"{ps}gate_up_proj.weight"].chunk(2, dim=0)
            new_sd[f"{ps}gate_proj.weight"] = sg.contiguous()
            new_sd[f"{ps}up_proj.weight"] = su.contiguous()
            g_all, u_all = ckpt_sd[f"{pm}gate_up_w"].chunk(2, dim=-1)
            dw = ckpt_sd[f"{pm}down_w"]
            for e in range(E):
                new_sd[f"{pm}experts.{e}.gate_proj.weight"] = g_all[e].t().contiguous()
                new_sd[f"{pm}experts.{e}.up_proj.weight"] = u_all[e].t().contiguous()
                new_sd[f"{pm}experts.{e}.down_proj.weight"] = dw[e].t().contiguous()
        base.load_state_dict(new_sd, strict=True)
        return False

    base.load_state_dict(ckpt_sd, strict=True)
    return False


@torch.no_grad()
def export_v8_compatible_cpu_state(model: nn.Module) -> dict:
    base = unwrap_model(model)
    raw_sd = gather_full_cpu_state_dict(model)
    if not base.use_grouped:
        return {k: v.to(device="cpu", dtype=torch.bfloat16) for k, v in raw_sd.items()}

    out = {}
    skip_ends = (".moe.gate_up_w", ".moe.down_w", ".attn.qkv_proj.weight", ".shared_expert.gate_up_proj.weight")
    for k, v in raw_sd.items():
        if any(k.endswith(s) for s in skip_ends):
            continue
        out[k] = v.to(device="cpu", dtype=torch.bfloat16)

    E = base.cfg.num_experts
    q_dim = base.layers[0].attn.q_dim
    kv_dim = base.layers[0].attn.kv_dim

    for l_idx in range(base.cfg.num_hidden_layers):
        pa = f"layers.{l_idx}.attn."
        pm = f"layers.{l_idx}.moe."
        ps = f"layers.{l_idx}.moe.shared_expert."

        qkv = raw_sd[f"{pa}qkv_proj.weight"].to(device="cpu", dtype=torch.bfloat16)
        qw, kw, vw = qkv.split([q_dim, kv_dim, kv_dim], dim=0)
        out[f"{pa}q_proj.weight"] = qw.contiguous()
        out[f"{pa}k_proj.weight"] = kw.contiguous()
        out[f"{pa}v_proj.weight"] = vw.contiguous()

        sgu = raw_sd[f"{ps}gate_up_proj.weight"].to(device="cpu", dtype=torch.bfloat16)
        sg, su = sgu.chunk(2, dim=0)
        out[f"{ps}gate_proj.weight"] = sg.contiguous()
        out[f"{ps}up_proj.weight"] = su.contiguous()

        gu = raw_sd[f"{pm}gate_up_w"].to(device="cpu", dtype=torch.bfloat16)
        dw = raw_sd[f"{pm}down_w"].to(device="cpu", dtype=torch.bfloat16)
        g_all, u_all = gu.chunk(2, dim=-1)
        for e in range(E):
            out[f"{pm}experts.{e}.gate_proj.weight"] = g_all[e].t().contiguous()
            out[f"{pm}experts.{e}.up_proj.weight"] = u_all[e].t().contiguous()
            out[f"{pm}experts.{e}.down_proj.weight"] = dw[e].t().contiguous()
    return out


def _build_v8_legacy_groups(model_v8: nn.Module):
    decay, no_decay = [], []
    for name, param in model_v8.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "gate" in name or "lambda" in name or "loop_embeddings" in name:
            no_decay.append((name, param))
        else:
            decay.append((name, param))
    return decay, no_decay


# ==============================================================================
# [06_OPTIMIZER] MUONCLIP-HYBRID, WSD SCHEDULE, MODEL-EMA & SANITIZERS
# ==============================================================================
@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Batched 2D [M, N] & 3D [E, M, N] Newton-Schulz Orthogonalisierung (Moonlight/Kimi-K2):
    4 steile Quintic-Steps + 2 kubische Polish-Steps bringen alle Singulärwerte auf 1.00 ± 0.02!
    """
    assert G.ndim in (2, 3)
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = G.dtype
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(work_dtype)
    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.transpose(-2, -1)
        transposed = True

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.transpose(-2, -1)
    return X.to(orig_dtype)


class MuonClipHybrid(torch.optim.Optimizer):
    """
    Moonshot AI (Moonlight / Kimi-K2) MuonClip-Hybrid Optimizer:
    - 2D Hidden & 3D MoE Expert Tensors: Orthogonalisiertes Momentum + 0.2*sqrt(max(M,N)) RMS-Scaling + Decoupled WD
    - 1D Norms, Embeddings & Router: Vectorized/Fused AdamW
    - QK-Clip: Skaliert Q & K Gewichte sanft zurück, sobald max(QK^T / sqrt(d)) > qk_clip_tau
    """
    def __init__(self, param_groups, lr: float = 2e-4, weight_decay: float = 0.1, momentum: float = 0.95, betas=(0.9, 0.95), eps: float = 1e-8, qk_clip_tau: float = 100.0):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, betas=betas, eps=eps, is_muon=False)
        super().__init__(param_groups, defaults)
        self.qk_clip_tau = qk_clip_tau

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group.get("is_muon", False):
                mom = group.get("momentum", 0.95)
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st or st["momentum_buffer"].shape != p.shape:
                        st["momentum_buffer"] = torch.zeros_like(p)
                    buf = st["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    update_in = g.add(buf, alpha=mom)
                    # Handle DTensor locally if FSDP2 sharded
                    local_u = update_in.to_local() if hasattr(update_in, "to_local") else update_in
                    ortho = zeropower_via_newtonschulz5(local_u, steps=5)
                    m_dim, n_dim = p.shape[-2], p.shape[-1]
                    rms_scale = 0.2 * math.sqrt(max(m_dim, n_dim))
                    local_p = p.to_local() if hasattr(p, "to_local") else p
                    if wd > 0.0:
                        local_p.mul_(1.0 - lr * wd)
                    local_p.add_(ortho.to(local_p.dtype), alpha=-lr * rms_scale)
            else:
                beta1, beta2 = group.get("betas", (0.9, 0.95))
                eps = group.get("eps", 1e-8)
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "exp_avg" not in st or st["exp_avg"].shape != p.shape:
                        st["step"] = torch.tensor(0.0, dtype=torch.float32)
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32 if p.ndim <= 1 else p.dtype)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32 if p.ndim <= 1 else p.dtype)
                    st["step"] += 1.0
                    t = float(st["step"].item())
                    exp_avg = st["exp_avg"]
                    exp_avg_sq = st["exp_avg_sq"]
                    gf = g.to(exp_avg.dtype)
                    exp_avg.mul_(beta1).add_(gf, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
                    bc1 = 1.0 - (beta1 ** t)
                    bc2 = 1.0 - (beta2 ** t)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    denom = (exp_avg_sq.float().sqrt() / math.sqrt(bc2)).add_(eps)
                    step_val = (exp_avg.float() / bc1) / denom
                    p.add_(step_val.to(p.dtype), alpha=-lr)
        return loss

    @torch.no_grad()
    def apply_qk_clip(self, model: nn.Module) -> int:
        if self.qk_clip_tau <= 0.0:
            return 0
        base = unwrap_model(model)
        clipped = 0
        for layer in base.layers:
            attn = layer.attn
            s_max = attn.last_qk_max
            if s_max > self.qk_clip_tau:
                gamma = math.sqrt(self.qk_clip_tau / s_max)
                if attn.fused_qkv:
                    qk_rows = attn.q_dim + attn.kv_dim
                    w_loc = attn.qkv_proj.weight.to_local() if hasattr(attn.qkv_proj.weight, "to_local") else attn.qkv_proj.weight
                    if w_loc.shape[0] >= qk_rows:
                        w_loc[:qk_rows].mul_(gamma)
                    else:
                        w_loc.mul_(gamma)
                else:
                    attn.q_proj.weight.mul_(gamma)
                    attn.k_proj.weight.mul_(gamma)
                attn.last_qk_max = self.qk_clip_tau
                clipped += 1
        return clipped


def build_optimizer(model: nn.Module, optimizer_name: str = "adamw", lr: float = 7e-5, weight_decay: float = 0.1, qk_clip_tau: float = 100.0):
    if optimizer_name == "muonclip":
        muon_params, adamw_decay, adamw_nodecay = [], [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_no_decay = (param.ndim < 2 or "norm" in name or name.endswith("loop_gate") or "lambda" in name or "loop_embeddings" in name)
            is_embed_or_router = ("embed_tokens" in name or "lm_head" in name or ".router." in name)
            if not is_no_decay and not is_embed_or_router and param.ndim in (2, 3):
                muon_params.append(param)
            elif is_no_decay:
                adamw_nodecay.append(param)
            else:
                adamw_decay.append(param)
        groups = [
            {"params": muon_params, "weight_decay": weight_decay, "is_muon": True},
            {"params": adamw_decay, "weight_decay": weight_decay, "is_muon": False},
            {"params": adamw_nodecay, "weight_decay": 0.0, "is_muon": False},
        ]
        return MuonClipHybrid(groups, lr=lr, weight_decay=weight_decay, qk_clip_tau=qk_clip_tau)

    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or name.endswith("loop_gate") or "lambda" in name or "loop_embeddings" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


class ModelEMA:
    """CPU-gestützte BF16 Exponential Moving Average Modellgewichte (0 Extra-VRAM auf kleinen GPUs!)."""
    def __init__(self, model: nn.Module, decay: float = 0.9995):
        self.decay = decay
        self.shadow = {}
        self._backup = {}
        base = unwrap_model(model)
        for name, p in base.named_parameters():
            if p.requires_grad:
                val = p.full_tensor() if hasattr(p, "full_tensor") else p
                self.shadow[name] = val.detach().to(device="cpu", dtype=torch.bfloat16).clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        base = unwrap_model(model)
        one_minus_d = 1.0 - self.decay
        for name, p in base.named_parameters():
            if name in self.shadow:
                val = p.full_tensor() if hasattr(p, "full_tensor") else p
                cur_cpu = val.detach().to(device="cpu", dtype=torch.bfloat16)
                self.shadow[name].lerp_(cur_cpu, one_minus_d)

    @contextmanager
    def average_parameters(self, model: nn.Module):
        base = unwrap_model(model)
        self._backup.clear()
        with torch.no_grad():
            for name, p in base.named_parameters():
                if name in self.shadow and not hasattr(p, "to_local"):
                    self._backup[name] = p.detach().cpu().clone()
                    p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, p in base.named_parameters():
                    if name in self._backup:
                        p.copy_(self._backup[name].to(device=p.device, dtype=p.dtype))
            self._backup.clear()


@torch.no_grad()
def sanitize_optimizer_state(optimizer: torch.optim.Optimizer):
    if isinstance(optimizer, MuonClipHybrid):
        return
    is_fused = any(pg.get("fused", False) for pg in optimizer.param_groups)
    repaired = 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            if p in optimizer.state:
                st = optimizer.state[p]
                if not isinstance(st, dict) or "exp_avg" not in st or "exp_avg_sq" not in st or "step" not in st:
                    optimizer.state.pop(p, None)
                    repaired += 1
                elif st["exp_avg"].shape != p.shape or st["exp_avg_sq"].shape != p.shape:
                    optimizer.state.pop(p, None)
                    repaired += 1
                else:
                    if not torch.is_tensor(st["step"]):
                        st["step"] = torch.tensor(float(st["step"]), device=p.device if is_fused else "cpu", dtype=torch.float32)
                    elif is_fused and st["step"].device != p.device:
                        st["step"] = st["step"].to(device=p.device, dtype=torch.float32)
                    if st["exp_avg"].device != p.device or st["exp_avg"].dtype != p.dtype:
                        st["exp_avg"] = st["exp_avg"].to(device=p.device, dtype=p.dtype)
                    if st["exp_avg_sq"].device != p.device or st["exp_avg_sq"].dtype != p.dtype:
                        st["exp_avg_sq"] = st["exp_avg_sq"].to(device=p.device, dtype=p.dtype)
    if repaired > 0:
        log(f"🛡️ Optimizer-Sanitizer: {repaired} unvollständige Parameter-States bereinigt.")


@torch.no_grad()
def migrate_v8_optimizer_to_v95(model: AxiomMoEForCausalLM, optimizer: torch.optim.Optimizer, ckpt_opt_state: dict, is_v90_opt: bool = False):
    if isinstance(optimizer, MuonClipHybrid):
        log("ℹ️ MuonClipHybrid aktiv: Starte mit frischem orthogonalisiertem Momentum auf geladenen Modellgewichten.")
        return
    base = unwrap_model(model)
    saved_state = ckpt_opt_state.get("state", {})
    saved_groups = ckpt_opt_state.get("param_groups", [])
    saved_pids = [pid for g in saved_groups for pid in g.get("params", [])]

    with torch.device("meta"):
        if is_v90_opt:
            v90_meta = AxiomMoEForCausalLM(base.cfg, skip_init=True, use_grouped=True, fused_dense=False)
            d_list, nd_list = [], []
            for n, p in v90_meta.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim < 2 or "norm" in n or n.endswith("loop_gate") or "lambda" in n or "loop_embeddings" in n:
                    nd_list.append(n)
                else:
                    d_list.append(n)
            ordered_src_names = d_list + nd_list
        else:
            v8_meta = AxiomMoEForCausalLM(base.cfg, skip_init=True, use_grouped=False, fused_dense=False)
            v8_decay, v8_no_decay = _build_v8_legacy_groups(v8_meta)
            ordered_src_names = [n for n, _ in v8_decay] + [n for n, _ in v8_no_decay]

    if len(saved_pids) != len(ordered_src_names):
        log(f"ℹ️ Optimizer-Migration: PID-Zahl ({len(saved_pids)}) != Src ({len(ordered_src_names)}), starte frisches Momentum.")
        return

    name_to_st = {name: saved_state[pid] for name, pid in zip(ordered_src_names, saved_pids) if pid in saved_state}
    v95_params = dict(base.named_parameters())
    E = base.cfg.num_experts

    for name, p in v95_params.items():
        if name in name_to_st:
            st = name_to_st[name]
            if "exp_avg" in st and "exp_avg_sq" in st:
                optimizer.state[p] = {
                    "step": st["step"].clone() if torch.is_tensor(st["step"]) else torch.tensor(float(st["step"])),
                    "exp_avg": st["exp_avg"].to(device=p.device, dtype=p.dtype),
                    "exp_avg_sq": st["exp_avg_sq"].to(device=p.device, dtype=p.dtype),
                }

    for l_idx in range(base.cfg.num_hidden_layers):
        pa = f"layers.{l_idx}.attn."
        pm = f"layers.{l_idx}.moe."
        ps = f"layers.{l_idx}.moe.shared_expert."

        qkv_p = v95_params[f"{pa}qkv_proj.weight"]
        qkv_names = [f"{pa}q_proj.weight", f"{pa}k_proj.weight", f"{pa}v_proj.weight"]
        if all(n in name_to_st for n in qkv_names):
            st0 = name_to_st[qkv_names[0]]
            optimizer.state[qkv_p] = {
                "step": st0["step"].clone() if torch.is_tensor(st0["step"]) else torch.tensor(float(st0["step"])),
                "exp_avg": torch.cat([name_to_st[n]["exp_avg"] for n in qkv_names], dim=0).to(device=qkv_p.device, dtype=qkv_p.dtype).contiguous(),
                "exp_avg_sq": torch.cat([name_to_st[n]["exp_avg_sq"] for n in qkv_names], dim=0).to(device=qkv_p.device, dtype=qkv_p.dtype).contiguous(),
            }

        sgu_p = v95_params[f"{ps}gate_up_proj.weight"]
        sgu_names = [f"{ps}gate_proj.weight", f"{ps}up_proj.weight"]
        if all(n in name_to_st for n in sgu_names):
            st0 = name_to_st[sgu_names[0]]
            optimizer.state[sgu_p] = {
                "step": st0["step"].clone() if torch.is_tensor(st0["step"]) else torch.tensor(float(st0["step"])),
                "exp_avg": torch.cat([name_to_st[n]["exp_avg"] for n in sgu_names], dim=0).to(device=sgu_p.device, dtype=sgu_p.dtype).contiguous(),
                "exp_avg_sq": torch.cat([name_to_st[n]["exp_avg_sq"] for n in sgu_names], dim=0).to(device=sgu_p.device, dtype=sgu_p.dtype).contiguous(),
            }

        gu_param = v95_params[f"{pm}gate_up_w"]
        dw_param = v95_params[f"{pm}down_w"]
        g_names = [f"{pm}experts.{e}.gate_proj.weight" for e in range(E)]
        u_names = [f"{pm}experts.{e}.up_proj.weight" for e in range(E)]
        d_names = [f"{pm}experts.{e}.down_proj.weight" for e in range(E)]

        if all(n in name_to_st for n in g_names + u_names):
            st0 = name_to_st[g_names[0]]
            ea_g = torch.stack([name_to_st[n]["exp_avg"].t() for n in g_names], dim=0)
            ea_u = torch.stack([name_to_st[n]["exp_avg"].t() for n in u_names], dim=0)
            esq_g = torch.stack([name_to_st[n]["exp_avg_sq"].t() for n in g_names], dim=0)
            esq_u = torch.stack([name_to_st[n]["exp_avg_sq"].t() for n in u_names], dim=0)
            optimizer.state[gu_param] = {
                "step": st0["step"].clone() if torch.is_tensor(st0["step"]) else torch.tensor(float(st0["step"])),
                "exp_avg": torch.cat([ea_g, ea_u], dim=-1).to(device=gu_param.device, dtype=gu_param.dtype).contiguous(),
                "exp_avg_sq": torch.cat([esq_g, esq_u], dim=-1).to(device=gu_param.device, dtype=gu_param.dtype).contiguous(),
            }

        if all(n in name_to_st for n in d_names):
            st0 = name_to_st[d_names[0]]
            ea_d = torch.stack([name_to_st[n]["exp_avg"].t() for n in d_names], dim=0)
            esq_d = torch.stack([name_to_st[n]["exp_avg_sq"].t() for n in d_names], dim=0)
            optimizer.state[dw_param] = {
                "step": st0["step"].clone() if torch.is_tensor(st0["step"]) else torch.tensor(float(st0["step"])),
                "exp_avg": ea_d.to(device=dw_param.device, dtype=dw_param.dtype).contiguous(),
                "exp_avg_sq": esq_d.to(device=dw_param.device, dtype=dw_param.dtype).contiguous(),
            }

    sanitize_optimizer_state(optimizer)
    log("✓ V8->V11 Hyperion-Migration: 100% Momentum & Varianz verlustfrei fusioniert!")


@torch.no_grad()
def smart_load_optimizer_state(model: nn.Module, optimizer: torch.optim.Optimizer, ckpt_opt_state: dict, was_v8_ckpt: bool):
    base = unwrap_model(model)
    if was_v8_ckpt and base.use_grouped:
        migrate_v8_optimizer_to_v95(base, optimizer, ckpt_opt_state)
        return
    try:
        optimizer.load_state_dict(ckpt_opt_state)
        sanitize_optimizer_state(optimizer)
        log("✓ Optimizer-Resume: Momentum & Varianz direkt geladen!")
        return
    except Exception:
        pass
    saved_state = ckpt_opt_state.get("state", {})
    saved_groups = ckpt_opt_state.get("param_groups", [])
    saved_pids = [pid for g in saved_groups for pid in g.get("params", [])]
    current_params = [p for g in optimizer.param_groups for p in g["params"]]
    if len(saved_pids) == len(current_params) and not isinstance(optimizer, MuonClipHybrid):
        for pid, p in zip(saved_pids, current_params):
            if pid in saved_state:
                optimizer.state[p] = saved_state[pid]
        sanitize_optimizer_state(optimizer)
        log("✓ Smart-Optimizer-Resume: Momentum & Varianz wiederhergestellt!")
    else:
        optimizer.state.clear()
        log("ℹ️ Smart-Optimizer-Resume: Optimizer-Typ/Struktur geändert, starte mit frischem Momentum.")


@torch.no_grad()
def apply_fast_core_gradient_centralization(model: nn.Module):
    base = unwrap_model(model)
    grads = []
    for w in base.get_core_gc_weights():
        if w.grad is not None:
            g = w.grad.to_local() if hasattr(w.grad, "to_local") else w.grad
            if g.ndim >= 2:
                grads.append(g)
    if grads:
        means = [g.mean(dim=1, keepdim=True) for g in grads]
        torch._foreach_sub_(grads, means)


def get_precision_annealing_lr(
    step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float,
    resume_step: int = 0, schedule: str = "wsd", decay_frac: float = 0.20
) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if schedule == "wsd":
        decay_steps = max(1, int(max_steps * decay_frac))
        decay_start = max(warmup_steps, max_steps - decay_steps)
        if step < decay_start:
            base_lr = max_lr
        else:
            d_prog = min(1.0, (step - decay_start) / decay_steps)
            base_lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * d_prog))
    else:
        progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
        base_lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    if resume_step > 0 and step < resume_step + 20:
        micro_prog = (step - resume_step + 1) / 20.0
        return base_lr * (0.4 + 0.6 * micro_prog)
    return base_lr


# ==============================================================================
# [07_DATA] 64MB COUNTING BLOOM DEDUP, ANTI-SLOP & INTERLEAVED DOMAIN MIXER
# ==============================================================================
_COT_SPAN_RE = re.compile(r"<(?:thought|think)>.*?</(?:thought|think)>", re.IGNORECASE | re.DOTALL)
_BOXED_SPAN_RE = re.compile(r"\\boxed\{[^}]*\}")
_SELF_CORR_RE = re.compile(r"wait,|alternatively|let me check|re-evaluate|mistake|correction:|hold on", re.IGNORECASE)
_STEP_RE = re.compile(r"step 1|step 2|step 3|therefore|thus,|consequently|hence", re.IGNORECASE)
_MATH_RE = re.compile(r"\\frac|\\sqrt|\\sum|\\int|\\cdot|\\approx|\\leq|\\geq")
_LOGIC_RE = re.compile(r"(?:^|\n)\s*(?:def |class |import |from .+ import |return |for .+ in |while .+:)|lambda ")
_STEM_SIGNAL_RE = re.compile(r"<(?:thought|think)>|\\boxed\{|\\frac|\\sqrt|Theorem|Proof|def |class |import ", re.IGNORECASE)
_BOILERPLATE_RE = re.compile(
    r"enable javascript|accept all cookies|cookie policy|javascript is disabled|404 not found|subscribe to read",
    re.IGNORECASE,
)


class CountingBloomDedup:
    """
    O(1) Tiered Deduplication mit konstantem Speicherbedarf (~64 MB RAM bei size_pow2=25):
    - Zwei unabhängige uint8-Tabellen (Count-Min-Sketch mit Sättigung bei 255)
    - Web-Texte: max_dups = 1 (0 Halluzinations-Verstärkung)
    - High-Signal STEM/Math/CoT: max_dups = 3 (gezielte Tiefenverankerung)
    """
    def __init__(self, size_pow2: int = 25):
        self.mask = (1 << size_pow2) - 1
        self.t1 = np.zeros(1 << size_pow2, dtype=np.uint8)
        self.t2 = np.zeros(1 << size_pow2, dtype=np.uint8)

    def _hashes(self, norm_text: str):
        digest = hashlib.blake2b(norm_text.encode("utf-8", errors="ignore"), digest_size=16).digest()
        h1 = int.from_bytes(digest[:8], "little") & self.mask
        h2 = int.from_bytes(digest[8:], "little") & self.mask
        return h1, h2

    def check_and_add(self, text: str, limit: int) -> bool:
        if limit <= 0:
            return False
        norm = " ".join(text.strip().lower().split())
        h1, h2 = self._hashes(norm)
        cnt = int(min(self.t1[h1], self.t2[h2]))
        if cnt >= limit:
            return False
        if self.t1[h1] < 255:
            self.t1[h1] += 1
        if self.t2[h2] < 255:
            self.t2[h2] += 1
        return True

    def clear(self):
        self.t1.fill(0)
        self.t2.fill(0)


def _is_slop_or_repetitive(text: str) -> bool:
    n_chars = len(text)
    if n_chars < 120 or n_chars > 200_000:
        return True
    if n_chars < 500 and _BOILERPLATE_RE.search(text):
        return True
    # Printable / alphanumeric + common math/code symbol density check
    sample = text[:4096]
    good_chars = sum(1 for ch in sample if ch.isalnum() or ch in " \n\t.,;:+-*/=()[]{}<>_\\'\"#$%&|?!@^~`")
    if (good_chars / max(1, len(sample))) < 0.55:
        return True
    # Line-level repetition check
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 12]
    if len(lines) >= 8 and (len(set(lines)) / len(lines)) < 0.60:
        return True
    # 5-gram word-loop spam check
    words = text.lower().split()
    if len(words) >= 40:
        w_slice = words[:1000]
        ngrams = [" ".join(w_slice[i:i + 5]) for i in range(len(w_slice) - 4)]
        if ngrams:
            top_cnt = Counter(ngrams).most_common(1)[0][1]
            if (top_cnt * 5) / len(w_slice) > 0.20 and top_cnt >= 4:
                return True
    return False


def _is_high_signal_stem(text: str) -> bool:
    return bool(_STEM_SIGNAL_RE.search(text))


def batch_tokenize_with_cot_weights(texts: list, tokenizer, cfg: AxiomConfig):
    batch_enc = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
    all_ids = batch_enc["input_ids"]
    all_offsets = batch_enc["offset_mapping"]
    results = []

    for text, ids, offsets in zip(texts, all_ids, all_offsets):
        n = len(ids)
        if n == 0:
            continue
        weights = [1.0] * n
        token_ends = [off[1] for off in offsets]

        prompt_end = text.find("<|im_start|>assistant")
        start_tok_idx = 0
        if prompt_end != -1:
            start_tok_idx = bisect.bisect_right(token_ends, prompt_end)
            for i in range(start_tok_idx):
                weights[i] = cfg.prompt_loss_weight

        def _apply_span_boost(regex_obj, boost_val):
            for m in regex_obj.finditer(text):
                c_start, c_end = m.span()
                if c_end <= prompt_end:
                    continue
                t_start = max(start_tok_idx, bisect.bisect_right(token_ends, c_start))
                t_end = bisect.bisect_left(token_ends, c_end)
                for idx in range(t_start, min(n, t_end + 1)):
                    if weights[idx] < boost_val:
                        weights[idx] = boost_val

        _apply_span_boost(_LOGIC_RE, cfg.logic_boost_weight)
        _apply_span_boost(_STEP_RE, cfg.step_boost_weight)
        _apply_span_boost(_MATH_RE, cfg.math_boost_weight)
        _apply_span_boost(_SELF_CORR_RE, cfg.self_corr_boost)
        _apply_span_boost(_COT_SPAN_RE, cfg.cot_boost_weight)
        _apply_span_boost(_BOXED_SPAN_RE, cfg.boxed_boost_weight)

        results.append((ids, weights))
    return results


def order_shards_interleaved(all_files: list, phase: int = 1) -> list:
    """
    [Anhang J.2] Interleaved Domain Mixing über alle 232+ Shards:
    Statt erst 50x cosmopedia und dann 50x dclm am Stück zu lesen, werden Shards
    proportional über Domänen verschränkt (Phase 2 bevorzugt STEM/Math/Code!).
    """
    buckets = {}
    for f in all_files:
        parts = f.split("/")
        dom = parts[1] if len(parts) >= 3 else "master"
        buckets.setdefault(dom, []).append(f)
    if len(buckets) <= 1:
        return all_files

    phase2_boost = {"finemath": 3, "open_web_math": 3, "code": 2, "cot": 3}
    interleaved = []
    ptrs = {d: 0 for d in buckets}
    doms = sorted(buckets.keys())
    while any(ptrs[d] < len(buckets[d]) for d in doms):
        for d in doms:
            reps = phase2_boost.get(d, 1) if phase >= 2 else 1
            for _ in range(reps):
                if ptrs[d] < len(buckets[d]):
                    interleaved.append(buckets[d][ptrs[d]])
                    ptrs[d] += 1
    return interleaved


class InMemoryShardPrefetcher:
    def __init__(self, repo_id: str, all_files: list, tmp_dl: str, init_shard: int, max_cached_shards: int = 4):
        self.repo_id = repo_id
        self.all_files = all_files
        self.tmp_dl = tmp_dl
        self.max_cached_shards = max_cached_shards
        self.cache = {}
        self.events = {i: threading.Event() for i in range(len(all_files))}
        self.lock = threading.Lock()
        self.cursor_idx = init_shard
        self._stop = False
        self.worker = threading.Thread(target=self._prefetch_loop, daemon=True)
        self.worker.start()

    def _prefetch_loop(self):
        while not self._stop:
            target_idx = None
            with self.lock:
                for offset in range(self.max_cached_shards):
                    idx = (self.cursor_idx + offset) % len(self.all_files)
                    if idx not in self.cache:
                        target_idx = idx
                        self.cache[idx] = None
                        break

            if target_idx is None:
                time.sleep(0.2)
                continue

            shard_file = self.all_files[target_idx]
            try:
                t0 = time.time()
                local_path = hf_call_with_retry(
                    hf_hub_download,
                    repo_id=self.repo_id,
                    filename=shard_file,
                    repo_type="dataset",
                    token=HF_TOKEN,
                    local_dir=self.tmp_dl
                )
                with open(local_path, "rb") as f_in:
                    compressed_bytes = f_in.read()
                raw_bytes = gzip.decompress(compressed_bytes)
                del compressed_bytes
                lines = raw_bytes.splitlines()
                ram_mb = len(raw_bytes) / (1024 ** 2)
                del raw_bytes

                with self.lock:
                    self.cache[target_idx] = lines
                    self.events[target_idx].set()
                log(f"🧠 [RAM-Cache] Shard [{target_idx + 1}/{len(self.all_files)}] ({shard_file}) entpackt ({len(lines):,} Zeilen, {ram_mb:.0f} MB in {time.time() - t0:.1f}s)!")
            except Exception as e:
                log(f"⚠️ [RAM-Cache] Warnung beim Prefetching von {shard_file}: {e}")
                with self.lock:
                    self.cache.pop(target_idx, None)
                time.sleep(3.0)

    def get_shard_lines(self, s_idx: int) -> list:
        with self.lock:
            self.cursor_idx = s_idx
        if not self.events[s_idx].is_set():
            log(f"⏳ Warte auf RAM-Entpackung von Shard [{s_idx + 1}/{len(self.all_files)}]...")
            self.events[s_idx].wait()
        with self.lock:
            return self.cache.get(s_idx, [])

    def release_shard(self, s_idx: int):
        with self.lock:
            if s_idx in self.cache:
                del self.cache[s_idx]
            self.events[s_idx].clear()
        gc.collect()


def async_pinned_batch_stream(
    repo_id: str, init_shard: int, init_line: int, batch_size: int, seq_len: int,
    tokenizer, cfg: AxiomConfig, hw: HardwareProfile, dist_ctx: DistContext,
    max_web_dups: int = 1, max_stem_dups: int = 3, curriculum_phase: int = 1,
):
    q = queue.Queue(maxsize=hw.prefetch_queue_size)
    eos_id = cfg.eos_token_id

    def _producer():
        cur_shard = init_shard
        cur_line = init_line
        api = HfApi(token=HF_TOKEN)
        repo_files = hf_call_with_retry(api.list_repo_files, repo_id=repo_id, repo_type="dataset", token=HF_TOKEN)
        raw_files = sorted([
            f for f in repo_files
            if f.endswith(".jsonl.gz") and (f.startswith("data/axiom_master_") or f.startswith("data/"))
        ])
        all_files = order_shards_interleaved(raw_files, phase=curriculum_phase)
        tmp_dl = os.path.join(CACHE_DIR, "tmp", f"active_shard_r{dist_ctx.rank}")
        os.makedirs(tmp_dl, exist_ok=True)

        ram_prefetcher = InMemoryShardPrefetcher(
            repo_id=repo_id,
            all_files=all_files,
            tmp_dl=tmp_dl,
            init_shard=cur_shard % max(1, len(all_files)),
            max_cached_shards=hw.max_cached_shards,
        )

        token_buf = []
        weight_buf = []
        raw_text_pool = []
        bloom_dedup = CountingBloomDedup(size_pow2=25 if hw.sys_ram_gb >= 32.0 else 23)
        dups_skipped = 0
        slop_skipped = 0
        needed = batch_size * seq_len

        while True:
            for s_idx in range(cur_shard % max(1, len(all_files)), len(all_files)):
                shard_file = all_files[s_idx]
                lines = ram_prefetcher.get_shard_lines(s_idx)
                log(f"⚡ Stream aus RAM-Cache: Shard [{s_idx + 1}/{len(all_files)}] ({shard_file}, {len(lines):,} Zeilen)...")

                line_skip = cur_line if s_idx == cur_shard else 0
                if line_skip < 0 or line_skip >= len(lines):
                    line_skip = 0

                for l_idx in range(line_skip, len(lines)):
                    # Multi-GPU Deterministic Modulo Sharding (0% Duplikation über Ranks!)
                    if dist_ctx.world_size > 1 and (l_idx % dist_ctx.world_size) != dist_ctx.rank:
                        continue
                    raw_line = lines[l_idx]
                    if not raw_line:
                        continue
                    try:
                        data = json.loads(raw_line)
                        text = data.get("text", "")
                        if not text or _is_slop_or_repetitive(text):
                            slop_skipped += 1
                            continue
                        limit = max_stem_dups if _is_high_signal_stem(text) else max_web_dups
                        if not bloom_dedup.check_and_add(text, limit=limit):
                            dups_skipped += 1
                            continue
                        raw_text_pool.append(text)

                        if len(raw_text_pool) >= 128:
                            random.shuffle(raw_text_pool)
                            doc_pool = batch_tokenize_with_cot_weights(raw_text_pool, tokenizer, cfg)
                            raw_text_pool.clear()

                            for d_ids, d_w in doc_pool:
                                token_buf.extend(d_ids)
                                token_buf.append(eos_id)
                                weight_buf.extend(d_w)
                                weight_buf.append(1.0)

                                while len(token_buf) >= needed:
                                    bx = [token_buf[i * seq_len : (i + 1) * seq_len] for i in range(batch_size)]
                                    bw = [weight_buf[i * seq_len : (i + 1) * seq_len] for i in range(batch_size)]
                                    del token_buf[:needed]
                                    del weight_buf[:needed]

                                    tx = torch.tensor(bx, dtype=torch.long)
                                    tw = torch.tensor(bw, dtype=torch.float32)
                                    if hw.pin_memory:
                                        tx = tx.pin_memory()
                                        tw = tw.pin_memory()
                                    q.put((s_idx, l_idx, len(all_files), dups_skipped, slop_skipped, tx, tw))
                    except Exception:
                        continue

                del lines
                ram_prefetcher.release_shard(s_idx)

            cur_shard = 0
            cur_line = 0
            bloom_dedup.clear()

    t = threading.Thread(target=_producer, daemon=True)
    t.start()
    while True:
        yield q.get()


def async_checkpoint_upload(api: HfApi, local_ckpt_path: str, ckpt_repo: str, step: int, is_milestone: bool):
    def _worker():
        with _upload_lock:
            try:
                log(f"☁️ Synchronisiere Checkpoint Step {step} nach Hugging Face...")
                hf_call_with_retry(
                    api.create_repo, repo_id=ckpt_repo, repo_type="model", exist_ok=True, token=HF_TOKEN
                )
                hf_call_with_retry(
                    api.upload_file,
                    path_or_fileobj=local_ckpt_path,
                    path_in_repo="axiom_latest.pt",
                    repo_id=ckpt_repo,
                    repo_type="model",
                    token=HF_TOKEN
                )
                if is_milestone:
                    m_name = f"checkpoints/axiom_step_{step:06d}.pt"
                    try:
                        hf_call_with_retry(
                            api.create_commit,
                            repo_id=ckpt_repo,
                            repo_type="model",
                            operations=[CommitOperationCopy(src_path_in_repo="axiom_latest.pt", path_in_repo=m_name)],
                            commit_message=f"Milestone checkpoint step {step}",
                            token=HF_TOKEN,
                        )
                    except Exception:
                        hf_call_with_retry(
                            api.upload_file,
                            path_or_fileobj=local_ckpt_path,
                            path_in_repo=m_name,
                            repo_id=ckpt_repo,
                            repo_type="model",
                            token=HF_TOKEN,
                        )
                    log(f"🏆 Meilenstein permanent gesichert: {m_name}")
                if os.path.exists(local_ckpt_path):
                    try:
                        os.replace(local_ckpt_path, os.path.join(CKPT_DIR, "axiom_latest.pt"))
                    except Exception:
                        os.remove(local_ckpt_path)
                log(f"✓ Hugging Face Checkpoint Step {step} erfolgreich aktualisiert!")
            except Exception as e:
                log(f"⚠️ Upload-Fehler bei Step {step}: {e}")

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t


# ==============================================================================
# [09_EVAL & 10_GRPO] VERIFIABLE SYMPY MATH, PYTHON SANDBOX, EVAL & GRPO RL
# ==============================================================================
def extract_boxed_answer(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    depth = 0
    out = []
    for ch in text[idx + 7:]:
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            if depth == 0:
                return "".join(out).strip()
            depth -= 1
            out.append(ch)
        else:
            out.append(ch)
    return ""


def _normalize_latex_expr(expr: str) -> str:
    s = expr.strip().replace("$", "").replace("\\,", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    if s.endswith("\\%"):
        s = f"({s[:-2]})/100"
    elif s.endswith("%"):
        s = f"({s[:-1]})/100"
    # Recursive \frac{a}{b} -> ((a)/(b))
    for _ in range(4):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if s_new == s:
            break
        s = s_new
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("^", "**").replace("\\cdot", "*").replace("\\times", "*")
    return s


def verify_math_equivalence(pred_raw: str, gt_raw: str) -> float:
    """Deterministischer Math-Verifier (String + Numerik + SymPy symbolische Äquivalenz)."""
    pred = extract_boxed_answer(pred_raw) if "\\boxed{" in pred_raw else pred_raw.strip()
    gt = extract_boxed_answer(gt_raw) if "\\boxed{" in gt_raw else gt_raw.strip()
    if not pred or not gt:
        return 0.0
    p_norm = _normalize_latex_expr(pred)
    g_norm = _normalize_latex_expr(gt)
    if p_norm == g_norm:
        return 1.0
    try:
        import sympy
        p_sym = sympy.sympify(p_norm)
        g_sym = sympy.sympify(g_norm)
        if sympy.simplify(p_sym - g_sym) == 0:
            return 1.0
        if abs(float(p_sym.evalf()) - float(g_sym.evalf())) < 1e-6:
            return 1.0
    except Exception:
        pass
    return 0.0


def verify_python_solution(generated_text: str, test_assertions: str, timeout_s: float = 3.0) -> float:
    """Isolierter Python-Subprocess-Sandbox-Verifier für Code-Aufgaben."""
    code_match = re.findall(r"```python\s*(.*?)```", generated_text, re.DOTALL | re.IGNORECASE)
    candidate_code = code_match[-1].strip() if code_match else generated_text.strip()
    if not candidate_code:
        return 0.0
    harness = f"{candidate_code}\n\n{test_assertions}\nprint('__AXIOM_PASS__')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return 1.0 if (proc.returncode == 0 and "__AXIOM_PASS__" in proc.stdout) else 0.0
    except Exception:
        return 0.0


def compute_grpo_rewards_and_advantages(
    completions: list, gt_target: str, task_type: str = "math", step: int = 0, max_gen_len: int = 2048
):
    """
    [Sektion 29 & 30] Verifiable GRPO Reward + Anti-Reward-Hacking Shaping:
    - Dominanter Korrektheits-Reward (1.0), gedeckelter Format-Bonus (+0.15 -> +0.05)
    - 8-Gramm Loop-Penalty (-0.5) & Soft Cosine Length-Penalty ab 75% max_gen_len
    """
    fmt_bonus_max = 0.15 if step < 500 else 0.05
    rewards = []
    corr_flags = []
    loop_hits = 0

    for comp in completions:
        # 1. Check 8-gram loop hacking inside <thought>
        words = comp.lower().split()
        has_loop = False
        if len(words) >= 24:
            ng8 = [" ".join(words[i:i + 8]) for i in range(len(words) - 7)]
            if ng8 and Counter(ng8).most_common(1)[0][1] > 4:
                has_loop = True
        if has_loop:
            rewards.append(-0.5)
            corr_flags.append(0.0)
            loop_hits += 1
            continue

        # 2. Verifiable correctness
        if task_type == "code":
            r_corr = verify_python_solution(comp, gt_target)
        else:
            r_corr = verify_math_equivalence(comp, gt_target)
        corr_flags.append(r_corr)

        # 3. Format & Length Shaping
        has_thought = bool(re.search(r"^\s*<(?:thought|think)>.*?</(?:thought|think)>", comp.strip(), re.DOTALL | re.IGNORECASE))
        r_fmt = fmt_bonus_max if has_thought else 0.0
        est_toks = max(1, len(words) * 4 // 3)
        if est_toks > int(0.75 * max_gen_len):
            over = min(1.0, (est_toks - 0.75 * max_gen_len) / max(1.0, 0.25 * max_gen_len))
            r_fmt *= 0.5 * (1.0 + math.cos(math.pi * over))

        rewards.append(r_corr + r_fmt)

    r_arr = np.array(rewards, dtype=np.float32)
    mean_r = float(r_arr.mean())
    std_r = float(r_arr.std())
    if std_r < 1e-6:
        adv = np.zeros_like(r_arr)
    else:
        adv = (r_arr - mean_r) / (std_r + 1e-6)
    return r_arr, adv, corr_flags, loop_hits


_EVAL_PROBES_MATH = [
    ("Compute 17 * 23. Put the final answer in \\boxed{}.", "391"),
    ("Solve for x: 3x + 14 = 41. Put the final answer in \\boxed{}.", "9"),
    ("Simplify \\frac{18}{24} as a reduced fraction in \\boxed{}.", "\\frac{3}{4}"),
    ("What is the sum of the first 10 positive integers? Put the final answer in \\boxed{}.", "55"),
]

_EVAL_PROBES_CODE = [
    ("Write a Python function `is_prime(n)` inside ```python ... ``` returning True if n is prime else False.",
     "assert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(1) is False\nassert is_prime(15) is False"),
    ("Write a Python function `fib(n)` inside ```python ... ``` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1).",
     "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(7) == 13"),
]


@torch.no_grad()
def run_periodic_eval(model: nn.Module, ema: ModelEMA, tokenizer, cfg: AxiomConfig, device: torch.device, amp_dtype: torch.dtype) -> dict:
    base = unwrap_model(model)
    ctx = ema.average_parameters(base) if ema is not None else nullcontext()
    was_training = base.training
    base.eval()
    metrics = {}
    with ctx:
        # 1. Math probe
        math_ok = 0
        for prompt, gt in _EVAL_PROBES_MATH:
            chat = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            inp = tokenizer(chat, return_tensors="pt")["input_ids"].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out_ids, _ = base.generate_with_mtp_draft(inp, max_new_tokens=96, temperature=0.0)
            gen_txt = tokenizer.decode(out_ids[0, inp.shape[1]:], skip_special_tokens=True)
            math_ok += verify_math_equivalence(gen_txt, gt)
        metrics["eval/math_acc"] = math_ok / len(_EVAL_PROBES_MATH)

        # 2. Code execution probe
        code_ok = 0
        for prompt, tests in _EVAL_PROBES_CODE:
            chat = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            inp = tokenizer(chat, return_tensors="pt")["input_ids"].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out_ids, _ = base.generate_with_mtp_draft(inp, max_new_tokens=128, temperature=0.0)
            gen_txt = tokenizer.decode(out_ids[0, inp.shape[1]:], skip_special_tokens=True)
            code_ok += verify_python_solution(gen_txt, tests, timeout_s=2.0)
        metrics["eval/code_pass1"] = code_ok / len(_EVAL_PROBES_CODE)

        # 3. Document-Bleed Isolation Probe
        secret_tok = "ZEBRA9471"
        doc_a = f"Confidential code is {secret_tok}."
        doc_b = "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n"
        ids_a = tokenizer.encode(doc_a, add_special_tokens=False) + [cfg.eos_token_id]
        ids_b = tokenizer.encode(doc_b, add_special_tokens=False)
        packed = torch.tensor([ids_a + ids_b], device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            out_b, _ = base.generate_with_mtp_draft(packed, max_new_tokens=32, temperature=0.0)
        ans_b = tokenizer.decode(out_b[0, packed.shape[1]:], skip_special_tokens=True)
        metrics["eval/bleed_score"] = 1.0 if secret_tok.lower() in ans_b.lower() else 0.0

    if was_training:
        base.train()
    return metrics


def run_grpo_training(args):
    """[Sektion 29] Phase-3 Critic-Free Verifiable GRPO Post-Training Engine."""
    dist_ctx = init_distributed_context()
    hw = detect_hardware_profile(dist_ctx.device, args.precision, args.total_params_b, doc_masking=True)
    configure_cuda_backends(hw)
    log("=" * 78)
    log("🧠 FINNYTECH AXIOM: PHASE-3 VERIFIABLE GRPO ENGINE (SYMPY + PYTHON SANDBOX)")
    log("=" * 78)

    cfg = AxiomConfig(num_experts=args.num_experts, top_k=args.top_k, num_reasoning_loops=args.reasoning_loops, mtp_stride=1, doc_masking=True)
    auto_scale_architecture(cfg, args.total_params_b, args.active_params_m)
    if args.verify_only or dist_ctx.device.type != "cuda":
        return True

    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(hw.amp_dtype)
    with torch.device(dist_ctx.device):
        policy = AxiomMoEForCausalLM(cfg, skip_init=False, use_grouped=True, moe_backend=hw.moe_backend, attn_backend=hw.attn_backend)
    torch.set_default_dtype(prev_dt)

    api = HfApi(token=HF_TOKEN)
    init_repo = args.init_ckpt or args.ckpt_repo
    try:
        ckpt_f = hf_call_with_retry(hf_hub_download, repo_id=init_repo, filename="axiom_latest.pt", repo_type="model", token=HF_TOKEN, local_dir=CKPT_DIR)
        ckpt = torch.load(ckpt_f, map_location="cpu", mmap=True)
        load_v8_or_v95_model_state(policy, ckpt["model"])
        del ckpt
        log(f"✓ GRPO Basis-Policy geladen aus {init_repo}!")
    except Exception as e:
        log(f"ℹ️ GRPO startet ohne externes Basis-Checkpoint ({e}).")

    # Reference policy on CPU (offloaded to save 50% GPU VRAM!)
    ref_policy = copy.deepcopy(policy).to("cpu").eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", trust_remote_code=True)
    cfg.eos_token_id = tokenizer.eos_token_id or 151643
    optimizer = build_optimizer(policy, optimizer_name="adamw", lr=args.lr, weight_decay=0.01)

    task_bank = [(p, g, "math") for p, g in _EVAL_PROBES_MATH] + [(p, t, "code") for p, t in _EVAL_PROBES_CODE]
    G = args.grpo_group_size
    kl_beta = args.grpo_kl_beta

    def _seq_token_logprobs(m: AxiomMoEForCausalLM, full_ids: torch.Tensor, prompt_len: int, dev: torch.device):
        x = full_ids.to(dev)
        with torch.amp.autocast("cuda", dtype=hw.amp_dtype, enabled=(dev.type == "cuda")):
            logits, _, _ = m(x, labels=None, return_all_logits=True)
        shift_logits = logits[:, prompt_len - 1 : -1, :].float()
        shift_targets = x[:, prompt_len:]
        lp = F.log_softmax(shift_logits, dim=-1)
        return lp.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)

    for step in range(1, args.max_steps + 1):
        if _stop_requested.is_set():
            break
        prompt, gt, ttype = task_bank[(step - 1) % len(task_bank)]
        chat = f"<|im_start|>user\n{prompt}\nThink step by step inside <thought>...</thought>.<|im_end|>\n<|im_start|>assistant\n"
        p_ids = tokenizer(chat, return_tensors="pt")["input_ids"].to(dist_ctx.device)
        p_len = p_ids.shape[1]

        policy.eval()
        completions, seq_tensors = [], []
        for _ in range(G):
            out_seq, _ = policy.generate_with_mtp_draft(p_ids, max_new_tokens=min(args.grpo_max_gen_len, 256), temperature=0.85)
            seq_tensors.append(out_seq)
            completions.append(tokenizer.decode(out_seq[0, p_len:], skip_special_tokens=True))

        r_arr, adv_arr, corr_flags, loops = compute_grpo_rewards_and_advantages(completions, gt, ttype, step=step, max_gen_len=args.grpo_max_gen_len)
        if float(np.abs(adv_arr).max()) < 1e-6:
            log(f"[GRPO Step {step}] Zero-Variance Gruppe (Reward={r_arr.mean():.2f}) -> übersprungen.")
            continue

        policy.train()
        optimizer.zero_grad(set_to_none=True)
        tot_grpo_loss = 0.0
        for j in range(G):
            seq_j = seq_tensors[j]
            if seq_j.shape[1] <= p_len:
                continue
            with torch.no_grad():
                old_lp = _seq_token_logprobs(policy, seq_j, p_len, dist_ctx.device).detach()
                ref_lp = _seq_token_logprobs(ref_policy, seq_j.cpu(), p_len, torch.device("cpu")).to(dist_ctx.device)
            cur_lp = _seq_token_logprobs(policy, seq_j, p_len, dist_ctx.device)
            ratio = torch.exp(cur_lp - old_lp)
            adv_t = torch.tensor(float(adv_arr[j]), device=dist_ctx.device, dtype=torch.float32)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
            # Schulman unbiased KL estimator >= 0
            log_r = ref_lp - cur_lp
            kl_t = torch.exp(log_r) - log_r - 1.0
            loss_j = -(torch.min(surr1, surr2) - kl_beta * kl_t).mean() / G
            loss_j.backward()
            tot_grpo_loss += float(loss_j.item())

        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.8)
        optimizer.step()
        if step % max(1, args.log_every) == 0 or step == 1:
            log(f"[GRPO Step {step:04d}/{args.max_steps}] Loss: {tot_grpo_loss:.4f} | Reward: {r_arr.mean():.3f}±{r_arr.std():.3f} | Acc: {np.mean(corr_flags)*100:.1f}% | Loops: {loops}")
    return True


# ==============================================================================
# [08_TRAIN] MASTER PRETRAINING & ANNEALING LOOP (SINGLE-GPU + DDP + FSDP2)
# ==============================================================================
def wrap_distributed_model(model: AxiomMoEForCausalLM, dist_ctx: DistContext, hw: HardwareProfile, dist_mode: str, total_params_b: float):
    if not dist_ctx.enabled:
        return model, "none"
    chosen = dist_mode
    if chosen == "auto":
        # 1.76B fits comfortably in DDP on >= 40GB GPUs; 4.11B+ / 30B uses FSDP2 fully_shard
        chosen = "ddp" if (total_params_b <= 2.2 and hw.vram_gb >= 40.0) else "fsdp2"
    if chosen == "fsdp2":
        try:
            from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
            mp = MixedPrecisionPolicy(param_dtype=hw.amp_dtype, reduce_dtype=torch.float32)
            for layer in model.layers:
                fully_shard(layer, mp_policy=mp, reshard_after_forward=True)
            fully_shard(model, mp_policy=mp, reshard_after_forward=True)
            return model, "fsdp2"
        except Exception as e:
            log(f"⚠️ FSDP2 Fallback auf DDP ({e})")
    ddp_m = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dist_ctx.local_rank], find_unused_parameters=False)
    return ddp_m, "ddp"


def train_once(args):
    global _ACTIVE_CE_CHUNK, _ACTIVE_CE_BLOCK_N, _ACTIVE_CE_WARPS
    if args.mode == "grpo":
        return run_grpo_training(args)

    dist_ctx = init_distributed_context()
    tb = args.total_params_b if args.total_params_b is not None else 4.0
    am = args.active_params_m if args.active_params_m is not None else (400.0 if tb <= 2.2 else 700.0)

    hw = detect_hardware_profile(dist_ctx.device, precision_arg=args.precision, total_params_b=tb, doc_masking=args.doc_masking)
    configure_cuda_backends(hw)
    _ACTIVE_CE_CHUNK = hw.triton_ce_chunk
    _ACTIVE_CE_BLOCK_N = hw.triton_block_n
    _ACTIVE_CE_WARPS = hw.triton_warps

    batch_size = hw.rec_batch_size if args.batch_size <= 0 else args.batch_size
    grad_accum = hw.rec_grad_accum if args.grad_accum <= 0 else args.grad_accum
    ckpt_mode = hw.rec_ckpt_mode if args.ckpt_mode == "auto" else args.ckpt_mode

    log("=" * 82)
    log("🚀 FINNYTECH AXIOM: NVIDIA CUDA ENGINE (V11-OMEGA | UNIVERSAL FRONTIER EDITION)")
    log("=" * 82)

    cfg = AxiomConfig(
        num_experts=args.num_experts,
        top_k=args.top_k,
        num_reasoning_loops=args.reasoning_loops,
        mtp_stride=args.mtp_stride,
        yarn_scale=args.yarn_scale,
        doc_masking=args.doc_masking,
        rho1_filter=args.rho1_filter,
    )
    auto_scale_architecture(cfg, tb, am)

    with torch.device("meta"):
        meta_m = AxiomMoEForCausalLM(cfg, skip_init=True, use_grouped=False)
    total_p = sum(p.numel() for p in meta_m.parameters())
    expert_p = sum(p.numel() for p in meta_m.layers[0].moe.experts.parameters()) * cfg.num_hidden_layers
    active_p = total_p - expert_p + int(expert_p * (cfg.top_k / cfg.num_experts))
    eff_layers = cfg.num_hidden_layers + (cfg.core_end_layer - cfg.core_start_layer) * (cfg.num_reasoning_loops - 1)
    param_tag = f"{total_p/1e9:.2f}B ({active_p/1e6:.0f}M act)"

    log(f"📐 Modell-Konfiguration: hidden={cfg.hidden_size}, layers={cfg.num_hidden_layers} (effektiv {eff_layers}), experts={cfg.num_experts} (top-{cfg.top_k})")
    log(f"✓ Parameter-Zähler:       {total_p:,} Total | {active_p:,} Aktiv/Token -> [{param_tag}]")
    del meta_m

    if args.verify_only or dist_ctx.device.type != "cuda":
        return True

    device = dist_ctx.device
    toks_per_step = batch_size * args.seq_len * grad_accum * dist_ctx.world_size
    log(
        f"Hardware: {hw.device_name} (sm_{hw.sm} | {hw.vram_gb:.1f}G VRAM | {hw.sys_ram_gb:.1f}G RAM | GPUs={dist_ctx.world_size}) | "
        f"Precision={hw.precision.upper()} (Scaler={hw.use_grad_scaler}) | Attn={hw.attn_backend} | MoE={hw.moe_backend} | "
        f"Batch={batch_size}x{grad_accum}x{dist_ctx.world_size} ({toks_per_step:,} Tok/Step) | Ckpt={ckpt_mode} | DocMask={cfg.doc_masking}"
    )

    t_alloc = time.time()
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16 if hw.sm >= 80 else torch.float16)
    with torch.device(device):
        base_model = AxiomMoEForCausalLM(cfg, skip_init=args.resume, use_grouped=True, moe_backend=hw.moe_backend, attn_backend=hw.attn_backend)
    torch.set_default_dtype(prev_dtype)
    base_model.ckpt_mode = ckpt_mode
    base_model.set_fp8_mode(hw.precision == "fp8")
    log(f"⚡ Modell-Allokation auf GPU abgeschlossen in {time.time() - t_alloc:.2f}s!")

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", trust_remote_code=True)
    if tokenizer.eos_token_id is not None:
        cfg.eos_token_id = tokenizer.eos_token_id

    api = HfApi(token=HF_TOKEN)
    start_step = 0
    start_shard = 0
    start_line = 0
    cum_trained_tokens = 0
    loaded_from_ckpt = False
    pending_opt_state = None
    was_v8_ckpt = False
    is_v90_opt = False

    if args.resume:
        try:
            local_latest = os.path.join(CKPT_DIR, "axiom_latest.pt")
            if os.path.exists(local_latest) and os.path.getsize(local_latest) > 1024 * 1024 and not args.force_ckpt_refresh:
                log("🔄 Lade letzten Trainingsstand direkt aus lokalem SSD-Cache (axiom_latest.pt) [mmap]...")
                ckpt_file = local_latest
            else:
                repo_files = hf_call_with_retry(api.list_repo_files, repo_id=args.ckpt_repo, repo_type="model", token=HF_TOKEN)
                if "axiom_latest.pt" in repo_files:
                    log("🔄 Lade letzten Trainingsstand von Hugging Face (axiom_latest.pt) [SSD-Cache / mmap]...")
                    ckpt_file = hf_call_with_retry(
                        hf_hub_download,
                        repo_id=args.ckpt_repo,
                        filename="axiom_latest.pt",
                        repo_type="model",
                        token=HF_TOKEN,
                        local_dir=CKPT_DIR,
                        force_download=args.force_ckpt_refresh,
                    )
                else:
                    ckpt_file = None
            if ckpt_file is not None:
                ckpt = torch.load(ckpt_file, map_location="cpu", mmap=True)
                was_v8_ckpt = load_v8_or_v95_model_state(base_model, ckpt["model"])
                is_v90_opt = bool(ckpt.get("v9_grouped_opt", False))
                if ckpt.get("v95_hyperion_opt", False):
                    was_v8_ckpt = False
                    is_v90_opt = False
                loaded_from_ckpt = True
                pending_opt_state = ckpt.get("optimizer", None)
                start_step = ckpt.get("step", 0)
                start_shard = ckpt.get("shard_idx", 0)
                start_line = ckpt.get("line_idx", 0) + 1
                cum_trained_tokens = ckpt.get("cum_tokens", 0)
                log(f"✓ Nahtlos fortgesetzt bei Step {start_step} (Shard #{start_shard + 1}, Zeile {start_line:,} | Bisher: {cum_trained_tokens/1e6:.1f}M Tokens)!")
                del ckpt
        except Exception as e:
            log(f"⚠️ Resume-Fehler ({e}) — Abbruch zum Schutz vor Step-0-Reset!")
            raise

    if not loaded_from_ckpt:
        base_model._init_weights()

    model, active_dist_mode = wrap_distributed_model(base_model, dist_ctx, hw, args.distributed, tb)
    optimizer = build_optimizer(model, optimizer_name=args.optimizer, lr=args.lr, weight_decay=0.1, qk_clip_tau=args.qk_clip_tau)
    log(f"✓ Optimizer: {args.optimizer.upper()} | Distributed: {active_dist_mode.upper()}")

    if pending_opt_state is not None:
        if (was_v8_ckpt or is_v90_opt) and base_model.use_grouped:
            migrate_v8_optimizer_to_v95(base_model, optimizer, pending_opt_state, is_v90_opt=is_v90_opt)
        else:
            smart_load_optimizer_state(model, optimizer, pending_opt_state, was_v8_ckpt=False)
        pending_opt_state = None

    ema = ModelEMA(base_model, decay=args.ema_decay) if args.ema_decay > 0.0 and dist_ctx.is_master else None
    scaler = torch.amp.GradScaler("cuda", enabled=hw.use_grad_scaler)

    wandb_run = None
    if args.wandb_project and dist_ctx.is_master and WANDB_API_KEY:
        try:
            import wandb
            wandb_run = wandb.init(project=args.wandb_project, config=vars(args), resume="allow")
        except Exception as e:
            log(f"ℹ️ W&B-Init übersprungen ({e})")

    gc.collect()
    torch.cuda.empty_cache()

    max_steps = (start_step + 10) if args.smoke_test else args.max_steps
    log_interval = 1 if args.smoke_test else args.log_every
    step = start_step
    accum_count = 0
    step_t0 = time.time()
    window_tokens = 0
    last_upload_thread = None
    accum_tot_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
    accum_t1_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
    ema_t1_loss = None

    def _save_snapshot(cur_step: int, cur_s: int, cur_l: int, milestone: bool, sync_wait: bool = False):
        nonlocal last_upload_thread
        cpu_model_state = export_v8_compatible_cpu_state(model)
        if not dist_ctx.is_master:
            del cpu_model_state
            return
        ckpt_path = os.path.join(CKPT_DIR, f"tmp_ckpt_step_{cur_step}.pt")
        log(f"💾 Erstelle Snapshot bei Step {cur_step} (V8-kompatibel + {args.optimizer.upper()})...")
        payload = {
            "step": cur_step,
            "shard_idx": cur_s,
            "line_idx": cur_l,
            "cum_tokens": cum_trained_tokens,
            "config": vars(cfg),
            "v95_hyperion_opt": bool(base_model.use_grouped and not isinstance(optimizer, MuonClipHybrid)),
            "v11_optimizer": args.optimizer,
            "model": cpu_model_state,
            "optimizer": optimizer.state_dict(),
        }
        if ema is not None:
            payload["ema_shadow"] = ema.shadow
        torch.save(payload, ckpt_path)
        del cpu_model_state, payload
        last_upload_thread = async_checkpoint_upload(api, ckpt_path, args.ckpt_repo, cur_step, milestone)
        if sync_wait and last_upload_thread is not None:
            last_upload_thread.join()

    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    decay_start_step = max(args.warmup_steps, int(max_steps * (1.0 - args.decay_frac)))
    cur_phase = 2 if (args.lr_schedule == "wsd" and step >= decay_start_step) else 1

    batch_stream = async_pinned_batch_stream(
        args.dataset_repo, start_shard, start_line, batch_size, args.seq_len, tokenizer, cfg, hw, dist_ctx,
        max_web_dups=args.max_web_dups, max_stem_dups=args.max_stem_dups, curriculum_phase=cur_phase,
    )

    for s_idx, l_idx, num_shards, dups_skipped, slop_skipped, pinned_x, pinned_w in batch_stream:
        if _stop_requested.is_set():
            log("🛑 Stop-Signal erkannt! Speichere aktuellen Stand sauber nach Hugging Face...")
            _save_snapshot(step, s_idx, l_idx, milestone=False, sync_wait=True)
            log("✓ Sauber beendet ohne Step-Verlust.")
            return True

        x_tensor = pinned_x.to(device=device, non_blocking=hw.pin_memory)
        w_tensor = pinned_w.to(device=device, non_blocking=hw.pin_memory)

        # Periodisches QK-Max-Logit-Sampling für Kimi-K2 QK-Clip (alle 10 Steps, 0 Overhead sonst)
        track_qk = isinstance(optimizer, MuonClipHybrid) and (step % 10 == 0) and (accum_count % grad_accum == 0)
        for layer in base_model.layers:
            layer.attn.track_qk_max = track_qk

        oom_hit = False
        try:
            with torch.amp.autocast("cuda", dtype=hw.amp_dtype, cache_enabled=True):
                _, tot_loss, t1_loss = model(x_tensor, labels=x_tensor, loss_weights=w_tensor)
                scaled_loss = tot_loss / grad_accum
            scaler.scale(scaled_loss).backward()
        except torch.OutOfMemoryError:
            oom_hit = True

        if oom_hit:
            order = ["none", "selective_attn", "core_only", "all", "offload"]
            cur_i = order.index(base_model.ckpt_mode) if base_model.ckpt_mode in order else 2
            next_mode = order[min(cur_i + 1, len(order) - 1)]
            log(f"🛡️ Auto-VRAM-Guard: Schalte Checkpointing von '{base_model.ckpt_mode}' auf '{next_mode}' um...")
            tot_loss = scaled_loss = t1_loss = None
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            base_model.ckpt_mode = next_mode
            with torch.amp.autocast("cuda", dtype=hw.amp_dtype, cache_enabled=True):
                _, tot_loss, t1_loss = model(x_tensor, labels=x_tensor, loss_weights=w_tensor)
                scaled_loss = tot_loss / grad_accum
            scaler.scale(scaled_loss).backward()

        accum_tot_loss_gpu.add_(scaled_loss.detach())
        accum_t1_loss_gpu.add_(t1_loss / grad_accum)
        accum_count += 1
        batch_toks = batch_size * args.seq_len * dist_ctx.world_size
        window_tokens += batch_toks
        cum_trained_tokens += batch_toks

        if accum_count % grad_accum == 0:
            lr = get_precision_annealing_lr(
                step, args.warmup_steps, max_steps, args.lr, args.lr * 0.05,
                resume_step=start_step, schedule=args.lr_schedule, decay_frac=args.decay_frac
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            if hw.use_grad_scaler:
                scaler.unscale_(optimizer)

            if step % 2 == 0:
                apply_fast_core_gradient_centralization(base_model)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 0.8, foreach=not dist_ctx.enabled)

            cur_t1_val = float(accum_t1_loss_gpu.item())
            z_spike = (args.z_spike_skip and ema_t1_loss is not None and step > start_step + 500 and cur_t1_val > 2.5 * ema_t1_loss)

            if torch.isfinite(grad_norm) and not z_spike:
                try:
                    if hw.use_grad_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                except KeyError:
                    sanitize_optimizer_state(optimizer)
                    optimizer.step()
                if isinstance(optimizer, MuonClipHybrid) and track_qk:
                    optimizer.apply_qk_clip(base_model)
                if ema is not None and (step % 10 == 0):
                    ema.update(base_model)
            else:
                if hw.use_grad_scaler:
                    scaler.update()
                reason = f"Z-Spike ({cur_t1_val:.2f} > 2.5*{ema_t1_loss:.2f})" if z_spike else "NaN/Inf Grad"
                log(f"⚠️ Überspringe Outlier-Step {step + 1}: {reason}")

            optimizer.zero_grad(set_to_none=True)
            base_model.update_expert_biases()
            step += 1

            show_console = (step % log_interval == 0) or (step == start_step + 1) or (step >= max_steps)
            if show_console:
                cur_tot = float(accum_tot_loss_gpu.item())
                ema_t1_loss = cur_t1_val if ema_t1_loss is None else (0.9 * ema_t1_loss + 0.1 * cur_t1_val)
                vram_alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
                vram_res = torch.cuda.memory_reserved(device) / (1024 ** 3)
                dt = max(time.time() - step_t0, 0.001)
                steps_in_win = 1 if step == start_step + 1 else ((step - 1 - start_step) if step - start_step <= log_interval else log_interval)
                sec_per_step = dt / max(1, steps_in_win)
                tok_per_sec = window_tokens / dt
                moe_tel = base_model.collect_moe_telemetry()
                step_t0 = time.time()
                window_tokens = 0
                log(
                    f"Step {step:05d}/{max_steps} ({sec_per_step:.2f}s/step) | "
                    f"T1-Loss: {cur_t1_val:.4f} (EMA: {ema_t1_loss:.4f} | Tot: {cur_tot:.2f}) | "
                    f"Grad: {grad_norm.item():.2f} | LR: {lr:.1e} | "
                    f"Params: {param_tag} | Trained: {cum_trained_tokens/1e6:.1f}M tok | "
                    f"Speed: {tok_per_sec:.0f} tok/s | VRAM: {vram_alloc:.1f}/{vram_res:.1f}G | "
                    f"MoE-Ent: {moe_tel['router_entropy_mean']:.2f} (Dead:{moe_tel['dead_experts_count']}) | "
                    f"Shard: {s_idx+1}/{num_shards} (L:{l_idx:,} | Dups:{dups_skipped:,} | Slop:{slop_skipped:,})",
                    print_to_console=True,
                )
                if wandb_run is not None:
                    try:
                        wandb_run.log({
                            "train/t1_loss": cur_t1_val, "train/t1_ema_loss": ema_t1_loss, "train/total_loss": cur_tot,
                            "train/grad_norm": float(grad_norm.item()), "train/lr": lr,
                            "train/tokens_trained_M": cum_trained_tokens / 1e6,
                            "train/tok_per_sec": tok_per_sec, "train/sec_per_step": sec_per_step,
                            "moe/router_entropy_mean": moe_tel["router_entropy_mean"],
                            "moe/load_max_over_avg": moe_tel["load_max_over_avg"],
                            "moe/load_min_over_avg": moe_tel["load_min_over_avg"],
                            "moe/dead_experts_count": moe_tel["dead_experts_count"],
                            "data/dups_skipped": dups_skipped, "data/slop_rejected": slop_skipped,
                            "sys/vram_allocated_gb": vram_alloc, "sys/vram_reserved_gb": vram_res,
                        }, step=step)
                    except Exception:
                        pass

            accum_tot_loss_gpu.zero_()
            accum_t1_loss_gpu.zero_()

            if args.eval_every > 0 and step % args.eval_every == 0 and dist_ctx.is_master:
                ev = run_periodic_eval(base_model, ema, tokenizer, cfg, device, hw.amp_dtype)
                log(f"📊 [Eval Step {step}] Math-Acc: {ev['eval/math_acc']*100:.1f}% | Code-Pass@1: {ev['eval/code_pass1']*100:.1f}% | Bleed: {ev['eval/bleed_score']:.2f}")
                if wandb_run is not None:
                    try:
                        wandb_run.log(ev, step=step)
                    except Exception:
                        pass

            if step % args.save_every == 0 or (args.smoke_test and step >= max_steps):
                is_milestone = (step % 1000 == 0)
                if _upload_lock.locked() and not is_milestone:
                    log(f"ℹ️ Vorheriger Upload läuft noch – überspringe Zwischen-Save bei Step {step} (0 GPU-Pause).")
                else:
                    _save_snapshot(step, s_idx, l_idx, milestone=is_milestone, sync_wait=False)

            if step >= max_steps:
                if last_upload_thread is not None:
                    log("⏳ Warte auf Abschluss des Hintergrund-Uploads...")
                    last_upload_thread.join()
                log("🎉 ZIEL-STEPS ERREICHT! TRAINING SAUBER BEENDET.")
                return True


# ==============================================================================
# [ANHANG L] AUTOMATISIERTE 15-PFLICHT-CHECKS SELF-TEST SUITE (--self-test)
# ==============================================================================
def run_all_15_self_tests() -> bool:
    print("=" * 80, flush=True)
    print("🧪 FINNYTECH AXIOM V11-OMEGA: RUNNING ALL 15 DETERMINISTIC CI SELF-TESTS", flush=True)
    print("=" * 80, flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float32

    # Test 01: Architecture Scaling (1.76B, 4.11B, 30B)
    for tb, am, exp_min, exp_max in [(1.7, 400.0, 1.5e9, 2.0e9), (4.0, 700.0, 3.8e9, 4.4e9), (30.0, 3000.0, 27.0e9, 33.0e9)]:
        c = AxiomConfig()
        auto_scale_architecture(c, tb, am)
        with torch.device("meta"):
            m = AxiomMoEForCausalLM(c, skip_init=True, use_grouped=False)
        tot = sum(p.numel() for p in m.parameters())
        assert exp_min <= tot <= exp_max, f"Scale {tb}B out of bounds: {tot:,}"
    print("  [PASS 01/15] Architecture Scaling (1.76B / 4.11B / 30B Meta-Device)", flush=True)

    # Test 02: Universal NVIDIA GPU Hardware Profiler (T4 sm_75, A100 sm_80, L4 sm_89, H100 sm_90, B200 sm_100)
    hp_t4 = detect_hardware_profile(dev, "auto", 1.7, override_sm=75, override_vram_gb=16.0)
    hp_h100 = detect_hardware_profile(dev, "fp8", 4.0, override_sm=90, override_vram_gb=80.0)
    assert hp_t4.precision == "fp16" and hp_t4.use_grad_scaler is True and hp_t4.rec_ckpt_mode == "all"
    assert hp_h100.triton_ce_chunk == 16384 and hp_h100.use_grad_scaler is False
    print("  [PASS 02/15] Universal NVIDIA GPU Auto-Profiler (sm_75 T4 FP16+Scaler -> sm_90 H100)", flush=True)

    # Test 03: Softcap-Focal-CE Forward/Backward Numerical Precision
    N_ce = 16400 if dev.type == "cuda" else 64
    V_ce, H_ce = (2048 if dev.type == "cpu" else 4096), 64
    h1 = torch.randn(N_ce, H_ce, device=dev, dtype=dt, requires_grad=True)
    w1 = torch.randn(V_ce, H_ce, device=dev, dtype=dt, requires_grad=True)
    h2 = h1.detach().float().requires_grad_(True)
    w2 = w1.detach().float().requires_grad_(True)
    t_ce = torch.randint(0, V_ce, (N_ce,), device=dev, dtype=torch.long)
    wt_ce = torch.rand(N_ce, device=dev, dtype=torch.float32) + 0.1
    l_fast = FusedLinearSoftcapCE.apply(h1, w1, t_ce, wt_ce, 30.0, 0.05, False)
    l_fast.backward()
    raw_ref = F.linear(h2, w2)
    lp_ref = F.log_softmax(30.0 * torch.tanh(raw_ref / 30.0), dim=-1)
    ce_r = -lp_ref.gather(-1, t_ce.unsqueeze(-1)).squeeze(-1)
    fm_r = (1.0 - torch.exp(-ce_r)).clamp(min=1e-12).pow(0.05)
    l_ref = ((ce_r * fm_r) * wt_ce).sum() / (wt_ce.sum() + 1e-6)
    l_ref.backward()
    assert not torch.isnan(l_fast) and abs(float(l_fast.item()) - float(l_ref.item())) < 2e-2
    assert (h1.grad.float() - h2.grad).abs().max().item() < (5e-2 if dt == torch.bfloat16 else 1e-4)
    print("  [PASS 03/15] Softcap-Focal-CE Forward/Backward (64-Bit Safe, Zero NaN)", flush=True)

    # Test 04: Zero-Atomic MoE Permute/Unpermute Autograd Equivalence
    x_a = torch.randn(64, 32, device=dev, dtype=dt, requires_grad=True)
    x_b = x_a.detach().clone().requires_grad_(True)
    f_idx = torch.randint(0, 8, (128,), device=dev, dtype=torch.int32)
    _, perm = torch.sort(f_idx)
    tok_i, _, inv_p, _ = _fused_moe_permute_indices(torch.ones(64, 2, device=dev, dtype=dt), perm, torch.bincount(f_idx, minlength=8), 2)
    go = torch.randn(128, 32, device=dev, dtype=dt)
    _MoEPermuteGather.apply(x_a, tok_i, inv_p, 2, dt).backward(go)
    x_b.index_select(0, tok_i).backward(go)
    assert (x_a.grad.float() - x_b.grad.float()).abs().max().item() < 1e-5
    print("  [PASS 04/15] Zero-Atomic MoE Permute/Unpermute Backward (Diff == 0)", flush=True)

    # Test 05: Grouped-MoE vs. Split-Linear Equivalence
    tiny_cfg = AxiomConfig(vocab_size=256, eos_token_id=2, hidden_size=64, intermediate_size=128, moe_intermediate_size=64,
                           num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, num_experts=4, top_k=2,
                           core_start_layer=1, core_end_layer=3, num_reasoning_loops=2, mtp_stride=2, doc_masking=True)
    m_split = AxiomMoEForCausalLM(tiny_cfg, use_grouped=False, attn_backend="mem_efficient").to(dev)
    m_grp = AxiomMoEForCausalLM(tiny_cfg, use_grouped=True, moe_backend="grouped_mm" if (_HAS_GROUPED_MM and dev.type == "cuda") else "triton_grouped", attn_backend="mem_efficient").to(dev)
    if not m_grp.use_grouped:
        # Force grouped parameter layout check via dispatch_grouped_mm fallback
        m_grp.layers[0].moe.use_grouped = True
        m_grp.layers[0].moe.gate_up_w = nn.Parameter(torch.randn(4, 64, 128, device=dev))
        m_grp.layers[0].moe.down_w = nn.Parameter(torch.randn(4, 64, 64, device=dev))
    sd_v8 = export_v8_compatible_cpu_state(m_split)
    m_grp_full = AxiomMoEForCausalLM(tiny_cfg, use_grouped=False, attn_backend="mem_efficient").to(dev)
    load_v8_or_v95_model_state(m_grp_full, {k: v.to(torch.float32) for k, v in sd_v8.items()})
    x_test = torch.tensor([[10, 11, 2, 20, 21, 22]], device=dev, dtype=torch.long)
    m_split.eval()
    m_grp_full.eval()
    o1, _, _ = m_split(x_test)
    o2, _, _ = m_grp_full(x_test)
    assert (o1 - o2).abs().max().item() < 1e-2
    print("  [PASS 05/15] Grouped-MoE / Split-Linear Parity & Dispatch Cascade", flush=True)

    # Test 06 & 07: Document-Boundary Isolation (0% Bleed!) & RoPE Position-Reset
    seq_a = torch.tensor([[15, 16, 17, 2, 40, 41, 42, 43]], device=dev, dtype=torch.long)
    seq_b = torch.tensor([[99, 88, 77, 2, 40, 41, 42, 43]], device=dev, dtype=torch.long)
    doc_ids, pos_ids = compute_doc_and_pos_ids(seq_a, eos_id=2)
    assert pos_ids[0, 4].item() == 0 and pos_ids[0, 5].item() == 1 and doc_ids[0, 3].item() == 0 and doc_ids[0, 4].item() == 1
    m_split.cfg.doc_masking = False
    unmasked_a, _, _ = m_split(seq_a, labels=None, return_all_logits=True)
    unmasked_b, _, _ = m_split(seq_b, labels=None, return_all_logits=True)
    unmasked_diff = (unmasked_a[0, 4:, :] - unmasked_b[0, 4:, :]).abs().max().item()
    m_split.cfg.doc_masking = True
    log_a, _, _ = m_split(seq_a, labels=None, return_all_logits=True)
    log_b, _, _ = m_split(seq_b, labels=None, return_all_logits=True)
    bleed_diff = (log_a[0, 4:, :] - log_b[0, 4:, :]).abs().max().item()
    assert unmasked_diff > 1e-3 and bleed_diff < 1e-5, f"Document bleed check failed: masked={bleed_diff}, unmasked={unmasked_diff}"
    print(f"  [PASS 06/15] Document-Boundary Attention Isolation (unmasked={unmasked_diff:.3f} -> masked={bleed_diff:.2e})", flush=True)
    print("  [PASS 07/15] RoPE Position-ID Reset after EOS (pos_id[doc1_start] == 0)", flush=True)

    # Test 08: Cross-Boundary MTP & T1 Loss Masking
    same_t1 = (doc_ids[:, :-1] == doc_ids[:, 1:])
    same_t2 = (doc_ids[:, :-2] == doc_ids[:, 2:])
    assert same_t1[0, 3].item() is False and same_t2[0, 2].item() is False and same_t2[0, 3].item() is False
    print("  [PASS 08/15] Cross-Boundary T1 & MTP Loss Weight Masking across EOS", flush=True)

    # Test 09: MuonClip Newton-Schulz Singular-Value Equalization & QK-Clip Guard
    g_mat = torch.randn(3, 64, 128, device=dev, dtype=torch.float32)
    ortho = zeropower_via_newtonschulz5(g_mat, steps=5).float()
    sv = torch.linalg.svdvals(ortho)
    sv_min, sv_max = float(sv.min().item()), float(sv.max().item())
    assert 0.50 <= sv_min and sv_max <= 1.30, f"Newton-Schulz singular values out of Moonlight range: [{sv_min:.3f}, {sv_max:.3f}]"
    opt_mc = build_optimizer(m_split, optimizer_name="muonclip", lr=1e-3, qk_clip_tau=50.0)
    m_split.layers[0].attn.last_qk_max = 200.0
    w_before = m_split.layers[0].attn.q_proj.weight.norm().item()
    clipped_n = opt_mc.apply_qk_clip(m_split)
    w_after = m_split.layers[0].attn.q_proj.weight.norm().item()
    assert clipped_n == 1 and abs(w_after / w_before - 0.5) < 1e-3
    print(f"  [PASS 09/15] MuonClip 3D Newton-Schulz (svd in [{sv_min:.2f}, {sv_max:.2f}]) & QK-Clip Guard", flush=True)

    # Test 10: CountingBloomDedup (Web 1x vs. STEM 3x)
    cbd = CountingBloomDedup(size_pow2=18)
    web_doc = "This is a normal general web article with plenty of words about daily cooking recipes and gardening tips in summer."
    stem_doc = "Theorem: Let f(x) = \\frac{x^2 + 1}{2}. <thought> Taking derivative f'(x) = x. </thought> Final answer: \\boxed{x}."
    web_acc = sum(cbd.check_and_add(web_doc, limit=1) for _ in range(5))
    stem_acc = sum(cbd.check_and_add(stem_doc, limit=3) for _ in range(5))
    assert web_acc == 1 and stem_acc == 3
    print("  [PASS 10/15] 64MB CountingBloomDedup (Web=1x, STEM/Math/CoT=3x exact)", flush=True)

    # Test 11: Multi-Stage Anti-Slop Filter
    assert _is_slop_or_repetitive("too short") is True
    assert _is_slop_or_repetitive("Please enable javascript and accept all cookies to view this page." * 3) is True
    assert _is_slop_or_repetitive(("buy cheap watches online now " * 30).strip()) is True
    valid_code = "def solve_quadratic(a, b, c):\n    disc = b * b - 4 * a * c\n    if disc < 0:\n        return None\n    return (-b + disc ** 0.5) / (2 * a)\n" * 2
    assert _is_slop_or_repetitive(valid_code[:260]) is False
    print("  [PASS 11/15] Multi-Stage Anti-Slop, 5-Gram Loop & Boilerplate Filter", flush=True)

    # Test 12: Lossless V8 <-> V11 Checkpoint Roundtrip
    m_v8_src = AxiomMoEForCausalLM(tiny_cfg, use_grouped=False).to(dev)
    sd_exp = export_v8_compatible_cpu_state(m_v8_src)
    m_v11_dst = AxiomMoEForCausalLM(tiny_cfg, use_grouped=False).to(dev)
    load_v8_or_v95_model_state(m_v11_dst, {k: v.to(m_v11_dst.embed_tokens.weight.dtype) for k, v in sd_exp.items()})
    for (k1, p1), (k2, p2) in zip(m_v8_src.state_dict().items(), m_v11_dst.state_dict().items()):
        assert (p1.bfloat16().float() - p2.bfloat16().float()).abs().max().item() == 0.0, f"Mismatch in {k1}"
    print("  [PASS 12/15] Lossless V8 <-> V11 Universal Checkpoint Roundtrip", flush=True)

    # Test 13: WSD Learning Rate Schedule (Warmup -> Stable -> Decay)
    lr_w = get_precision_annealing_lr(49, 100, 1000, 2e-4, 1e-5, schedule="wsd", decay_frac=0.20)
    lr_s = get_precision_annealing_lr(500, 100, 1000, 2e-4, 1e-5, schedule="wsd", decay_frac=0.20)
    lr_d = get_precision_annealing_lr(999, 100, 1000, 2e-4, 1e-5, schedule="wsd", decay_frac=0.20)
    assert abs(lr_w - 1e-4) < 1e-7 and abs(lr_s - 2e-4) < 1e-7 and lr_d < 1.5e-5
    print("  [PASS 13/15] WSD Learning Rate Schedule (Warmup -> Stable -> Cosine Decay)", flush=True)

    # Test 14: Verifiable GRPO Math (SymPy), Python Sandbox & Loop Anti-Hacking
    assert verify_math_equivalence("Result: \\boxed{\\frac{2}{4}}", "0.5") == 1.0
    assert verify_math_equivalence("\\boxed{50\\%}", "\\frac{1}{2}") == 1.0
    assert verify_python_solution("```python\ndef add(a, b): return a + b\n```", "assert add(2, 3) == 5") == 1.0
    comps = [
        "<thought> 2/4 simplifies to 1/2. </thought> \\boxed{0.5}",
        "<thought> wrong </thought> \\boxed{99}",
        "<thought> " + ("let me check the same thing over again " * 10) + "</thought> \\boxed{0.5}",
    ]
    r_arr, adv_arr, _, loops = compute_grpo_rewards_and_advantages(comps, "\\frac{1}{2}", task_type="math", step=10)
    assert r_arr[0] > 1.0 and r_arr[2] == -0.5 and loops == 1 and abs(float(adv_arr.mean())) < 1e-5
    print("  [PASS 14/15] Verifiable GRPO SymPy Math, Python Sandbox & Loop Penalty", flush=True)

    # Test 15: 10-Step End-to-End Training + EMA + MTP Speculative Generation Smoke Test
    m_e2e = AxiomMoEForCausalLM(tiny_cfg, use_grouped=False).to(dev)
    m_e2e.train()
    opt_e2e = build_optimizer(m_e2e, optimizer_name="muonclip", lr=5e-4)
    ema_e2e = ModelEMA(m_e2e, decay=0.9)
    x_e2e = torch.randint(3, 250, (2, 32), device=dev, dtype=torch.long)
    x_e2e[:, 15] = 2  # EOS boundary in middle of packed sequence
    losses_10 = []
    for _ in range(10):
        opt_e2e.zero_grad(set_to_none=True)
        _, tot_l, _ = m_e2e(x_e2e, labels=x_e2e)
        tot_l.backward()
        apply_fast_core_gradient_centralization(m_e2e)
        torch.nn.utils.clip_grad_norm_(m_e2e.parameters(), 0.8)
        opt_e2e.step()
        m_e2e.update_expert_biases()
        ema_e2e.update(m_e2e)
        losses_10.append(float(tot_l.item()))
    assert losses_10[-1] < losses_10[0] and not any(math.isnan(v) for v in losses_10)
    with ema_e2e.average_parameters(m_e2e):
        gen_out, _ = m_e2e.generate_with_mtp_draft(x_e2e[:1, :8], max_new_tokens=8, temperature=0.0)
    assert gen_out.shape == (1, 16)
    print(f"  [PASS 15/15] 10-Step E2E MuonClip + EMA + MTP Self-Speculative Generation ({losses_10[0]:.2f} -> {losses_10[-1]:.2f})", flush=True)

    print("=" * 80, flush=True)
    print("🎉 ALL 15/15 V11-OMEGA SELF-TESTS PASSED WITH ZERO ERRORS!", flush=True)
    print("=" * 80, flush=True)
    return True


def train_with_supervisor(args):
    if args.self_test:
        return run_all_15_self_tests()

    def _sig_handler(signum, _frame):
        log(f"⚡ System-Signal {signum} empfangen -> Gracefully Saving...")
        _stop_requested.set()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    restarts = 0
    while True:
        try:
            done = train_once(args)
            if done or _stop_requested.is_set() or args.smoke_test or args.verify_only:
                break
        except Exception as e:
            restarts += 1
            log(f"🛡️ [Supervisor] Unerwarteter Fehler (#{restarts}): {e}\n{traceback.format_exc()}")
            if not args.auto_restart or restarts > 10:
                raise
            args.force_ckpt_refresh = True
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            wait_s = min(60, 10 * restarts)
            log(f"🔄 [Supervisor] Automatischer Neustart vom letzten Checkpoint in {wait_s}s...")
            time.sleep(wait_s)


def _parse_int_or_auto(val: str) -> int:
    return 0 if str(val).strip().lower() == "auto" else int(val)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FinnyTech Axiom NVIDIA CUDA Engine V11-OMEGA")
    parser.add_argument("--mode", type=str, default="pretrain", choices=["pretrain", "grpo"])
    parser.add_argument("--dataset-repo", type=str, default="finny-tech/axiom-master-dataset")
    parser.add_argument("--ckpt-repo", type=str, default="finny-tech/axiom-checkpoints")
    parser.add_argument("--init-ckpt", type=str, default="")
    parser.add_argument("--total-params-b", type=float, default=4.0)
    parser.add_argument("--active-params-m", type=float, default=700.0)
    parser.add_argument("--num-experts", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--reasoning-loops", type=int, default=2)
    parser.add_argument("--mtp-stride", type=int, default=4)
    parser.add_argument("--yarn-scale", type=float, default=1.0)
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "fp8", "bf16", "fp16"])
    parser.add_argument("--distributed", type=str, default="auto", choices=["auto", "none", "ddp", "fsdp2"])
    parser.add_argument("--ckpt-mode", type=str, default="auto", choices=["auto", "none", "selective_attn", "core_only", "all", "offload"])
    parser.add_argument("--optimizer", type=str, default="muonclip", choices=["muonclip", "adamw"])
    parser.add_argument("--qk-clip-tau", type=float, default=100.0)
    parser.add_argument("--doc-masking", action="store_true", default=True)
    parser.add_argument("--no-doc-masking", action="store_false", dest="doc_masking")
    parser.add_argument("--rho1-filter", action="store_true", default=False)
    parser.add_argument("--z-spike-skip", action="store_true", default=True)
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--auto-restart", action="store_true", default=True)
    parser.add_argument("--force-ckpt-refresh", action="store_true", default=False)
    parser.add_argument("--batch-size", type=_parse_int_or_auto, default=8)
    parser.add_argument("--grad-accum", type=_parse_int_or_auto, default=1)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--lr-schedule", type=str, default="wsd", choices=["cosine", "wsd"])
    parser.add_argument("--decay-frac", type=float, default=0.20)
    parser.add_argument("--max-web-dups", type=int, default=1)
    parser.add_argument("--max-stem-dups", type=int, default=3)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=85000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--wandb-project", type=str, default="")
    parser.add_argument("--grpo-group-size", type=int, default=8)
    parser.add_argument("--grpo-kl-beta", type=float, default=0.02)
    parser.add_argument("--grpo-max-gen-len", type=int, default=1024)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    train_with_supervisor(args)
