# FinnyTech Axiom — Master Engineering & Frontier Training Plan (`V11-OMEGA`)

> **Status:** Architektur-, Kernel-, Daten- & RL-Masterplan (kein Code-Edit in diesem Schritt)  
> **Ziel:** Maximale Modell-Intelligenz pro FLOP (**+30 % Reasoning-Qualität** gegenüber Standard-Dense/MoE-Baselines gleicher Größe), **null Slop / Halluzinations-Minimierung**, **maximale Trainings- & Inferenz-Effizienz** und **100 % universelle NVIDIA-GPU-Kompatibilität** (`Volta V100` / `Turing T4` / `Ampere A100` / `Ada L4` / `Hopper H100/H200` / `Blackwell B200`).  
> **Zielskalen:** `1.76B (438M active)` Testbed → `4.11B (808M active)` Phase-1 Master → `30B (3.0B active)` Phase-2 Scale-Up.

---

## Inhaltsverzeichnis (32 Optimierungs-Sektionen)

1. [Executive Summary & Leitprinzipien](#1-executive-summary--leitprinzipien)
2. [Sektion 1: Universal NVIDIA GPU Auto-Profiler (`sm_70` bis `sm_100`)](#sektion-1-universal-nvidia-gpu-auto-profiler-sm_70-bis-sm_100)
3. [Sektion 2: Adaptive Präzisions-Hierarchie (`FP8` / `BF16` / `FP16+GradScaler`)](#sektion-2-adaptive-präzisions-hierarchie-fp8--bf16--fp16gradscaler)
4. [Sektion 3: Attention-Backend-Kaskade (`FA-3` / `FA-2 Native GQA` / `MemEfficient SDP`)](#sektion-3-attention-backend-kaskade-fa-3--fa-2-native-gqa--memefficient-sdp)
5. [Sektion 4: MoE-Kernel-Fallback-Kaskade (`CUTLASS grouped_mm` / `Triton` / `Split-Linear`)](#sektion-4-moe-kernel-fallback-kaskade-cutlass-grouped_mm--triton--split-linear)
6. [Sektion 5: Auto-VRAM-Budgeter & 5-stufiges Activation Checkpointing](#sektion-5-auto-vram-budgeter--5-stufiges-activation-checkpointing)
7. [Sektion 6: Recurrent-Core Depth-Scaling (`20→30` & `24→36` effektive Layer)](#sektion-6-recurrent-core-depth-scaling-2030--2436-effektive-layer)
8. [Sektion 7: DeepSeekMoE Fine-Grained Experts + Shared Expert Isolation](#sektion-7-deepseekmoe-fine-grained-experts--shared-expert-isolation)
9. [Sektion 8: Auxiliary-Loss-Free Load Balancing + Mini-Z-Loss](#sektion-8-auxiliary-loss-free-load-balancing--mini-z-loss)
10. [Sektion 9: Value-Residual (`v_first`), QK-RMSNorm & Logit-Softcap](#sektion-9-value-residual-v_first-qk-rmsnorm--logit-softcap)
11. [Sektion 10: Multi-Token Prediction (`MTP`) & Stochastic Strided MTP](#sektion-10-multi-token-prediction-mtp--stochastic-strided-mtp)
12. [Sektion 11: Block-Diagonal Document Attention Masking & RoPE-Position-Reset](#sektion-11-block-diagonal-document-attention-masking--rope-position-reset)
13. [Sektion 12: YaRN / Dynamic NTK Context Extension (`2K → 8K → 32K → 64K`)](#sektion-12-yarn--dynamic-ntk-context-extension-2k--8k--32k--64k)
14. [Sektion 13: MuonClip-Hybrid Optimizer (Newton-Schulz + RMS-Scaling + QK-Clip)](#sektion-13-muonclip-hybrid-optimizer-newton-schulz--rms-scaling--qk-clip)
15. [Sektion 14: WSD (Warmup-Stable-Decay) LR-Schedule & Mid-Training Branching](#sektion-14-wsd-warmup-stable-decay-lr-schedule--mid-training-branching)
16. [Sektion 15: Foreach Zero-Copy Gradient Centralization & Adaptive Clipping](#sektion-15-foreach-zero-copy-gradient-centralization--adaptive-clipping)
17. [Sektion 16: Router-Entropy & Dead-Expert Telemetry + Auto-Recovery](#sektion-16-router-entropy--dead-expert-telemetry--auto-recovery)
18. [Sektion 17: Selective Token Loss Weighting (Rho-1 / CoT / Self-Correction)](#sektion-17-selective-token-loss-weighting-rho-1--cot--self-correction)
19. [Sektion 18: EMA (Exponential Moving Average) Weights für Eval & Checkpoints](#sektion-18-ema-exponential-moving-average-weights-für-eval--checkpoints)
20. [Sektion 19: Lossless Checkpoint- & Optimizer-Migration (`V8 ↔ V10 ↔ V11`)](#sektion-19-lossless-checkpoint---optimizer-migration-v8--v10--v11)
21. [Sektion 20: Custom `@triton.jit` 64-Bit In-Place Softcap-Focal-CE Kernel](#sektion-20-custom-tritonjit-64-bit-in-place-softcap-focal-ce-kernel)
22. [Sektion 21: Fused Add+RMSNorm, Fused QKV-Prep & Fused Split-SwiGLU](#sektion-21-fused-addrmsnorm-fused-qkv-prep--fused-split-swiglu)
23. [Sektion 22: Zero-Atomic MoE Permute/Unpermute Autograd + 32-Bit Radix-Sort](#sektion-22-zero-atomic-moe-permuteunpermute-autograd--32-bit-radix-sort)
24. [Sektion 23: Multi-GPU FSDP2 (`fully_shard` + `DTensor`) & `torch.compile`](#sektion-23-multi-gpu-fsdp2-fully_shard--dtensor--torchcompile)
25. [Sektion 24: Async Pinned-Memory Prefetcher & Zero-Copy HF Milestone Commits](#sektion-24-async-pinned-memory-prefetcher--zero-copy-hf-milestone-commits)
26. [Sektion 25: CUDA Graphs & TorchInductor Tuning ohne Graph-Breaks](#sektion-25-cuda-graphs--torchinductor-tuning-ohne-graph-breaks)
27. [Sektion 26: Category-Bounded Deduplication (Web 1x vs. STEM/Math/CoT 3x)](#sektion-26-category-bounded-deduplication-web-1x-vs-stemmathcot-3x)
28. [Sektion 27: Multi-Stage Anti-Slop, Boilerplate & Perplexity-Outlier-Filter](#sektion-27-multi-stage-anti-slop-boilerplate--perplexity-outlier-filter)
29. [Sektion 28: 3-Phasen-Curriculum (Foundation → STEM Annealing → Long-CoT SFT)](#sektion-28-3-phasen-curriculum-foundation--stem-annealing--long-cot-sft)
30. [Sektion 29: Phase-3 Verifiable GRPO (`Group Relative Policy Optimization`)](#sektion-29-phase-3-verifiable-grpo-group-relative-policy-optimization)
31. [Sektion 30: Anti-Reward-Hacking, Length-Penalty & Format-Reward-Shaping](#sektion-30-anti-reward-hacking-length-penalty--format-reward-shaping)
32. [Sektion 31: Automatisierte Benchmark- & Halluzinations-Eval-Suite](#sektion-31-automatisierte-benchmark---halluzinations-eval-suite)
33. [Sektion 32: Inferenz-Effizienz-Design (`FP8/INT4`, GQA-KV, MTP Speculative Decoding)](#sektion-32-inferenz-effizienz-design-fp8int4-gqa-kv-mtp-speculative-decoding)
34. [Umsetzungs-Roadmap & CLI-Spezifikation](#umsetzungs-roadmap--cli-spezifikation)

---

## 1. Executive Summary & Leitprinzipien

Warum schlagen Modelle wie **DeepSeek-V3/R1**, **Qwen3**, **Kimi K2 (Moonlight)** und **Llama 4** gleich große Standard-Transformer um **30 %+ auf Reasoning-, Math- und Coding-Benchmarks** bei gleichzeitig deutlich geringeren Trainingskosten?  
Die Antwort liegt niemals in einem einzigen Trick, sondern im **Co-Design über 4 Schichten**:

1. **Daten- & Signal-Disziplin (Anti-Slop):**
   - Kein Cross-Document-Bleed (striktes **Document-Boundary Attention Masking** + **RoPE-Reset**).
   - **Kategorie-gestaffelte Deduplikation**: Web-Text maximal `1x` (verhindert Halluzinationen), hochwertige STEM-/Math-/CoT-Dokumente gezielt `2–3x` (vertieft Reasoning-Muster ohne Memorization).
   - **WSD-Schedule + Annealing**: Konstante High-LR-Phase auf breitem Wissen, gefolgt von einem fokussierten Decay auf 100 % hochdichte Math-/Code-/CoT-Daten.
2. **Effiziente Parameter- & Rechen-Architektur:**
   - **Sparse-MoE mit Shared-Expert-Isolation** (`1.76B / 438M active` bzw. `4.11B / 808M active`) + **Recurrent-Core Loops** (`1.5x` effektive Tiefe ohne zusätzliche Gewichte).
   - **GQA 4:1** + **V-Residual** + **MTP** (Multi-Token Prediction als kostenlose Trainings-Regularisierung UND späterer Speculative-Decoding-Boost).
3. **Frontier-Optimizer & Hardware-Kernels:**
   - **MuonClip-Hybrid** (~2x höhere Sample-Effizienz als reines AdamW auf 2D-Matrizen) + **QK-Clip** gegen Attention-Logit-Spikes.
   - **Triton In-Place CE**, **CUTLASS `F.grouped_mm`**, **Zero-Atomic MoE Backward** und **FSDP2 (`fully_shard`) + `torch.compile`**.
   - **Universeller NVIDIA-Dispatcher**, der auf einer alten **T4 (16 GB)** genauso sauber startet wie auf einem **8x H100 (640 GB)** oder **B200** Cluster.
4. **Verifiable RL Post-Training (GRPO):**
   - On-Policy **Group Relative Policy Optimization** ohne teures Critic-Modell, belohnt durch **deterministische Verifier** (Mathe-`\boxed{...}`-SymPy-Check + Python-Unit-Test-Sandbox).

---

## Sektion 1: Universal NVIDIA GPU Auto-Profiler (`sm_70` bis `sm_100`)

Damit `trainer_nvidia_cuda.py` auf **jeder** NVIDIA-GPU ohne manuelles Flag-Raten optimal läuft, wird beim Start (vor Modell-Allokation) ein `HardwareProfile` erstellt.

### 1.1 Compute Capability & Architektur-Erkennung
```python
major, minor = torch.cuda.get_device_capability(device)
sm = major * 10 + minor
vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
num_gpus = torch.cuda.device_count()
```

| GPU-Generation | Beispiel-GPUs | Compute Cap (`sm`) | Tensor Cores | FP8 Support | Empfohlene Precision | Attention Backend | MoE Backend |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Blackwell** | B200, GB200, RTX 5090 | `sm_100` / `sm_120` | 5th Gen | Native FP8/FP4 | `FP8` + `BF16` | FA-3 / SDPA GQA | `CUTLASS grouped_mm` |
| **Hopper** | H100, H200, GH200 | `sm_90` | 4th Gen (WGMMA) | Native FP8 | `FP8` + `BF16` | FA-3 / FA-2 SDPA | `CUTLASS grouped_mm` |
| **Ada Lovelace** | L4, L40S, RTX 4090 | `sm_89` | 4th Gen | Native FP8 | `BF16` (opt. FP8) | FA-2 SDPA GQA | `CUTLASS grouped_mm` |
| **Ampere** | A100 (40/80G), A10G, 3090 | `sm_80` / `sm_86` | 3rd Gen (TF32/BF16) | Nein | `BF16` + `TF32` | FA-2 SDPA GQA | `CUTLASS grouped_mm` |
| **Turing** | T4, RTX 2080 Ti | `sm_75` | 2nd Gen (FP16 only) | Nein | `FP16 + GradScaler` | MemEfficient / Math SDP | `Triton` / `Split-Linear` |
| **Volta** | V100 (16/32G) | `sm_70` | 1st Gen (FP16 only) | Nein | `FP16 + GradScaler` | MemEfficient / Math SDP | `Split-Linear` |

### 1.2 Interconnect-Erkennung (Single-Node NVLink vs. PCIe)
- Prüfe via `nvidia-smi topo -m` oder `torch.cuda.can_device_access_peer(0, 1)`, ob **NVLink** vorliegt:
  - **NVLink (`H100 SXM`, `A100 SXM`):** FSDP2 `reshard_after_forward=True` + aggressiver Overlap.
  - **PCIe (`L4`, `T4`, `RTX 4090`):** Größerer `grad_accum` (z. B. `4–8`), um All-Reduce/Reduce-Scatter-Frequenz über den PCIe-Bus zu senken; optional `DDP` statt `FSDP2`, wenn das Modell (`1.76B` = `3.5 GB` in BF16) komplett in die Einzel-GPU passt.

### 1.3 CPU- & RAM-Profiling
- Ermittle `os.cpu_count()` und System-RAM (`SC_PHYS_PAGES * SC_PAGE_SIZE`):
  - **High-RAM (`>= 100 GB`, z. B. Colab Pro / H100-Node):** `max_cached_shards = 4`, `queue_size = 384`, `pin_memory = True`.
  - **Low-RAM (`<= 32 GB`, z. B. Kaggle T4 / Consumer PC):** `max_cached_shards = 1`, `queue_size = 32`, `pin_memory = False` (verhindert Linux OOM-Killer).

---

## Sektion 2: Adaptive Präzisions-Hierarchie (`FP8` / `BF16` / `FP16+GradScaler`)

### 2.1 Warum `BF16` vs. `FP16` vs. `FP8`?
1. **Turing (`T4`) & Volta (`V100`):** Besitzen **keine** nativen BF16-Tensor-Cores. Software-emuliertes BF16 fällt auf langsame FP32-ALUs zurück.
   - **Regel:** Bei `sm < 80` automatisch `amp_dtype = torch.float16` aktivieren UND `torch.amp.GradScaler("cuda", enabled=True)` zuschalten!
   - Zudem muss `logit_softcap` (`30.0`) in FP32 vor dem `tanh` gerechnet werden, damit FP16 (`max = 65504`) nicht überläuft.
2. **Ampere (`A100`, `RTX 3090`) & Ada (`L4`, `4090`):**
   - `amp_dtype = torch.bfloat16`, `GradScaler` deaktiviert (`enabled=False`), `allow_tf32 = True`, `allow_bf16_reduced_precision_reduction = True`.
3. **Hopper (`H100/H200`) & Blackwell (`B200`) — DeepSeek-V3 Tile/Block-Wise FP8:**
   - Optionales Flag `--fp8-mode auto|tile|off`:
   - Lineare Schichten (außer `embed_tokens`, `lm_head`, `router`, `norms`, `v_residual_lambda`) können in **E4M3 FP8** mit **1x128 Tile-Scaling (Aktivierungen)** und **128x128 Block-Scaling (Gewichte)** gerechnet werden (wie DeepSeek-V3, vermeidet Outlier-Degradation).
   - **Master-Weights & Optimizer-States:** `m`/`v` bleiben in `BF16`/`FP32`, Router & Loss-Berechnung strikt in `FP32`.

---

## Sektion 3: Attention-Backend-Kaskade (`FA-3` / `FA-2 Native GQA` / `MemEfficient SDP`)

### 3.1 Backend-Auswahl ohne Crash-Risiko
Viele PyTorch-Builds werfen bei `inspect.signature(F.scaled_dot_product_attention)` einen Fehler (da C++ Builtin) oder unterstützen `enable_gqa=True` erst ab PyTorch 2.5+. Deshalb wird **probiert statt geraten**:
1. **Stufe 1 (Hopper/Blackwell `sm >= 90`):** Prüfe `flash_attn_interface` (`FlashAttention-3` mit `varlen` / `cu_seqlens` für perfektes Document Masking).
2. **Stufe 2 (Ampere/Ada `sm >= 80`):** Prüfe `F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)` direkt auf CUDA. Spart das 4x-`repeat_interleave` von K und V im HBM!
3. **Stufe 3 (Turing/Volta `sm < 80`):** `enable_flash_sdp(False)`, `enable_mem_efficient_sdp(True)` + explizites `k.repeat_interleave(num_kv_groups, dim=1)` (nur für kleine Batches/Seq-Lens).
4. **Stufe 4 (Block-Diagonal Document Masking):** Wenn `cu_seqlens` (oder `doc_ids`) aktiv sind:
   - Auf FA-2/FA-3: `flash_attn_varlen_func(..., cu_seqlens_q=cu_seqlens, ...)` (0 Extra-VRAM, volle O(N) Flash-Geschwindigkeit!).
   - Fallback für PyTorch SDPA: `torch.nn.attention.flex_attention` (ab PyTorch 2.5+, kompiliert BlockMask in Triton!) oder `attn_mask` mit Document-ID-Blockmaske.

---

## Sektion 4: MoE-Kernel-Fallback-Kaskade (`CUTLASS grouped_mm` / `Triton` / `Split-Linear`)

Aktuell nutzt der Trainer `F.grouped_mm` (PyTorch 2.10+). Auf älteren PyTorch-Versionen (`2.4–2.8`) oder `sm < 80` (T4/V100) ist `F.grouped_mm` ggf. nicht verfügbar oder nicht unterstützt.

### 4.1 Dreistufige MoE-Dispatch-Strategie
1. **Tier 1 — `CUTLASS F.grouped_mm` (`sm >= 80` & `hasattr(F, "grouped_mm")`):**
   - 2 Grouped-GEMMs für alle 16–64 Experten (`gate_up_w`, `down_w`), 0 CPU-GPU-Syncs, 32-bit Radix-Sort, Zero-Atomic `_MoEPermuteGather`.
2. **Tier 2 — Triton Grouped-GEMM Fallback (`_HAS_TRITON` & `sm >= 75`):**
   - Falls `F.grouped_mm` fehlt, führt ein eigener Triton-Grouped-GEMM-Kernel die Experten-Blöcke ohne Python-Loop über `range(num_experts)` aus.
3. **Tier 3 — Kompatibilitäts-Fallback (`Split-Linear`):**
   - Klassische `nn.ModuleList` + `torch.split` (auch für CPU-Verify / alte GPUs), wobei Checkpoint-Keys beim Speichern **immer** verlustfrei zwischen Tier 1/2 und Tier 3 konvertierbar bleiben!

---

## Sektion 5: Auto-VRAM-Budgeter & 5-stufiges Activation Checkpointing

Auf einer **T4 (16 GB)**, **L4 (24 GB)**, **A100 (40/80 GB)** oder **H100 (80 GB)** soll niemand mehr in einen OOM-Crash laufen.

### 5.1 Dynamische VRAM-Konfiguration (`--batch-size auto` / `--ckpt-mode auto`)
- Beim Start misst der Profiler `free_vram_gb`:
  - **`>= 70 GB` (A100-80G / H100 / B200):**
    - `1.76B`: `batch_size = 16`, `seq_len = 2048`, `ckpt_mode = "none"`, Triton CE `chunk_size = 16384`.
    - `4.11B`: `batch_size = 8`, `seq_len = 2048`, `ckpt_mode = "none"`, Triton CE `chunk_size = 16384`.
  - **`38–69 GB` (A100-40G / L40S):**
    - `4.11B`: `batch_size = 4`, `grad_accum = 2`, `ckpt_mode = "core_only"`, Triton CE `chunk_size = 8192`.
  - **`20–37 GB` (L4 / RTX 3090 / RTX 4090):**
    - `1.76B`: `batch_size = 4`, `grad_accum = 4`, `ckpt_mode = "core_only"`, Triton CE `chunk_size = 4096`.
    - `4.11B`: `batch_size = 2`, `grad_accum = 8`, `ckpt_mode = "all"`, Triton CE `chunk_size = 4096`.
  - **`14–19 GB` (T4 / V100-16G):**
    - `1.76B`: `batch_size = 2`, `grad_accum = 8`, `seq_len = 1024` (oder `2048` mit `ckpt_mode="all"`), Triton CE `chunk_size = 2048`.

### 5.2 Granulare Activation-Checkpointing-Modi
1. `none`: Maximale Geschwindigkeit (`100%` Compute-Effizienz).
2. `selective_attn`: Checkpointet nur die Attention-SoftMax/Proj-Zwischenwerte (spart ~35 % VRAM bei <5 % Overhead).
3. `core_only`: Checkpointet nur die recurrenten Core-Layer (`core_start..core_end`).
4. `all`: Checkpointet jeden Decoder-Layer.
5. **Auto-VRAM-Guard (Runtime Fallback):** Tritt während des Trainings trotzdem `torch.OutOfMemoryError` auf, wird **außerhalb** des `except`-Blocks (um Traceback-Tensor-Leaks zu verhindern) automatisch auf die nächsthöhere Speicherstufe geschaltet oder `micro_batch_size` halbiert bei verdoppeltem `grad_accum` (effektive Batch-Größe bleibt identisch!).

---

## Sektion 6: Recurrent-Core Depth-Scaling (`20→30` & `24→36` effektive Layer)

### 6.1 Warum Recurrent-Core Loops das Modell "smarter" machen
Standard-LLMs mit `1.7B` oder `4B` Parametern sind oft zu flach (`20–24` Layer) für tiefes Multi-Step-Reasoning. Mehr physische Layer kosten aber massiv VRAM und Bandbreite.
- **Lösung:** Der mittlere Block (`core_start_layer` bis `core_end_layer`, d. h. Layer `5..15` bei 20 Layern oder `6..18` bei 24 Layern) wird **`num_reasoning_loops = 2` (oder `3` beim Reasoning-Annealing)** durchlaufen.
- **Residual-Stabilisierung (`fused_loop_inject`):**
  $$h_{\text{next}} = \frac{h + \tanh(g_{\text{loop}}) \cdot h_{\text{entry}}}{\sqrt{1 + \tanh^2(g_{\text{loop}})}} + e_{\text{loop}}$$
  Durch die Normierung $\frac{1}{\sqrt{1 + g^2}}$ bleibt die Aktivierungs-Varianz über beliebig viele Loops stabil (kein Exploding Residual Stream!).
- **Adaptive Compute Upgrade (Phase 2 Test-Time / Training Loop Curriculum):**
  - Pretraining startet mit `loops = 2` (schnell), während in Phase 2 (Reasoning Annealing) optional auf `loops = 3` (`1.76B`: `20 → 40` effektive Layer!) skaliert werden kann, ohne neue Parameter hinzuzufügen.

---

## Sektion 7: DeepSeekMoE Fine-Grained Experts + Shared Expert Isolation

### 7.1 Warum feingranulare Experten + Shared Experts überlegen sind
- **Problem bei groben MoEs (z. B. 8 Experts Top-2):** Jeder Experte muss gleichzeitig Grundlagen-Grammatik *und* Fachwissen speichern → Kapazitätsverschwendung.
- **Axiom / DeepSeekMoE Prinzip:**
  1. **1 Shared Expert** ist **immer aktiv** für jedes Token und absorbiert universelles Sprach-/Syntax-Wissen.
  2. **`16` bis `64` Routed Experts (`Top-2` bis `Top-4`)** bleiben frei für reine Spezialisierung (Mathe, Python, Logik, Weltwissen, Formatierung).
- **Optimierungs-Ziel in `V11-OMEGA`:**
  - Unterstützung für `--num-experts 32 --top-k 4` bei gleichem aktivem Parameter-Budget (`~438M` bzw. `~808M`), da feingranularere Experten-Kombinationen ($\binom{32}{4} = 35.960$ Kombinationen statt $\binom{16}{2} = 120$) die Reasoning-Kapazität bei identischen FLOPs stark erhöhen.
  - `CUTLASS F.grouped_mm` skaliert problemlos bis `64` Experten ohne Launch-Overhead.

---

## Sektion 8: Auxiliary-Loss-Free Load Balancing + Mini-Z-Loss

### 8.1 Kein Router-Interferenz-Trade-Off
- **Klassischer Aux-Loss:** Zwingt den Router per Gradienten-Strafe zur Gleichverteilung → verschlechtert die Perplexity bei komplexen Prompts.
- **Axiom Auxiliary-Loss-Free Balancing (DeepSeek-V3):**
  - Für jeden Experten $e$ wird ein nicht-trainierbarer `expert_bias` $b_e \in [-0.5, 0.5]$ geführt.
  - Routing-Entscheidung (Top-K-Auswahl) nutzt `sigmoid(logits / T) + b_e`.
  - Gewichtung der Experten-Outputs nutzt **nur** das unmodifizierte `sigmoid(logits / T)` (saubere Gradienten!).
  - Nach jedem Optimizer-Step wird `b_e` über `accum_counts` nachjustiert (unterlastete Experten bekommen `+0.001` bzw. `+0.0025` bei `<25%` Durchschnittslast; überlastete `-0.001`).
- **Multi-GPU Sync der `accum_counts`:**
  - Bei DDP/FSDP2 werden `accum_counts` vor `step_bias()` per `dist.all_reduce(accum_counts, op=SUM)` über alle GPUs synchronisiert, damit alle Ranks exakt dieselben `expert_bias`-Werte behalten!
- **Mini-Z-Loss (`5e-5`):** Hält die Router-Logits im numerisch stabilen Bereich (`[-10, 10]`), ohne das Routing zu verzerren.

---

## Sektion 9: Value-Residual (`v_first`), QK-RMSNorm & Logit-Softcap

1. **Value-Residual (`v_first` Lerp):**
   - Jeder Layer $l > 0$ mischt die Value-Projektion des ersten Layers $V_0$ per lernbarem Sigmoid-Gate $\lambda_l = \sigma(\text{v\_residual\_lambda}_l)$ in das aktuelle $V_l$:
     $$V_l' = \text{lerp}(V_0, V_l, \lambda_l)$$
   - **Effekt:** Niedrige Token-Identitäts-Features bleiben bis in die tiefsten Reasoning-Layer verlustfrei abrufbar (verhindert "Lost in the Middle" und stärkt Copy/Retrieval-Genauigkeit).
2. **QK-RMSNorm:**
   - Normalisiert $Q$ und $K$ pro Head vor RoPE. Verhindert Attention-Entropy-Collapse bei hohen Learning Rates und langen Sequenzen.
3. **Logit-Softcap (`30.0`):**
   - $\text{logits}_{\text{cap}} = 30 \cdot \tanh(\text{logits} / 30)$ stabilisiert die Cross-Entropy gegen extreme Logits, besonders wichtig bei `152,064` Vocab-Größe.

---

## Sektion 10: Multi-Token Prediction (`MTP`) & Stochastic Strided MTP

### 10.1 Training-Effekt
- Neben dem Standard-Next-Token-Loss ($t+1$, Gewicht `1.0`) sagt ein leichter `mtp_proj`-Head (RMSNorm + Linear) das übernächste Token ($t+2$, Gewicht `0.20`) voraus.
- Zwingt das Hidden-State-Representation-Learning dazu, **mehrere Schritte vorauszuplanen** (entscheidend für Code-Struktur und mathematische Herleitungen).

### 10.2 Stochastic Strided MTP (`--mtp-stride 4`)
- Da `vocab_size = 152,064`, kostet eine volle Vocab-Projektion `~195M` Params × `seq_len`.
- Bei `--mtp-stride 4` wird pro Batch zufällig ein Offset `off ∈ {0, 1, 2, 3}` gewählt und `loss_t2` auf 25 % der Positionen berechnet (`h[:, off::4, :]`).
- **Mathematisch erwartungstreuer Gradient** zum vollen MTP-Loss, aber **75 % weniger Compute & VRAM** für den `t+2` Vocab-Head!
- **Wichtig für Phase 2 / Eval:** Im Annealing oder bei `--mtp-stride 1` kann wieder voller Dense-MTP gefahren werden.

---

## Sektion 11: Block-Diagonal Document Attention Masking & RoPE-Position-Reset

> **KRITISCHER ANTI-HALLUZINATIONS-FIX:**  
> Das bisherige Packing hat Dokumente hintereinandergehängt, ohne Attention und RoPE an Dokumentgrenzen zurückzusetzen. Dadurch "halluzinierte" das Modell Fakten aus Dokument A in Dokument B.

### 11.1 Implementierungs-Design in `V11-OMEGA`
1. **Streamer (`async_pinned_batch_stream`):**
   - Jedes Dokument endet zwingend mit `<|endoftext|>` (`eos_id`).
   - Zusätzlich liefert der Streamer ein `cu_seqlens` (oder `doc_ids` Tensor `[B, S]` mit `int32` Dokument-ID pro Token) mit!
2. **RoPE Position-Reset (`position_ids`):**
   - An jeder Dokumentgrenze (`token == eos_id`) startet `position_ids` wieder bei `0, 1, 2, ...` statt weiter bis `2047` hochzuzählen!
   - `RotaryEmbedding.forward(x, position_ids)` indexiert `cos_cached[position_ids]` und `sin_cached[position_ids]`.
3. **Block-Diagonal Causal Attention:**
   - **Auf Hopper/Ampere mit `flash_attn_varlen_func`:** Verarbeitet den gepackten Batch direkt als variable-length Sequenzen via `cu_seqlens` (0 % Padding, **0 % Cross-Document-Leakage**, 100 % FlashAttention-Speed!).
   - **Auf PyTorch `flex_attention` (PyTorch 2.5+):** `score_mod` / `mask_mod`: `(q_idx >= kv_idx) & (doc_id[q_idx] == doc_id[kv_idx])` → kompiliert automatisch zu einem schnellen Triton-Kernel!
   - **Fallback (`sm < 80`):** 4D-Bool-Maske `(causal & same_doc)` für `SDPA`.

---

## Sektion 12: YaRN / Dynamic NTK Context Extension (`2K → 8K → 32K → 64K`)

- **Pretraining Phase 1:** `seq_len = 2048` oder `4096` (`rope_theta = 1,000,000`) für maximalen Token-Durchsatz.
- **Context-Extension Phase:** Ab Phase 2 wird `rope_theta` per **YaRN (Yet another RoPE extensioN)** oder **ABF (Adjusted Base Frequency)** auf `5,000,000` angehoben (`seq_len = 8192 → 32768`), mit dynamischer `RotaryEmbedding`-Cache-Erweiterung ohne Checkpoint-Bruch.
- Ermöglicht langes `<thought>...</thought>`-Reasoning (bis zu `8K–16K` Reasoning-Tokens) in Phase 3 (GRPO)!

---

## Sektion 13: MuonClip-Hybrid Optimizer (Newton-Schulz + RMS-Scaling + QK-Clip)

Basierend auf den Erkenntnissen von **Moonshot AI (Moonlight & Kimi K2)** liefert **Muon** auf 2D-Hidden-Matrizen eine **~2x bessere Sample-Effizienz** als AdamW. Reines Muon hat jedoch 2 Probleme beim Skalieren: (1) Weight-Magnitude-Drift und (2) explodierende Attention-Logits.

### 13.1 Hybrid-Parameter-Partitionierung
- **Gruppe A — `MuonClip` (alle 2D-Hidden-Gewichtsmatrizen):**
  - `qkv_proj.weight`, `o_proj.weight`, `shared_expert.gate_up_proj.weight`, `shared_expert.down_proj.weight`, `mtp_proj`.
  - Für 3D-MoE-Tensoren (`gate_up_w` `[E, H, 2I]`, `down_w` `[E, I, H]`): Newton-Schulz Orthogonalisierung **pro Experte** (`batched 3D Newton-Schulz` auf `[E, M, N]`, extrem schnell auf Tensor Cores!).
- **Gruppe B — `Fused AdamW` (1D-Vektoren, Embeddings, Router, Norms):**
  - `embed_tokens.weight` / `lm_head.weight`, `RMSNorm.weight`, `router.weight`, `loop_embeddings`, `loop_gate`, `v_residual_lambda`.

### 13.2 Die 3 Moonlight/Kimi-K2-Stabilisatoren in `MuonClip`
1. **5-Step Newton-Schulz Orthogonalisierung (in BF16 auf GPU):**
   - Approximation von $U V^\top$ der Momentum-Matrix $G_t$ mit Koeffizienten $(a=3.4445, b=-4.7750, c=2.0315)$ für schnelle Konvergenz ohne SVD.
2. **Consistent RMS Update Scaling + Decoupled Weight Decay:**
   - Skaliere jedes 2D-Update mit $0.2 \cdot \sqrt{\max(n_{\text{out}}, n_{\text{in}})}$ (Moonlight-Formel), damit Muon exakt denselben Update-RMS wie AdamW hat → **dieselbe LR (`1e-4` – `3e-4`) funktioniert für beide Gruppen!**
   - Decoupled Weight Decay (`wd = 0.1`) verhindert unkontrolliertes Gewichtswachstum über 50B–200B+ Tokens.
3. **QK-Clip (Kimi K2 Fix gegen Attention-Explosion):**
   - Überwache $\max(Q K^\top / \sqrt{d})$ pro Layer/Head. Übersteigt der maximale Attention-Logit einen Schwellenwert $\tau$ (z. B. `100.0`), werden $W_Q$ und $W_K$ sanft mit $\gamma = \sqrt{\tau / S_{\max}}$ herunterskaliert, bevor der Gradient explodiert.
4. **Optimizer-Switch-Flag (`--optimizer adamw|muonclip`):** Ermöglicht nahtlose A/B-Ablations am `1.76B`-Testbed!

---

## Sektion 14: WSD (Warmup-Stable-Decay) LR-Schedule & Mid-Training Branching

- **Warmup (`warmup_steps = 500–2000`):** Linear von `0` auf `max_lr`.
- **Stable Phase (`~80%` der Steps):** Konstante `max_lr` auf breitem Pretraining-Mix.
  - **Riesiger Vorteil:** Jeder Checkpoint in der Stable-Phase kann jederzeit abgezweigt ("branched") werden, um eine neue Datenmischung oder einen Annealing-Run zu testen, **ohne** das Haupttraining neu von Step 0 zu starten!
- **Decay / Annealing Phase (letzte `15–20%` der Steps):**
  - Cosine- oder `1 - sqrt(t)`-Decay auf `min_lr = 0.05 * max_lr` (oder `0.0`), während gleichzeitig die Datenmischung auf **kuratiertes STEM / Math / Code / CoT** umgeschaltet wird.

---

## Sektion 15: Foreach Zero-Copy Gradient Centralization & Adaptive Clipping

1. **Zero-Copy Foreach Gradient Centralization:**
   - Zentriert Core-Dense-Gewichtsgradienten (`g -= g.mean(dim=1, keepdim=True)`) per `torch._foreach_sub_` (kein `torch.stack`, minimaler Kernel-Overhead, alle 2 Steps).
2. **Foreach Global Norm Clipping (`max_norm = 0.8`):**
   - Schützt gegen Daten-Outlier-Spikes, kombiniert mit `torch.isfinite(grad_norm)`-Guard (überspringt korrupte Steps ohne Gewichtszerstörung).
3. **Optionales Z-Spike-Skipping (Olmo-2-Trick):**
   - Wenn `T1-Loss > 2.5 * ema_t1_loss` nach Step `1000`, wird der Batch automatisch als Outlier geloggt und optional übersprungen, statt einen Gradient-Spike ins Momentum zu brennen.

---

## Sektion 16: Router-Entropy & Dead-Expert Telemetry + Auto-Recovery

- Alle `log_every` Steps werden neben Loss/Grad/Speed auch **MoE-Gesundheitsmetriken** (kostenlos aus `accum_counts` auf CPU) geloggt:
  - **Min/Max Expert Load Ratio** (Ideal: `0.7x – 1.3x` des Durchschnitts).
  - **Dead Experts Count** (Experten mit `< 5%` Durchschnittslast).
  - **Router Entropy** (verhindert stilles Kollabieren auf 2 von 16 Experten).
- Logging direkt nach **Console + W&B (`wandb.log`)** (optional `--wandb-project`).

---

## Sektion 17: Selective Token Loss Weighting (Rho-1 / CoT / Self-Correction)

Anstatt jedes Token gleich zu behandeln (inkl. Prompt-Boilerplate und trivialer Stoppwörter):
1. **Bereinigte Struktur-Boosts:**
   - ChatML-Prompt-Tokens (`<|im_start|>user ... <|im_start|>assistant`): `0.02` (kein Auswendiglernen der User-Frage).
   - `<thought>...</thought>` / `<think>...</think>`: `2.0x`.
   - `\boxed{...}` (Finale Mathe-Antwort): `2.5x`.
   - Self-Correction-Marker (`wait,`, `let me check`, `alternatively`, `correction:`): `1.6x`.
   - Echte Code-Strukturen (nur Zeilenanfang/Syntax `def `, `class `, `import `, `return `, `for ... in `): `1.4x` (kein `"for example"` False-Positive!).
2. **Optionales Rho-1 Excess-Loss Weighting (`--rho1-filter`):**
   - Top-`70%` Tokens nach Modell-Unsicherheit / Loss erhalten volles Gewicht, extrem triviale Boilerplate-Tokens (`loss < 0.15`) werden auf `0.25x` gedämpft → mehr Gradientenbudget für schweres Reasoning!

---

## Sektion 18: EMA (Exponential Moving Average) Weights für Eval & Checkpoints

- Nach jedem Optimizer-Step (oder alle 10 Steps für geringen Overhead) wird optional eine CPU-/GPU-EMA-Kopie der Modellgewichte gepflegt (`decay = 0.999` oder `0.9995`).
- Für **Evaluierungen (`mini_math_acc`, `val_loss`)** und finale Release-Checkpoints liefert EMA typischerweise **-0.03 bis -0.08 niedrigeren Validation-Loss** ohne zusätzliches Compute!

---

## Sektion 19: Lossless Checkpoint- & Optimizer-Migration (`V8 ↔ V10 ↔ V11`)

- **Universelles Export-Format (`ckpt["model"]`):**
  - Gewichte werden beim Snapshot stets V8-kompatibel (entpackte `q_proj/k_proj/v_proj`, `experts.{e}.*`) in `bfloat16` auf CPU exportiert → jedes alte Eval- oder Inference-Skript kann jeden Checkpoint laden.
- **Native Fast-Resume + Optimizer-State-Migration:**
  - `axiom_latest.pt` speichert den Optimizer-State (`AdamW` oder `MuonClip`) mit sauberer `sanitize_optimizer_state()`-Prüfung (Tensor-Shapes, Dtypes, `step`-Device für `fused=True`).
  - Bei Wechsel zwischen Single-GPU und FSDP2 (`torch.distributed.checkpoint` / `get_model_state_dict`) wird ein verlustfreier State-Adapter bereitgestellt.

---

## Sektion 20: Custom `@triton.jit` 64-Bit In-Place Softcap-Focal-CE Kernel

- **Das Bottleneck:** Bei `vocab_size = 152,064` und `N = 16,384` Tokens würde ein Standard-FP32-Logit-Tensor `16384 × 152064 × 4 B = 9.96 GB` VRAM pro Forward+Backward fressen (plus `tanh`, `log_softmax`, `exp`, `scatter_add_` Allocations = **~40–80 GB HBM-Traffic/Step**).
- **Hyperion-Lösung (bereits verifiziert mit `0.00e+00` Loss-Diff & `9.09e-13` Grad-Diff):**
  1. `F.linear(h_c, weight)` erzeugt **nur einen** `BF16` Logit-Buffer (`chunk_size` auto-skaliert: `16384` auf 80GB, `8192` auf 40GB, `4096` auf 24GB, `2048` auf 16GB).
  2. `_softcap_focal_ce_inplace_kernel` nutzt **64-Bit-Pointer-Arithmetik** (`row.to(tl.int64) * stride_lm.to(tl.int64)` — kritisch ab `N * V > 2^31`!), berechnet Online-Safe-Softmax + Softcap + Focal-Modulator im SRAM und **überschreibt `logits_bf16` in-place mit `grad_logits`**.
  3. `grad_h` und `grad_w` werden direkt über `torch.matmul` berechnet; bei `N <= chunk_size` komplett ohne `zeros_like(weight)` und im `backward()` in-place (`grad_h.mul_(g)`).

---

## Sektion 21: Fused Add+RMSNorm, Fused QKV-Prep & Fused Split-SwiGLU

Jeder separate PyTorch-Op auf kleinen Aktivierungen kostet `5–15 µs` CUDA-Kernel-Launch + einen vollen HBM-Read/Write-Roundtrip.
- **Fusion 1 — `fused_add_rmsnorm`:** Verschmilzt Residual-Add + FP32-RMSNorm + BF16-Cast in einem Triton-Kernel.
- **Fusion 2 — `fused_qkv_prep_full`:** Verschmilzt `qkv.split` + `view/transpose` + `Q/K RMSNorm` + `RoPE` + `v_first lerp` in einem einzigen kompilierten Graphen.
- **Fusion 3 — `fused_split_swiglu`:** Verschmilzt `chunk(2, dim=-1)` + `F.silu(gate) * up`.
- **Effekt:** Spart **>400 Kernel-Launches pro Step** über 24 Layer + 12 Loop-Layer.

---

## Sektion 22: Zero-Atomic MoE Permute/Unpermute Autograd + 32-Bit Radix-Sort

- **Problem:** Standard-MoE nutzt `index_add_` im Forward und `index_add_` im Backward → auf `BF16` erzeugt das ~1,5 Milliarden langsame Hardware-Atomics pro Step.
- **Lösung:**
  - `flat_indices.to(torch.int32)` für doppelt so schnellen 32-Bit Radix-Sort.
  - `_MoEPermuteGather(torch.autograd.Function)`: Forward macht `index_select`, Backward nutzt `inv_perm` für einen **coalesced Gather + `.view(-1, top_k, H).sum(dim=1)`** (`0` Atomics in Forward UND Backward, mathematisch `0.0` Diff!).
  - `fused_moe_combine_res` verschmilzt Experten-Gewichtung + Unpermute + `shared_out` + `residual_add` in einem Kernel.

---

## Sektion 23: Multi-GPU FSDP2 (`fully_shard` + `DTensor`) & `torch.compile`

Für Prime Intellect **4x / 8x H100** (und Multi-GPU A100/L4) braucht `trainer_nvidia_cuda.py` erstklassigen Multi-GPU-Support:
1. **Launch via `torchrun --nproc_per_node=N`:**
   - Erkennt `WORLD_SIZE > 1` automatisch über `os.environ.get("LOCAL_RANK")`.
   - `dist.init_process_group("nccl")` + `torch.cuda.set_device(local_rank)`.
2. **Sharding-Strategie-Auswahl:**
   - **Small Model (`1.76B`) auf 8x H100 (`80GB`):** `DDP` (oder `FSDP2` mit `NO_SHARD` / `HSDP`) für minimalen All-Gather-Overhead.
   - **Medium/Large Model (`4.11B` & `30B`) auf 8x H100:** **PyTorch FSDP2 (`fully_shard`)** bottom-up auf jeden `AxiomDecoderLayer` + Root `AxiomMoEForCausalLM`.
   - `DTensor`-basiertes Per-Parameter-Sharding ist **voll kompatibel mit `torch.compile`**!
3. **Distributed Data Sharding:**
   - Jeder Rank `r` von `W` Ranks verarbeitet deterministisch nur Zeilen/Batches mit `(global_doc_idx % W) == r` (0 % Daten-Duplikation über GPUs!).
4. **Master-Only Logging & HF Checkpointing:**
   - Nur `rank == 0` schreibt `train.log`, loggt nach W&B und lädt Checkpoints nach Hugging Face hoch (bei FSDP2 per `get_model_state_dict(..., full_state_dict=True)` auf Rank 0 eingesammelt).

---

## Sektion 24: Async Pinned-Memory Prefetcher & Zero-Copy HF Milestone Commits

- **CPU-Data-Pipeline darf niemals die GPU warten lassen:**
  - `InMemoryShardPrefetcher` entpackt bis zu `4` `.jsonl.gz`-Shards asynchron im Hintergrund in den RAM.
  - Rust-paralleler `AutoTokenizer(..., return_offsets_mapping=True)` in `128`-Dokument-Batches.
  - `queue.Queue(maxsize=384)` gefüllt mit `pin_memory()`-Tensoren + `non_blocking=True` H2D-Transfer über Copy-Engine.
- **Zero-Copy HF Milestone Commits:**
  - Normale Checkpoints (`axiom_latest.pt`) laden einmal per `hf_call_with_retry(api.upload_file)` hoch.
  - Meilensteine (`checkpoints/axiom_step_XXXXXX.pt`) werden via `CommitOperationCopy(src_path_in_repo="axiom_latest.pt", path_in_repo=m_name)` in **1–2 Sekunden serverseitig auf HF kopiert** (spart 25 GB doppelten Upload pro Meilenstein!).
- **Crash-Proof Supervisor + `SIGTERM`/`SIGINT`-Handler:**
  - Fängt Preemption/Interrupts ab, speichert den aktuellen Step synchron nach HF, und startet bei transienten Fehlern automatisch vom letzten Checkpoint neu.

---

## Sektion 25: CUDA Graphs & TorchInductor Tuning ohne Graph-Breaks

- **Problem mit `torch.compile` auf MoE:** Dynamische Experten-Token-Zahlen (`offs`) und `random.randrange` in `forward()` können Graph-Breaks oder Recompilations auslösen.
- **Lösung in `V11-OMEGA`:**
  1. `off` für `mtp_stride` wird außerhalb von kompilierten Subfunktionen als reiner Python-Integer übergeben (keine Graph-Breaks).
  2. Alle hot-path Subfunktionen (`fused_qkv_prep_full`, `fused_add_rmsnorm`, `fused_moe_permute_indices`, `fused_moe_combine_res`, `fused_router_select`, `fused_loop_inject`) sind bereits mit `dynamic=True` kompiliert.
  3. **Full-Block `torch.compile`:** Sobald `F.grouped_mm` + `_softcap_focal_ce_inplace_kernel` als `torch.library.custom_op` registriert sind, kann der **gesamte `AxiomDecoderLayer`** ohne einen einzigen Graph-Break mit `torch.compile(fullgraph=False)` kompiliert werden!

---

## Sektion 26: Category-Bounded Deduplication (Web 1x vs. STEM/Math/CoT 3x)

> **Warum das für +30 % Qualität & Halluzinations-Freiheit entscheidend ist:**  
> - `0x` Wiederholung aller Daten = Wertvolle Mathe-/Reasoning-Aufgaben werden nur 1x gesehen → schwache Generalisierung.  
> - Unbegrenzte Wiederholung = Überanpassung, Memorization & **Halluzinationen**.

### 26.1 Gestaffeltes Duplikat-Budget (`Bounded Deduplication`)
- **Hash-Normalisierung:** Statt `hash(raw_line)` wird `xxhash` / `blake2b(64-bit)` auf normalisiertem Text (`whitespace-collapsed`, lowercase-trimmed) berechnet.
- **Kategorie-Limits:**
  - `Web / News / General / Cosmopedia`: **`max_dups = 1`** (strikt einzigartig).
  - `High-Signal STEM / Math / Code / CoT` (`<thought>`, `\boxed{`, `\frac`, `Theorem`, `def `, `class `): **`max_dups = 3`**.
- **Speichereffizienz:** Statt unbegrenztem Python-`dict` (das bei `50B+` Tokens RAM frisst) wird ein **4-Bit Counting Bloom Filter** (oder LRU-gestützter `uint8` Hash-Ringpuffer für 20M Dokumente = nur `~160 MB` RAM!) eingesetzt.

---

## Sektion 27: Multi-Stage Anti-Slop, Boilerplate & Perplexity-Outlier-Filter

Vor der Tokenisierung durchläuft jedes Dokument einen schnellen `O(N)`-Qualitäts-Gate:
1. **Längen- & Informationsdichte-Check:** Verwirft Dokumente `< 120` Zeichen oder mit `< 55 %` alphanumerischen/Code-Zeichen.
2. **N-Gramm- & Zeilen-Repetition-Filter:** Verwirft Dokumente mit `unique_lines / total_lines < 0.60` (bei `>= 8` Zeilen) oder exzessiven 5-Gramm-Wiederholungen (SEO-Spam, kaputte Scraper-Loops).
3. **Boilerplate- & Cookie-Banner-Filter:** Erkennt typische Web-Slop-Marker (`"enable javascript"`, `"accept all cookies"`, `"subscribe to read"`, `"404 not found"`) und filtert sie vor dem Training aus.

---

## Sektion 28: 3-Phasen-Curriculum (Foundation → STEM Annealing → Long-CoT SFT)

Statt alle Daten über die gesamte Laufzeit flach zu mischen:

| Phase | Anteil Compute / Tokens | LR-Verlauf (WSD) | Daten-Mischung | Ziel |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Foundation** | `~65 %` | Warmup → **Stable `max_lr`** | 55 % `fineweb_edu` + `dclm`, 20 % `cosmopedia`, 15 % `finemath` + `open_web_math`, 10 % Code | Breites Weltwissen, Sprache, Syntax |
| **Phase 2: STEM Annealing** | `~20 %` | **Decay** (`max_lr → 0.05 * max_lr`) | 50 % `finemath` / `open_web_math`, 30 % Clean Python/Code, 20 % Synthetisches `<thought>` CoT | Tiefe Logik- & Mathe-Verankerung |
| **Phase 3: Long-CoT SFT + GRPO** | `~15 %` | Niedrige RL/SFT-LR (`1e-5 → 2e-6`) | Verifizierte `<thought>...\boxed{...}` & Python-Unit-Test-Prompts | **+30 % Reasoning & Self-Correction** |

---

## Sektion 29: Phase-3 Verifiable GRPO (`Group Relative Policy Optimization`)

Das Herzstück von DeepSeek-R1-Zero, implementiert als eigenes Modul `grpo_trainer.py` (oder `--mode grpo` in `trainer_nvidia_cuda.py`):

### 29.1 Warum GRPO ohne Critic-Netzwerk?
- Klassisches PPO braucht ein zweites 4B-Value-Modell im VRAM.
- **GRPO** samplet pro Prompt $q$ eine Gruppe von $G$ Antworten $\{o_1, \dots, o_G\}$ (z. B. $G = 8$ oder $16$) aus $\pi_{\theta_{\text{old}}}$.
- Jede Antwort $o_i$ erhält einen deterministischen Reward $r_i$.
- Der relative Advantage wird direkt innerhalb der Gruppe normiert:
  $$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + 10^{-6}}$$
- **Loss:** Clipped Surrogate Objective + `KL(π_θ || π_ref)` Penalty ($\beta_{\text{KL}} = 0.01 - 0.04$).

### 29.2 Deterministische Verifier (Kein LLM-as-a-Judge-Slop!)
1. **Math Verifier:** Extrahiert `\boxed{...}` und prüft symbolische Äquivalenz via `sympy` / `math_verify` (`Reward = 1.0` bei korrekt, `0.0` bei falsch).
2. **Code Verifier:** Führt generierten Python-Code in einem zeit- & speicherbegrenzten Subprocess-Sandbox gegen echte Unit-Tests aus (`Reward = 1.0` wenn alle Tests bestehen).
3. **Format Verifier:** Prüft saubere `<thought>...</thought>` Struktur vor der finalen Antwort (`+0.15` Bonus nur wenn Format korrekt, nie höher als Korrektheits-Reward!).

---

## Sektion 30: Anti-Reward-Hacking, Length-Penalty & Format-Reward-Shaping

- **Problem 1 — Length Explosion / Endlos-Monologe:** Ohne Begrenzung lernt GRPO manchmal, endlose Wiederholungen zu generieren.
  - *Lösung:* Soft Cosine Length Penalty ab `75 %` von `max_gen_len` + sofortige `0.0`-Strafe bei N-Gramm-Looping innerhalb von `<thought>`.
- **Problem 2 — Format Gaming:** Modell schreibt perfektes `<thought>...</thought>`, rät aber die Antwort.
  - *Lösung:* Format-Reward (`0.15`) wird **nur** oder **gedeckelt** vergeben, während `Correctness = 1.0` dominiert; nach den ersten 500 GRPO-Steps wird Format-Reward auf `0.05` abgesenkt.
- **Problem 3 — KL-Collapse:** $\beta_{\text{KL}}$-Constraint verhindert, dass die Policy ihre Sprachqualität verliert.

---

## Sektion 31: Automatisierte Benchmark- & Halluzinations-Eval-Suite

Jeder `1,000`- oder `2,500`-Step-Meilenstein wird automatisch auf einem festen, **nicht im Training enthaltenen** Held-out-Set evaluiert und nach W&B geloggt:
1. **Perplexity-Tracking:** `val/fineweb_edu_ppl`, `val/finemath_ppl`, `val/python_code_ppl`.
2. **Deterministic Reasoning Benchmarks:** `GSM8K` (Subset/Full), `MATH-500` (Level 1–5), `HumanEval` / `MBPP` (Pass@1).
3. **Hallucination & Truthfulness Probe:**
   - **Document-Bleed Check:** Prüft nach EOS-Tokens auf kontextfremde Fakten.
   - **Unanswerable / Abstention Check:** Misst, ob das Modell bei unlösbaren Fangfragen sauber ablehnt statt zu halluzinieren.

---

## Sektion 32: Inferenz-Effizienz-Design (`FP8/INT4`, GQA-KV, MTP Speculative Decoding)

Ein smartes Modell muss am Ende auch **billig und blitzschnell in der Inferenz** sein:
1. **Aktive Parameter:**
   - `Axiom-1.76B`: Nur **`438M` aktive Parameter/Token** (läuft selbst auf Laptop-GPUs / Edge-Devices mit >100 tok/s!).
   - `Axiom-4.11B`: Nur **`808M` aktive Parameter/Token** (schneller als ein 1B-Dense-Modell bei 4B-MoE-Kapazität!).
2. **4x kleinerer KV-Cache durch GQA 4:1:** `16` Query-Heads teilen sich `4` KV-Heads → 75 % weniger KV-Cache-VRAM bei langen 32K-CoT-Kontexten.
3. **Eingebautes MTP Speculative Decoding:** Der trainierte `mtp_proj`-Head sagt $t+2$ gratis voraus und dient als **Self-Drafting-Head** für **1.8x–2.4x schnellere Token-Generierung** ohne separates Draft-Modell.
4. **Export-Bridge:** Ein Konverter-Skript exportiert `axiom_latest.pt` direkt in ein **HuggingFace `transformers` / `vLLM` / `SGLang` / `GGUF`** kompatibles Format inkl. `FP8`/`AWQ`-Quantisierung.

---

## Umsetzungs-Roadmap & CLI-Spezifikation

### Schrittfolge (nach Prime-Intellect-Freigabe & Review dieses Plans)
1. **Phase A (Engine-Upgrade in `src/train/trainer_nvidia_cuda.py`):**
   - Einbau von `HardwareProfile` (`sm_70..sm_100` inkl. `FP16+GradScaler` für T4/V100), **Document-Boundary Masking + RoPE-Reset**, **MuonClip-Hybrid**, **FSDP2 (`torchrun`)**, **4-Bit Counting Dedup** und **EMA + Router-Telemetry**.
2. **Phase B (`1.76B / 438M active` Validierungs-Run — ~500 H100h):**
   - Clean Pretraining (`WSD`) + STEM-Annealing + A/B-Eval (`MuonClip` vs `AdamW`, `Document Masking` vs `Unmasked`).
   - Code-Freeze nach erfolgreichem Benchmark-Nachweis!
3. **Phase C (`4.11B / 808M active` Clean Master-Run — ~750 H100h):**
   - Sauberes Training **from scratch** mit eingefrorenem V11-OMEGA-Code (ohne Altlasten des alten Step-70k-Runs).
4. **Phase D (Verifiable GRPO Post-Training — ~250 H100h):**
   - Math (`\boxed{...}`) & Python-Unit-Test RL-Training → Release auf Hugging Face & GitHub unter Apache 2.0 / MIT.

### Geplante neue CLI-Flags (`V11-OMEGA`)
```bash
torchrun --nproc_per_node=8 src/train/trainer_nvidia_cuda.py \
  --total-params-b 1.7 --active-params-m 400.0 \
  --precision auto \                  # auto | fp8 | bf16 | fp16
  --distributed auto \                # auto | none | ddp | fsdp2
  --optimizer muonclip \              # muonclip | adamw
  --qk-clip-tau 100.0 \               # Kimi-K2 Attention-Logit-Clip
  --doc-masking \                     # Block-diagonal attention + RoPE reset
  --lr-schedule wsd --decay-frac 0.20 \
  --max-web-dups 1 --max-stem-dups 3 \
  --ema-decay 0.9995 \
  --rho1-filter \
  --wandb-project finnytech-axiom
```


---

## Teil II: Detaillierte Implementierungs-Blueprints & Spezifikationen

### Anhang A: Universal NVIDIA GPU Auto-Profiler (`HardwareProfile`) — Vollständige Logik

Damit `trainer_nvidia_cuda.py` auf jeder NVIDIA-GPU (von einer alten `T4 16GB` oder `V100 16GB` bis zu `8x H100 80GB` oder `B200 192GB`) beim ersten Start fehlerfrei, schnell und ohne OOM-Crashes anläuft, wird folgende `HardwareProfile`-Erkennung vor der Modell-Allokation ausgeführt:

```python
@dataclass
class HardwareProfile:
    device_name: str
    sm: int                      # e.g. 70 (V100), 75 (T4), 80 (A100), 89 (L4/4090), 90 (H100), 100 (B200)
    vram_gb: float
    sys_ram_gb: float
    num_gpus: int
    has_nvlink: bool
    precision: str               # "fp8" | "bf16" | "fp16"
    amp_dtype: torch.dtype       # torch.bfloat16 | torch.float16
    use_grad_scaler: bool        # True for sm < 80 (T4/V100)
    attn_backend: str            # "fa3_varlen" | "fa2_varlen" | "sdpa_gqa" | "flex_attn" | "mem_efficient"
    moe_backend: str             # "grouped_mm" | "triton_grouped" | "split_linear"
    triton_ce_chunk: int         # 16384 (80G+) | 8192 (40G+) | 4096 (24G+) | 2048 (16G)
    rec_batch_size: int
    rec_grad_accum: int
    rec_ckpt_mode: str           # "none" | "selective_attn" | "core_only" | "all"
    max_cached_shards: int
    prefetch_queue_size: int
    pin_memory: bool
```

#### A.1 Entscheidungsregeln pro GPU-Klasse

1. **Volta (`sm == 70`, z. B. V100 16GB / 32GB) & Turing (`sm == 75`, z. B. T4 16GB / RTX 2080 Ti):**
   - `amp_dtype = torch.float16`, `use_grad_scaler = True`.
   - `allow_tf32 = False` (Hardware hat kein TF32).
   - `attn_backend = "mem_efficient"` (FlashAttention-2 benötigt `sm >= 80`).
   - `moe_backend = "triton_grouped"` (wenn Triton aktiv, sonst `"split_linear"`).
   - `triton_ce_chunk = 2048` (auf 16GB) bzw. `4096` (auf 32GB).
   - `rec_ckpt_mode = "all"` bei `4.11B`, `"core_only"` bei `1.76B`.
   - `batch_size = 2`, `grad_accum = 8` (auf 16GB VRAM).

2. **Ampere (`sm == 80` A100-40G/80G, `sm == 86` A10G / RTX 3090):**
   - `amp_dtype = torch.bfloat16`, `use_grad_scaler = False`.
   - `allow_tf32 = True`, `allow_bf16_reduced_precision_reduction = True`.
   - `attn_backend`: `"fa2_varlen"` falls `flash_attn` installiert, sonst `"sdpa_gqa"` (oder `"flex_attn"` für Document Masking).
   - `moe_backend = "grouped_mm"` (falls PyTorch `F.grouped_mm` vorhanden).
   - **A100-80GB (`vram_gb >= 70`):** `triton_ce_chunk = 16384`, `ckpt_mode = "none"`, `batch_size = 8` (`4.11B`) bzw. `16` (`1.76B`).
   - **A100-40GB (`36 <= vram_gb < 70`):** `triton_ce_chunk = 8192`, `ckpt_mode = "core_only"`, `batch_size = 4`, `grad_accum = 2`.
   - **RTX 3090 / A10G (`20 <= vram_gb < 36`):** `triton_ce_chunk = 4096`, `ckpt_mode = "all"` (`4.11B`) bzw. `"core_only"` (`1.76B`), `batch_size = 2..4`.

3. **Ada Lovelace (`sm == 89`, z. B. L4 24GB, L40S 48GB, RTX 4090 24GB):**
   - `amp_dtype = torch.bfloat16` (optional `--precision fp8` über TransformerEngine/torchao auf L40S/4090).
   - `attn_backend`: `"fa2_varlen"` / `"sdpa_gqa"`.
   - `moe_backend = "grouped_mm"`.
   - **L4 / RTX 4090 (24GB):** `triton_ce_chunk = 4096`, `1.76B` mit `batch_size = 4, grad_accum = 4, ckpt_mode = "core_only"`.
   - **L40S (48GB):** `triton_ce_chunk = 8192`, `4.11B` mit `batch_size = 6, grad_accum = 2, ckpt_mode = "core_only"`.

4. **Hopper (`sm == 90`, H100/H200 80GB/141GB) & Blackwell (`sm >= 100`, B200 192GB):**
   - `amp_dtype = torch.bfloat16` + optional `--precision fp8` (Tile-Wise 1x128 / Block-Wise 128x128 FP8-GEMMs).
   - `attn_backend`: `"fa3_varlen"` (Hopper WGMMA + TMA Async Copy) -> Fallback `"fa2_varlen"` -> `"sdpa_gqa"`.
   - `moe_backend = "grouped_mm"`.
   - `triton_ce_chunk = 16384` (auf B200/H200 `32768`).
   - `ckpt_mode = "none"`, `batch_size = 12..24` (`1.76B`) bzw. `8..16` (`4.11B`) pro GPU!

#### A.2 FP16-Schutz für ältere GPUs (`T4` / `V100`)
Da `float16` einen maximalen Exponenten bis `65504` besitzt (im Gegensatz zu `bfloat16` bis `3.39e38`):
- In `RMSNorm`: Eingabe immer `.float()` vor `pow(2).mean()` und `rsqrt()`.
- In `AxiomAttention`: `v_residual_lambda` und `loop_gate` bleiben Parameter in `fp32` (oder `cast(fp32)` vor `sigmoid`/`tanh`).
- In `FusedLinearSoftcapCE`: `raw * inv_cap` und `tanh` im Triton-Kernel laufen bereits vollständig in `tl.float32` — nur das Zurückschreiben in `Logits_ptr` nutzt `grad.to(Logits_ptr.dtype.element_ty)` (dynamisch `bf16` oder `fp16`!).
- **GradScaler-Integration:**
  ```python
  scaler.scale(scaled_loss).backward()
  if accum_count % grad_accum == 0:
      scaler.unscale_(optimizer)
      if step % 2 == 0:
          apply_fast_core_gradient_centralization(model)
      grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 0.8, foreach=True)
      if torch.isfinite(grad_norm):
          scaler.step(optimizer)
      scaler.update()
  ```

---

### Anhang B: MuonClip-Hybrid Optimizer — Exakte Implementierungs-Spezifikation

Der **MuonClip-Hybrid** kombiniert **Muon** (orthogonalisierte Momentum-Updates) für alle 2D-Hidden-Gewichtsmatrizen und 3D-MoE-Experten-Matrizen mit **Fused AdamW** für 1D-Vektoren, Embeddings, Norms und Router.

#### B.1 Newton-Schulz Orthogonalisierung (GPU-nativ in BF16)
Für eine 2D-Matrix $G \in \mathbb{R}^{m \times n}$ (oder einen Batched-3D-MoE-Tensor $G \in \mathbb{R}^{E \times m \times n}$):

```python
@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """
    Approximiert U @ V^T für 2D-Matrizen [M, N] oder 3D-MoE-Batches [E, M, N]
    ohne teure SVD-Zerlegung (rein über Tensor-Core BF16 Matmuls).
    """
    assert G.ndim in (2, 3)
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.transpose(-2, -1)
        transposed = True

    # Spektralnorm-Abschätzung über Frobenius-Norm zur Stabilisierung
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.transpose(-2, -1)
    return X
```

#### B.2 Moonlight Consistent RMS Scaling & Decoupled Weight Decay
Ohne RMS-Anpassung ändert sich die effektive Schrittweite von Muon je nach Matrix-Dimension $(M, N)$ massiv. Nach Moonshot AI gilt für ein konsistentes Update-RMS von `~0.2` (kompatibel mit AdamW-Learning-Rates):
$$\text{scale}(M, N) = 0.2 \cdot \sqrt{\max(M, N)}$$
Update-Regel für Parameter $W$ mit Momentum-Buffer $B_t$ ($\beta = 0.95$, Nesterov optional):
1. $B_t = \beta B_{t-1} + (1 - \beta) \nabla_W \mathcal{L}$ (oder Standard-SGD-Momentum `B_t = beta * B_{t-1} + g`).
2. Orthogonalisiertes Update: $O_t = \text{zeropower\_via\_newtonschulz5}(B_t, \text{steps}=5)$.
3. Decoupled Weight Decay: $W \leftarrow W \cdot (1 - \eta \cdot \lambda_{\text{wd}})$.
4. Matrix-Update: $W \leftarrow W - \eta \cdot 0.2 \sqrt{\max(M, N)} \cdot O_t$.

#### B.3 QK-Clip (Kimi K2 Schutz gegen Attention-Logit-Explosion)
Beim Skalieren von Muon können einzelne Attention-Heads extreme Skalarprodukte $S_{\max} = \max_{b, h, i, j} \frac{Q_i K_j^\top}{\sqrt{d_h}}$ entwickeln.
- **Messung:** Während des Attention-Forwards (z. B. alle 10 Steps mit 0 % Overhead auf `q[:, :, ::16, :]` und `k[:, :, ::16, :]` oder direkt als Max-Norm-Proxy `q.norm(dim=-1).max() * k.norm(dim=-1).max() / sqrt(d)`):
- **Eingriff:** Überschreitet $S_{\max} > \tau$ (Standard $\tau = 100.0$):
  $$\gamma = \sqrt{\frac{\tau}{S_{\max}}}$$
  Dann wird der entsprechende Q- und K-Slice in `qkv_proj.weight` (und `q_norm.weight` / `k_norm.weight` oder direkt `qkv_proj.weight[:q_dim + kv_dim]`) mit $\gamma$ skaliert. Das hält das Attention-Spektrum über zehntausende Steps perfekt ruhig.

#### B.4 Partitionierungstabelle (`MuonClip` vs. `AdamW`)

| Parameter-Typ | Shape-Beispiel (`4.11B`) | Optimizer | Begründung |
| :--- | :--- | :--- | :--- |
| `embed_tokens.weight` / `lm_head.weight` | `[152064, 1280]` | **AdamW** | Lookup-Embedding ist spärlich; Orthogonalisierung zerstört Token-Frequenz-Skalen |
| `attn.qkv_proj.weight`, `attn.o_proj.weight` | `[1920, 1280]`, `[1280, 1280]` | **MuonClip** | Dichte Projektionsmatrizen → maximaler Newton-Schulz-Effekt |
| `shared_expert.gate_up_proj`, `down_proj` | `[896, 1280]`, `[1280, 448]` | **MuonClip** | Dichte FFN-Matrizen |
| `moe.gate_up_w`, `moe.down_w` | `[16, 1280, 5120]`, `[16, 2560, 1280]` | **MuonClip (3D Batched)** | Batched Newton-Schulz pro Experte parallel auf Tensor Cores |
| `moe.router.weight` | `[16, 1280]` | **AdamW** | Kleiner Routing-Klassifikator; braucht präzise Normierung |
| `RMSNorm.weight`, `loop_gate`, `v_residual_lambda` | `[1280]`, `[]` | **AdamW** | 1D-/Skalar-Parameter |

---

### Anhang C: Block-Diagonal Document Masking & RoPE-Position-Reset

#### C.1 Daten-Format aus dem Streamer
Im gepackten Batch `x` der Form `[B, S]` stehen mehrere Dokumente hintereinander, jeweils abgeschlossen durch `eos_id`:
```
x[b] = [doc0_t0, ..., doc0_tn, EOS, doc1_t0, ..., doc1_tm, EOS, doc2_t0, ...]
```
Aus `x` lassen sich in **einer einzigen vektorisierten GPU-Operation** (0 CPU-Overhead!) sowohl `doc_ids` als auch `position_ids` ableiten:
```python
@torch.no_grad()
def compute_doc_and_pos_ids(input_ids: torch.Tensor, eos_id: int):
    # Markiere Positionen DIREKT NACH einem EOS-Token als Start eines neuen Dokuments
    is_eos = (input_ids == eos_id)
    new_doc = torch.zeros_like(input_ids, dtype=torch.int32)
    new_doc[:, 1:] = is_eos[:, :-1].to(torch.int32)
    doc_ids = torch.cumsum(new_doc, dim=1)  # [B, S]: 0, 0, ..., 1, 1, ..., 2, 2

    # Position-IDs innerhalb jedes Dokuments bei 0 neu starten
    B, S = input_ids.shape
    arange_s = torch.arange(S, device=input_ids.device, dtype=torch.int32).unsqueeze(0).expand(B, S)
    # Finde den Start-Index jedes Dokuments per cummax über (new_doc * arange_s)
    doc_starts, _ = torch.cummax(new_doc * arange_s, dim=1)
    position_ids = (arange_s - doc_starts).clamp(min=0)
    return doc_ids, position_ids
```
**Vorteil:** Wir müssen **nicht einmal** das Daten-Streaming-Format ändern – sobald `eos_id` nach jedem Dokument eingefügt wird, berechnet die GPU `doc_ids` und `position_ids` in `< 0.05 ms`!

#### C.2 Attention-Ausführung mit `doc_ids`
1. **Option 1 — `flash_attn_varlen_func` (Hopper / Ampere mit `flash-attn`):**
   - Konvertiere `doc_ids` in `cu_seqlens` (Längen der Teil-Dokumente im flachen `[B*S, H, D]` Tensor) + `max_seqlen`.
   - `flash_attn_varlen_func(q_flat, k_flat, v_flat, cu_seqlens, cu_seqlens, max_s, max_s, causal=True)`
   - **0 % Padding, 0 % Cross-Document-Bleed, 100 % FlashAttention-Speed!**
2. **Option 2 — PyTorch `flex_attention` (nativ in PyTorch 2.5+, kein externes Paket nötig!):**
   ```python
   from torch.nn.attention.flex_attention import flex_attention, create_block_mask

   def make_doc_causal_mask(doc_ids: torch.Tensor):
       B, S = doc_ids.shape
       def doc_causal(b, h, q_idx, kv_idx):
           return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
       return create_block_mask(doc_causal, B=B, H=None, Q_LEN=S, KV_LEN=S, device=doc_ids.device)
   ```
   - `create_block_mask` wird **1x pro Step** vor Layer 0 berechnet und an alle 24 Layer (inkl. Recurrent Loops) weitergereicht!
   - `flex_attention(..., enable_gqa=(num_kv_groups > 1))` kompiliert automatisch zu einem block-sparsen Triton-Flash-Kernel (überspringt leere Blöcke komplett!).
3. **Option 3 — Fallback (`sm < 80` / T4 / V100):**
   - `causal = torch.tril(torch.ones((S, S), device=x.device, dtype=torch.bool))`
   - `same_doc = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1))` → `[B, 1, S, S]` Bool-Maske für `F.scaled_dot_product_attention(..., attn_mask=mask)`.

#### C.3 Schutz von MTP ($t+2$) an Dokumentgrenzen!
Wenn Token `i` ein `EOS`-Token ist, darf der MTP-Head ($t+2$) **nicht** von Dokument A über `EOS` hinweg das erste Token von Dokument B vorhersagen!
- **Lösung:** Setze `weights_t1` und `weights_t2` an Positionen, wo `doc_ids[t] != doc_ids[t+1]` bzw. `doc_ids[t] != doc_ids[t+2]`, automatisch auf **`0.0`**!
- Das verhindert, dass das Modell lernt, zufällige Themenübergänge nach `EOS` zu raten → **weniger Halluzinationen**.

---

### Anhang D: Multi-GPU FSDP2 (`fully_shard` + `DTensor`) & DDP-Orchestrierung

#### D.1 Wann DDP vs. FSDP2?
- **`world_size == 1`:** Standard Single-GPU-Pfad (0 Distributed-Overhead).
- **`world_size > 1` und `model_params_gb * 4 < 0.75 * vram_gb` (z. B. `1.76B` auf `8x 80GB H100`):**
  - **DDP (`DistributedDataParallel`)** oder **HSDP (`replicate` innerhalb Node, `shard` über Nodes)**: Vermeidet unnötige Layer-wise `all_gather`-Latenzen, da das 3.5 GB Modell locker komplett in jede 80GB GPU passt.
- **`world_size > 1` und größeres Modell (`4.11B` auf `40GB` GPUs oder `30B` auf `8x 80GB H100`):**
  - **PyTorch FSDP2 (`torch.distributed.fsdp.fully_shard`):**
    ```python
    from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
    )
    for layer in model.layers:
        fully_shard(layer, mp_policy=mp_policy, reshard_after_forward=True)
    fully_shard(model, mp_policy=mp_policy, reshard_after_forward=True)
    ```
  - **Kompatibilität mit `torch.compile`:** Alle Subfunktionen und `AxiomDecoderLayer` bleiben voll kompilierbar, da FSDP2 auf `DTensor` basiert (keine `FlatParameter`-Wraps wie im alten FSDP1).

#### D.2 Synchronisierte MoE-Bias-Updates über alle GPUs
In `AxiomSparseMoE.step_bias()`:
```python
if dist.is_initialized():
    dist.all_reduce(self.accum_counts, op=dist.ReduceOp.SUM)
```
Damit sehen alle Ranks exakt dieselbe globale Experten-Auslastung und halten `expert_bias` bitgenau synchron.

#### D.3 Distributed Checkpoint Save & Resume
- Mit `torch.distributed.checkpoint.state_dict`:
  - `get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))` sammelt auf Rank 0 ein sauberes, unsharded CPU-Dict ein → exportiert weiterhin 100 % V8/Single-GPU-kompatible `axiom_latest.pt`-Checkpoints!

---

### Anhang E: 4-Bit Counting Bloom Filter & Anti-Slop-Daten-Pipeline

#### E.1 Speicher-Problem bei `seen_hashes` über 50B+ Tokens
Ein Python-`dict[int, int]` benötigt pro Eintrag ca. `72–100 Bytes` (Objekt + Hash-Bucket). Bei `50 Millionen` Dokumenten wären das `~5 GB` RAM + langsame Python-GC-Pausen.

#### E.2 Lösung: Kompakter `uint8` Open-Addressing Ring-Counter (`numpy`)
Ein fest allokiertes `numpy.ndarray` der Größe `N_SLOTS = 33_554_432` ($2^{25}$ Slots, `uint8`) verbraucht **exakt 32 MB RAM** (0 Python-Objekte, 0 GC-Pausen!):
- Berechne 64-Bit `blake2b` / `zlib.crc32` + `xxhash` (2 unabhängige 25-Bit Indizes $h_1, h_2$ = Count-Min-Sketch mit 2 Hash-Funktionen!).
- `count = min(table1[h1], table2[h2])`:
  - **Web-Dokument:** Wenn `count >= max_web_dups` (`1`), verwerfen; sonst `table1[h1] += 1; table2[h2] += 1` (gesättigt bei `255`).
  - **High-Signal STEM/Math/CoT:** Wenn `count >= max_stem_dups` (`3`), verwerfen; sonst inkrementieren.
- **Vorteil:** `O(1)` Lookup in Mikrosekunden, **konstante 64 MB RAM** selbst bei 100 Millionen Dokumenten, keine GC-Stalls!

#### E.3 Multi-Stage Anti-Slop-Filter (vor Tokenisierung)
1. **Min/Max-Länge:** `< 120` Zeichen oder `> 200,000` Zeichen (einzelne riesige Base64-/Log-Dumps) aussortieren.
2. **Zeilen-Redundanz:** `len(set(lines)) / len(lines) < 0.60` bei `>= 8` Zeilen → verwerfen.
3. **5-Gramm-Repetition (Wort-Ebene):** Wenn die häufigste 5-Wort-Phrase mehr als `15 %` des Dokuments ausmacht → Endlosschleifen-Slop → verwerfen.
4. **Zeichen-Entropie / Alphabet-Ratio:** Wenn Anteil druckbarer Buchstaben/Zahlen/Code-Symbole `< 0.55` (z. B. korruptes Mojibake oder Binärmüll) → verwerfen.
5. **Boilerplate-Blacklist:** Regex-Check auf typische Scraper-Artefakte (`"enable cookies"`, `"javascript is disabled"`, `"all rights reserved | privacy policy"` bei kurzen Dokumenten `< 500` Zeichen).

---

### Anhang F: Phase-3 Verifiable GRPO (`Group Relative Policy Optimization`) — Blueprint

Sobald Pretraining + STEM-Annealing (`Phase 1 & 2`) abgeschlossen sind, folgt **Phase 3 (`src/train/grpo_trainer.py` oder `--mode grpo`)** für den entscheidenden **+30 % Reasoning-Boost**.

#### F.1 Warum GRPO?
- **Kein Value/Critic-Netzwerk nötig** → halbiert den VRAM-Bedarf gegenüber PPO.
- **On-Policy Exploration** → das Modell entdeckt durch eigene `<thought>...</thought>`-Pfade Backtracking, Selbstkorrektur und Verifikation.

#### F.2 Trainings-Loop pro Batch von $B$ Prompts
1. **Rollout-Phase (`torch.no_grad()` + `KV-Cache` + optional `vLLM` / `MTP Speculative`):**
   - Für jeden Prompt $q_i$ generiere $G = 8$ (oder $16$) Completions $\{o_{i,1}, \dots, o_{i,G}\}$ mit `temperature = 0.85`, `top_p = 0.95`, `max_new_tokens = 2048` (oder `4096`).
2. **Verifiable Reward-Berechnung (deterministisch auf CPU-Worker-Pool):**
   - **Math-Tasks:**
     - Extrahiere letzten `\boxed{...}`-Ausdruck aus $o_{i,j}$.
     - Vergleiche symbolisch mit Ground-Truth via `sympy.simplify(pred - gt) == 0` (inkl. Bruch-/Wurzel-/Set-Normalisierung).
     - $r_{\text{correct}} = 1.0$ falls äquivalent, sonst $0.0$.
   - **Code-Tasks (Python):**
     - Extrahiere ` ```python ... ``` `-Block.
     - Starte isolierten Subprocess (`timeout=3s`, `RLIMIT_AS=512MB`, kein Netzwerk) und führe alle Unit-Test-Assertions aus.
     - $r_{\text{correct}} = 1.0$ falls alle Tests bestehen (oder abgestuft `passed_tests / total_tests` falls `> 0`), sonst $0.0$.
   - **Format- & Anti-Hacking-Shaping:**
     - $r_{\text{format}} = +0.15$ wenn genau ein `<thought>...</thought>`-Block vor der Antwort steht (auf `0.05` ab Step `500` absenken).
     - **Loop-Penalty:** Wenn innerhalb `<thought>` ein 8-Gramm öfter als `4x` vorkommt → `r_total = -0.5` (stoppt Endlos-Gelaber sofort).
     - **Length-Penalty (Soft Cosine):** Ab `> 75 %` von `max_new_tokens` lineare/cosine Reduktion des Format-Bonus.
3. **Group-Relative Advantage:**
   $$A_{i,j} = \frac{r_{i,j} - \mu_i}{\sigma_i + 10^{-6}}, \quad \mu_i = \frac{1}{G}\sum_k r_{i,k}, \quad \sigma_i = \text{std}(r_i)$$
   - Prompts mit $\sigma_i == 0$ (alle 8 Antworten richtig oder alle 8 falsch) liefern `0` Gradient und können im Policy-Update übersprungen werden (spart 30–50 % Backprop-Compute!).
4. **Policy-Update (mit Reference-KL-Penalty):**
   - Berechne Token-LogProbs $\log \pi_\theta(o_{i,j,t} | q_i, o_{i,j,<t})$ (mit Gradient) und $\log \pi_{\text{ref}}$ (frozen Phase-2-Checkpoint, `no_grad` oder CPU-Offload) sowie $\log \pi_{\text{old}}$.
   - **Schulmans unverzerrter KL-Schätzer:**
     $$D_{\text{KL}} = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0$$
   - **Loss:**
     $$\mathcal{L}_{\text{GRPO}} = -\frac{1}{G}\sum_{j=1}^G \frac{1}{|o_j|} \sum_{t=1}^{|o_j|} \left[ \min\left(\rho_t A_j, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_j\right) - \beta_{\text{KL}} D_{\text{KL}, t} \right]$$
     mit $\epsilon = 0.2$, $\beta_{\text{KL}} = 0.02$.

---

### Anhang G: Compute-, Speicher- & Risiko-Playbook (`1.76B`, `4.11B`, `30B`)

#### G.1 Hardware- & Durchsatz-Kalkulation

| Modell-Preset | Total / Aktiv Params | Effektive Layer (Loops) | VRAM (BF16 Model + Opt + Act, Batch=8) | Erwarteter Speed (1x A100-80G) | Erwarteter Speed (8x H100-80G) | Empfohlenes Token-Budget (Phase 1+2) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Axiom-1.76B** | `1.76B` / `438M` | `20 → 30` (`2x`) | `~28 GB` (`Ckpt=none`) | `~0.45s/step` (`~36k tok/s`) | `~350k–450k tok/s` | `35B – 50B` Tokens (`~35–50h` auf 8x H100) |
| **Axiom-4.11B** | `4.11B` / `808M` | `24 → 36` (`2x`) | `~66 GB` (`Ckpt=none`) | `~1.01s/step` (`~16.3k tok/s`) | `~180k–230k tok/s` | `80B – 120B` Tokens (`~100–130h` auf 8x H100) |
| **Axiom-30B** *(Phase 2)* | `~30.0B` / `~3.0B` | `32 → 48` (`2x`) | `FSDP2` über `8x–32x H100` | N/A (zu groß für 1 GPU) | `~70k–100k tok/s` (8x H100) | `300B – 500B` Tokens (Folge-Grant) |

#### G.2 Failure-Mode-Playbook (Warum Trainings abbrechen — und wie `V11-OMEGA` sie verhindert)

| Risiko / Fehlerbild | Ursache in Standard-Skripten | Prävention in `V11-OMEGA` |
| :--- | :--- | :--- |
| **1. CUDA OOM nach Step N** | MoE-Token-Imbalance oder Fragmentierung / Traceback-Leaks | `expandable_segments:True`, Triton In-Place CE (0 FP32 Logit-Buffer), `Auto-VRAM-Guard` außerhalb von `except:` (halbiert Micro-Batch + verdoppelt `grad_accum` automatisch) |
| **2. Loss-Explosion / NaN bei `lr=2e-4`** | Ungebremste Attention-Logits oder Router-Logits oder `FP16` Overflow | `QK-RMSNorm`, `QK-Clip (τ=100)` in `MuonClip`, `logit_softcap=30.0` in FP32, `GradScaler` bei `sm < 80`, `Z-Spike-Skip` |
| **3. Router Collapse (nur 2/16 Experten aktiv)** | Starke Aux-Loss-Konflikte oder zu hohe Router-LR | Auxiliary-Loss-Free `expert_bias` + Multi-GPU `all_reduce` auf `accum_counts` + Router-Entropy-Telemetry |
| **4. Cross-Document Halluzinationen / Slop** | Gepackte Sequenzen ohne `EOS` & Masking; `"for "`-Regex auf Prosa; Web-Duplikate | `EOS` nach jedem Dokument + `doc_ids` Block-Diagonal Mask + RoPE-Reset + `max_web_dups=1` + 5-Gramm/Zeilen-Slop-Filter |
| **5. Colab / Spot-Node Preemption** | Hartes `SIGTERM` ohne Checkpoint; doppelter 25-GB-Upload frisst Bandbreite | `SIGTERM/SIGINT` Sync-Save-Handler + `CommitOperationCopy` (1–2s Server-Side Milestone Copy) + exponential-backoff `hf_call_with_retry` |
| **6. NCCL Timeout / Multi-GPU Hang** | Rank 0 lädt allein HF-Shards und blockiert Ranks 1..7 | Alle Ranks öffnen Read-Only Pre-Cached Shards oder Rank 0 Broadcast; Timeout-Guard + deterministisches Modulo-Sharding |
| **7. GRPO Reward Hacking (Endlos-Text / Format-Spam)** | Modell optimiert nur `<thought>`-Tags ohne echte Lösung | Dominanter deterministischer SymPy/Sandbox-Unit-Test-Reward (`1.0`), Loop-Strafe (`-0.5`), Cosine-Length-Penalty & `β_KL` gegen Reference-Policy |

---

### Anhang H: Abnahme-Kriterien vor Code-Freeze (`1.76B` → `4.11B`)

Bevor das `4.11B` Master-Training auf Prime Intellect H100s gestartet und der Code endgültig eingefroren wird, muss der **`1.76B (438M active)` Test-Run** folgende Gates bestehen:
1. **Hardware-Portabilitäts-Check:** `--verify-only` + `10-Step Smoke-Test` erfolgreich unter `BF16` (`A100`/`H100`), `FP16+GradScaler` (`T4` simuliert/real) und `FSDP2` (`world_size >= 2`).
2. **Kernel-Korrektheit:** `Triton In-Place CE` Max-Grad-Diff `< 1e-6`, `Zero-Atomic MoE` Grad-Diff `0.0`, `Document Masking` 0 % Attention-Leakage über `EOS`-Grenzen hinweg (Unit-Test).
3. **Throughput-Ziel:** `1.76B` erreicht `<= 0.50s/step` auf `1x A100-80GB` (`Batch=16`) bzw. `> 350k tok/s` auf `8x H100`.
4. **Qualitäts-Ziel (+30 % Reasoning):** Nach `Phase 1 (WSD) + Phase 2 (Annealing) + Phase 3 (GRPO)` schlägt `Axiom-1.76B` die `Step 48,500` Baseline (`mini_math_acc = 10%`, `fineweb_edu_loss = 4.11`) deutlich und erreicht **>= +30 %** auf `GSM8K`, `MATH-500` und `HumanEval` gegenüber einem Standard-Dense-Baseline-Modell gleichen aktiven Compute-Budgets (`~450M` aktiv).


---

## Teil III: Modul-Architektur, Daten-Rezeptur, Triton-Specs & Test-Matrix

### Anhang I: Modul-für-Modul Code-Architektur für `trainer_nvidia_cuda.py` (`V11-OMEGA`)

Um das Skript wartbar, testbar und 100 % portabel zu halten (sowohl als **Single-File-Drop-In** für Google Colab / RunPod / Prime Intellect als auch sauber strukturiert), wird `trainer_nvidia_cuda.py` in **10 klar getrennte logische Sektionen** gegliedert:

#### I.1 Sektion-Übersicht & Verantwortlichkeiten
1. **Bootstrap & Environment Guard (`[01_BOOTSTRAP]`):**
   - Root-Resolution (`/mnt/workspace` → `/content/axiom_workspace` → `D:\FinnyTech_Axiom_14B`).
   - Cache-Routing (`HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `TMPDIR`) strikt auf große Workspace-Laufwerke.
   - `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512"`.
   - Sicheres Token-Loading (`HF_TOKEN`, `WANDB_API_KEY`) aus Env / `.env` / Colab `userdata` (niemals hardcoded).
2. **Hardware Profiler & Distributed Setup (`[02_HARDWARE]`):**
   - `detect_hardware_profile() -> HardwareProfile`: Prüft `sm`, VRAM, System-RAM, GPU-Anzahl, NVLink, Triton, `F.grouped_mm`, `flash_attn` (`FA-2`/`FA-3`), `flex_attention`, `transformer_engine` / `torchao`.
   - `init_distributed_context()`: Initialisiert `nccl` bei `WORLD_SIZE > 1`, setzt `local_rank`, `rank`, `world_size`, liefert `is_master = (rank == 0)`.
3. **Custom Triton & CUDA Kernels (`[03_KERNELS]`):**
   - `_softcap_focal_ce_inplace_kernel`: 64-Bit-Pointer-Arithmetik, dynamischer Dtype-Store (`bf16`/`fp16`), Online-Safe-Softmax + Logit-Softcap + Focal-Modulator.
   - `FusedLinearSoftcapCE`: `torch.autograd.Function` mit automatischem `chunk_size` (16k/8k/4k/2k) und In-Place Backward.
   - `_triton_grouped_mm_kernel`: Fallback-Grouped-GEMM für `sm_75` (T4) oder PyTorch `< 2.10`.
   - `torch.compile`-kompilierte Primitiven: `fused_add_rmsnorm`, `fused_qkv_prep_full`, `fused_split_swiglu`, `fused_moe_permute_indices`, `fused_unpermute_grad`, `fused_moe_combine_res`, `fused_router_select`, `fused_loop_inject`.
   - `_MoEPermuteGather`: Zero-Atomic Autograd-Funktion.
4. **Model Architecture (`[04_MODEL]`):**
   - `AxiomConfig` & `auto_scale_architecture(cfg, target_total_b, target_active_m)` für `1.76B`, `4.11B`, `7B`, `15B`, `30B`.
   - `compute_doc_and_pos_ids(input_ids, eos_id)` & `make_doc_causal_mask(doc_ids)`.
   - `RotaryEmbedding` (inkl. YaRN / Dynamic NTK `position_ids` Lookup).
   - `AxiomAttention` (Fused QKV, QK-RMSNorm, `v_first` Value-Residual, FA-3/FA-2 Varlen / FlexAttention / SDPA GQA / MemEfficient Fallback, optionales QK-Logit-Monitoring für `QK-Clip`).
   - `AxiomSparseMoE` (Shared Expert + 16–64 Routed Experts + Auxiliary-Loss-Free `expert_bias` + Distributed `accum_counts` Sync).
   - `AxiomDecoderLayer` & `AxiomMoEForCausalLM` (Recurrent-Core Loops, MTP-Head, `get_core_gc_weights`, `ckpt_mode` 5-Stufen).
5. **Lossless State Migration & Checkpointing (`[05_CHECKPOINT]`):**
   - `load_v8_or_v95_model_state()` & `export_v8_compatible_cpu_state()` (immer universelles `V8`-Format beim Export).
   - `migrate_v8_optimizer_to_v95()` & `sanitize_optimizer_state()`.
   - FSDP2 `get_model_state_dict` Full-State-Konsolidierung auf Rank 0.
   - `async_checkpoint_upload()` mit `CommitOperationCopy` für 1–2s Zero-Copy-Meilensteine.
6. **Frontier Optimizer & Scheduler (`[06_OPTIMIZER]`):**
   - `MuonClipHybrid`: Partitioniert 2D/3D-Hidden-Gewichte (`Muon` mit 5-Step Newton-Schulz + Consistent RMS Scaling + Decoupled WD + QK-Clip) und 1D/Embedding/Router-Gewichte (`Fused AdamW`).
   - `build_decoupled_optimizer_groups()` (kein Weight Decay auf 1D-Norms, Biases, `loop_gate`, `lambda`, `loop_embeddings`).
   - `get_wsd_or_cosine_lr()` (`WSD` mit Warmup + Stable + Cosine/Sqrt-Decay, inkl. Resume-Micro-Ramp).
   - `ModelEMA` (CPU/GPU Exponential Moving Average für Eval & Release).
7. **Anti-Slop Data Pipeline (`[07_DATA]`):**
   - `CountingBloomDedup` (64 MB fester `uint8` Count-Min-Sketch für 100M+ Dokumente).
   - `is_slop_or_repetitive()` (Länge, Zeilen-Redundanz, 5-Gramm-Looping, Entropie, Boilerplate).
   - `is_high_signal_stem()` (`max_web_dups=1` vs. `max_stem_dups=3`).
   - `batch_tokenize_with_cot_weights()` (bereinigte Code/Math/CoT/Self-Correction-Weights + `EOS`-Boundary + `0.0` Loss-Weight auf Cross-Boundary-MTP).
   - `InMemoryShardPrefetcher` + `async_pinned_batch_stream()` (mit Rank-Sharding für Multi-GPU).
8. **Training Loop & Auto-Recovery (`[08_TRAIN]`):**
   - `train_once(args, hw, dist_ctx)`: FSDP2/DDP-Wrapping, GradScaler (bei `FP16`), Auto-VRAM-Guard, Z-Spike-Protection, Foreach Gradient Centralization, Router-Entropy-Telemetry, W&B-Logging.
   - `train_with_supervisor(args)`: `SIGTERM`/`SIGINT` Graceful Save + Auto-Restart bei transienten Fehlern.
9. **Automated Eval Suite (`[09_EVAL]`):**
   - Periodische Evaluation (`--eval-every 2500`) auf Held-out `FineWeb-Edu`, `FineMath`, `Python Code`, `Mini-MATH` (`\boxed{}`) und `Document-Bleed` Probe.
10. **GRPO Post-Training Entrypoint (`[10_GRPO]`):**
    - `--mode grpo`: Group Rollouts (`G=8..16`), SymPy Math Verifier, Sandboxed Python Unit-Test Runner, Schulman KL-Penalty, Anti-Hacking-Shaping.

---

### Anhang J: Exakte Daten-Rezeptur über `axiom-mega-harvest-1tb` & `axiom-master-dataset`

Aus unseren bisherigen Repo-Checks wissen wir, dass `finny-tech/axiom-mega-harvest-1tb` (`232` Shards) und `finny-tech/axiom-master-dataset` (`28` Shards) bereits auf Hugging Face liegen (`fineweb_edu`, `dclm_baseline_1.0`, `cosmopedia`, `finemath`, `open_web_math`, `fineweb`).

#### J.1 Domänen-Gewichtung & Wiederholungs-Budget nach Trainingsphase

| Datenquelle | Phase 1: Foundation (`65%`) | Phase 2: STEM Annealing (`20%`) | Phase 3: CoT / GRPO (`15%`) | `max_dups` Limit | Anti-Slop-Filter |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`fineweb_edu`** | `35 %` | `10 %` | `0 %` | `1` | Strikter Zeilen- & 5-Gramm-Filter |
| **`dclm_baseline_1.0`** | `20 %` | `0 %` | `0 %` | `1` | Strikter Boilerplate- & Entropie-Filter |
| **`cosmopedia`** | `15 %` | `10 %` | `0 %` | `1` | Min-Länge `120`, Zeilen-Dedup |
| **`finemath`** | `15 %` | `35 %` | `10 %` | **`3`** | Nur LaTeX/Math-Symbol-Dichte `>= 1%` |
| **`open_web_math`** | `5 %` | `20 %` | `10 %` | **`3`** | Math-Verifikation, keine leeren Snippets |
| **Clean Python / Code** | `10 %` | `15 %` | `20 %` (Unit-Tested) | **`2`** | Syntax-/Einrückungs-Check (`ast.parse` optional) |
| **Synthetic Long-CoT (`<thought>`)** | `0 %` | `10 %` | `60 %` (GRPO Rollouts) | **`3`** | Verifizierte `\boxed{}` / Test-Pass Pflicht |

#### J.2 Dynamisches Domain-Mixing im Streamer (`--domain-weights`)
- Statt Shards strikt alphabetisch (`cosmopedia` komplett → dann `dclm` → dann `finemath`) nacheinander zu streamen, zieht der `InMemoryShardPrefetcher` in **Phase 1** gleichzeitig aus je einem aktiven Shard pro Domäne entsprechend den Zielgewichten (Interleaved Domain Sampling).
- **Vorteil:** Jedes `1,000`-Step-Fenster sieht exakt die optimale Mischung aus Weltwissen, Mathe und Code — das Modell "vergisst" kein Wissen zwischen Shards und der Gradient-Drift sinkt drastisch!

---

### Anhang K: Triton-Kernel-Konfigurationen für alle NVIDIA-Architekturen

#### K.1 Auto-Tuning für `_softcap_focal_ce_inplace_kernel`
Je nach GPU-Architektur unterscheiden sich Shared Memory / Register-File pro SM:
- **Ampere / Hopper / Blackwell (`sm >= 80`):** `BLOCK_N = 4096`, `num_warps = 16`, `num_stages = 2`.
- **Ada (`L4` / `4090`, `sm == 89`):** `BLOCK_N = 4096`, `num_warps = 8` (bessere Occupancy auf Ada-SMs mit kleinerem Register-Budget pro Block).
- **Turing / Volta (`sm < 80`):** `BLOCK_N = 2048`, `num_warps = 8` (da 64 KB Shared-Memory-Limit).

#### K.2 Triton Grouped-GEMM Fallback (`_triton_grouped_mm_kernel`) für `T4` / `V100` / älteres PyTorch
Falls `F.grouped_mm` nicht verfügbar ist:
- Jedes Experten-Segment `e ∈ [0, E-1]` mit `count[e] > 0` wird in `BLOCK_M = 64` Kacheln zerlegt.
- Ein 2D-Grid `(total_m_tiles, cdiv(N, BLOCK_N))` mappt per binärer Suche über `offs` jede Tile-ID auf den passenden Experten `e` und dessen Weight-Slice `W[e]`.
- Damit läuft auch auf einer **T4 (16 GB)** oder **PyTorch 2.4** das 16-Expert-MoE in **einem einzigen Kernel-Launch** ohne 16x Python-Loop-Overhead!

---

### Anhang L: Automatisierte Verifikations- & CI-Test-Matrix (15 Pflicht-Checks)

Vor jedem größeren Cluster-Run (`1.76B` oder `4.11B`) führt ein dediziertes Test-Skript (oder `--self-test`) folgende **15 deterministischen Checks** in `< 45 Sekunden` aus:

1. **Test 01 — Architecture Scaling:** Prüft `1.76B/438M`, `4.11B/808M` und `30B/3.0B` Parameter-Zähler via Meta-Device.
2. **Test 02 — Hardware Profiler:** Prüft korrekte Erkennung von `sm`, `amp_dtype`, `attn_backend`, `moe_backend`.
3. **Test 03 — Triton Softcap-CE Forward/Backward (64-Bit):** Vergleicht Loss (`diff < 1e-5`) und Gradienten (`diff < 1e-4`) bei `N = 16,384` (oberhalb der `2^31` Grenze) gegen exakte FP32-PyTorch-Referenz; `any_nan == False`.
4. **Test 04 — Zero-Atomic MoE Permute/Unpermute:** Vergleicht `_MoEPermuteGather` Forward+Backward gegen `index_add_`-Referenz (`diff == 0.0`).
5. **Test 05 — Grouped-MoE vs. Split-Linear Equivalence:** Prüft identische Outputs & Gradienten zwischen `F.grouped_mm`, `Triton Grouped` und `nn.ModuleList` (`diff < 1e-2` in BF16).
6. **Test 06 — Document-Boundary Isolation (Anti-Bleed):** Setzt 2 Dokumente `[doc0, EOS, doc1]` in eine Sequenz, verändert Tokens in `doc0` radikal und prüft, dass Logits und Gradienten auf `doc1` **exakt `0.0` Differenz** aufweisen!
7. **Test 07 — RoPE Position-Reset:** Prüft, dass das erste Token von `doc1` exakt `position_id == 0` erhält.
8. **Test 08 — Cross-Boundary MTP Masking:** Prüft, dass `weights_t1` und `weights_t2` an `EOS`-Übergängen exakt `0.0` sind.
9. **Test 09 — MuonClip Newton-Schulz Orthogonalität:** Prüft $\|O_t^\top O_t - I\|_F / \sqrt{d} < 0.05$ und QK-Clip-Auslösung bei künstlich großem `S_max = 150.0`.
10. **Test 10 — Counting Bloom Dedup:** Füttert identische Web-Texte (`max=1`) und STEM-Texte (`max=3`) ein und verifiziert exakte Akzeptanz-Zahlen (`1` bzw. `3`).
11. **Test 11 — Anti-Slop Filter:** Verifiziert Ablehnung von `<120` Chars, Zeilen-Loops, 5-Gramm-Spam und Cookie-Boilerplate; Akzeptanz von echtem Code/Math.
12. **Test 12 — Lossless V8 ↔ V11 Checkpoint Roundtrip:** Speichert `V11`-Modell im `V8`-Format, lädt es in `V8` und `V11` zurück und prüft `0.0` Gewichts-Differenz + intakten Optimizer-State.
13. **Test 13 — WSD LR Schedule:** Verifiziert Linear Warmup, konstante Stable-Phase und glatten Decay auf `min_lr`.
14. **Test 14 — GRPO Advantage & Math Verifier:** Prüft `sympy`-Äquivalenz (`"1/2"` == `"0.5"` == `"\\frac{2}{4}"`), Gruppen-Normierung (`mean ≈ 0`, `std ≈ 1`) und Loop-Penalty-Trigger.
15. **Test 15 — 10-Step End-to-End Smoke Test:** Führt 10 echte Training-Steps inkl. Backward, Optimizer, Bias-Update, EMA-Update und Snapshot-Save ohne Fehler durch.

---

### Anhang M: Inferenz- & Speculative-Decoding-Engine (`V11-Serve`)

Damit das fertige Modell nicht nur schlau ist, sondern auch **extrem effizient in Produktion** läuft:

#### M.1 Self-Speculative Decoding mit dem eingebauten MTP-Head
Normalerweise braucht Speculative Decoding ein zweites, separates Draft-Modell. **Axiom hat den Draft-Head (`mtp_proj`) bereits eingebaut:**
1. Im Schritt $t$ erzeugt das Hauptmodell in einem Forward-Pass Hidden State $h_t$ → daraus Token $x_{t+1}$ (Standard) **UND** über `lm_head(mtp_proj(h_t))` den Draft-Vorschlag $\hat{x}_{t+2}$!
2. Im nächsten Schritt verifiziert das Hauptmodell `[x_{t+1}, \hat{x}_{t+2}]` **parallel in einem einzigen Forward-Pass** (da Batch=2 Tokens auf Memory-Bound-Inferenz praktisch genauso schnell ist wie Batch=1 Token!).
3. Bei akzeptiertem Draft ($\hat{x}_{t+2} == x_{t+2}$) erhält man **2 Tokens zum Preis von 1 Forward-Pass** (realer Speedup bei Code & Mathe: **1.6x – 2.2x**).

#### M.2 Speicherbedarf in der Inferenz (Vergleich)

| Modell | Aktive Params/Token | FP16/BF16 Weights | INT4 (AWQ/GGUF Q4_K_M) | KV-Cache pro 10k Tokens (GQA 4:1) | Erwarteter Speed (1x RTX 4090 / A100) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard 4B Dense** | `4.0B` | `8.0 GB` | `~2.4 GB` | `~1.6 GB` (bei MHA) | `~55 tok/s` |
| **Axiom-1.76B MoE** | **`438M`** | `3.5 GB` | **`~1.1 GB`** | **`~0.20 GB`** | **`~180–240 tok/s`** *(+MTP)* |
| **Axiom-4.11B MoE** | **`808M`** | `8.2 GB` | **`~2.5 GB`** | **`~0.30 GB`** | **`~110–150 tok/s`** *(+MTP)* |

#### M.3 Export-Pipeline (`src/utils/export_hf_inference.py`)
- Konvertiert `axiom_latest.pt` (inkl. EMA-Weights, falls vorhanden) in saubere `safetensors` + `modeling_axiom.py` (`AutoModelForCausalLM` mit `trust_remote_code=True`) + `config.json` + `tokenizer.json` (Qwen2.5-7B Tokenizer).
- Führt danach eine automatische **Sanity-Generation** auf 5 Test-Prompts (Math, Python, Deutsch, Englisch, Logik) durch, bevor ein Release auf Hugging Face gepusht wird.

---

### Anhang N: Konkreter Ausführungs-Zeitplan nach Prime-Intellect-Freigabe

1. **Tag 1 — Implementierung (`V11-OMEGA`):**
   - Umbau von [trainer_nvidia_cuda.py](file:///d:/FinnyTech_Axiom_14B/src/train/trainer_nvidia_cuda.py) gemäß Anhängen A–E (Hardware-Auto-Profiler für `sm_70..sm_100`, `MuonClip`, `Document Masking + RoPE-Reset`, `FSDP2`, `4-Bit Counting Dedup`).
   - Implementierung von `grpo_trainer.py` gemäß Anhang F.
   - Ausführung aller **15 Unit-/Integrations-Tests** (Anhang L).
2. **Tag 2–3 — `Axiom-1.76B` Testbed (`~500 H100h`, 8x H100 = ~62h Laufzeit oder 16x H100 = ~31h):**
   - Sauberes Training from scratch (`35B–50B` Tokens, Phase 1 WSD + Phase 2 STEM Annealing).
   - Eval auf `GSM8K`, `MATH-500`, `HumanEval`, `FineWeb-Edu PPL`, `Document-Bleed`.
   - **Code-Freeze** nach bestandenem Benchmark-Gate!
3. **Tag 4–6 — `Axiom-4.11B` Clean Master (`~750 H100h`, 8x H100 = ~94h):**
   - Komplett frisches Training ab Step 0 mit eingefrorenem V11-OMEGA-Code (`80B–120B` Tokens).
4. **Tag 7 — `Phase 3 Verifiable GRPO` (`~250 H100h`):**
   - RL-Post-Training auf Math (`\boxed{...}`) & Python-Unit-Tests für `1.76B` und `4.11B`.
   - Open-Source-Release der Weights, Eval-Logs und Code auf GitHub & Hugging Face → Grundlage für das **Phase-2 Follow-Up Grant (`30B` MoE)**.


---

## Teil IV: Hyperparameter-Matrix, Synthetic Data Engine & Cluster-Runbooks

### Anhang O: Vollständige Hyperparameter-Matrix (`1.76B`, `4.11B`, `30B`)

#### O.1 Architektur- & Modell-Hyperparameter

| Parameter | `Axiom-1.76B` (Testbed) | `Axiom-4.11B` (Phase 1) | `Axiom-30B` (Phase 2) | Bedeutung / Design-Grund |
| :--- | :--- | :--- | :--- | :--- |
| `vocab_size` | `152,064` | `152,064` | `152,064` | Qwen2.5-7B Tokenizer (exzellent für Code, Math, DE/EN) |
| `hidden_size` | `1,024` | `1,280` | `2,560` | Breite der Residual-Streams |
| `num_hidden_layers` | `20` | `24` | `32` | Physische Transformer-Blöcke |
| `core_start_layer` / `end` | `5` / `15` | `6` / `18` | `8` / `24` | Mittlere 50 % als Recurrent Reasoning Core |
| `num_reasoning_loops` | `2` (Anneal: `3`) | `2` (Anneal: `3`) | `2` | Effektive Tiefe: `30` (`40`) / `36` (`48`) / `48` |
| `num_attention_heads` | `16` | `16` | `20` | Query Heads (`head_dim = 64 / 80 / 128`) |
| `num_key_value_heads` | `4` | `4` | `4` | GQA (`4:1` bis `5:1`) → `4x–5x` kleinerer KV-Cache |
| `num_experts` / `top_k` | `16` / `2` (opt. `32/4`) | `16` / `2` (opt. `32/4`) | `64` / `4` | Feingranulare MoE-Spezialisierung |
| `shared_intermediate_size` | `256` | `448` | `1,024` | Immer aktiver Shared Expert (allgemeines Wissen) |
| `moe_intermediate_size` | `1,536` | `2,560` | `1,792` | Pro Routed Expert |
| `logit_softcap` | `30.0` | `30.0` | `30.0` | Verhindert Logit-Explosion bei `152k` Vocab |
| `rope_theta` | `1M` → `5M` (YaRN) | `1M` → `5M` (YaRN) | `5M` | Long-Context-Fähigkeit bis `32K–64K` |
| `focal_gamma` | `0.05` | `0.05` | `0.05` | Leichter Fokus auf schwerere Tokens |
| `mtp_weight` / `stride` | `0.20` / `4` (Anneal `1`) | `0.20` / `4` (Anneal `1`) | `0.20` / `4` | Multi-Token-Planning + Speculative Head |
| `z_loss_weight` | `5e-5` | `5e-5` | `5e-5` | Stabilisiert Router-Logits |

#### O.2 Trainings- & Optimizer-Hyperparameter

| Hyperparameter | `Axiom-1.76B` | `Axiom-4.11B` | `Axiom-30B` | Hinweise |
| :--- | :--- | :--- | :--- | :--- |
| **Optimizer** | `MuonClipHybrid` | `MuonClipHybrid` | `MuonClipHybrid` | `Muon` (2D/3D) + `AdamW` (1D/Embed/Router) |
| **Max LR (`max_lr`)** | `3.0e-4` | `2.0e-4` | `1.2e-4` | Mit Consistent RMS Scaling (`0.2 * sqrt(max(M,N))`) |
| **Min LR (`min_lr`)** | `1.5e-5` | `1.0e-5` | `6.0e-6` | `5 %` von `max_lr` am Ende des WSD-Decays |
| **Warmup Steps** | `500` | `1,000` | `2,000` | Linearer Anstieg |
| **LR Schedule** | `WSD` (`decay_frac=0.20`) | `WSD` (`decay_frac=0.20`) | `WSD` (`decay_frac=0.15`) | Erlaubt jederzeit Branching aus Stable-Phase |
| **Global Batch Size (Tokens)** | `262,144` (`~0.26M`) | `524,288` (`~0.52M`) | `2,097,152` (`~2.1M`) | Via `batch_size * grad_accum * seq_len * world_size` |
| **Weight Decay (`wd`)** | `0.10` | `0.10` | `0.10` | Decoupled Weight Decay auf 2D/3D-Matrizen |
| **AdamW Betas / Eps** | `(0.9, 0.95)` / `1e-8` | `(0.9, 0.95)` / `1e-8` | `(0.9, 0.95)` / `1e-8` | Standard für LLM Pretraining |
| **Muon Momentum (`β`)** | `0.95` (Nesterov) | `0.95` (Nesterov) | `0.95` (Nesterov) | 5-Step Newton-Schulz Orthogonalisierung |
| **QK-Clip Tau (`τ`)** | `100.0` | `100.0` | `85.0` | Clamp für Attention-Logits |
| **Grad Clip Norm** | `0.8` | `0.8` | `0.8` | Global Foreach L2 Norm |
| **EMA Decay** | `0.9995` | `0.9995` | `0.9997` | Geglättete Gewichte für Eval & Release |

---

### Anhang P: Synthetic Reasoning Data & Rejection-Sampling Pipeline

Um das Modell in **Phase 2 (Annealing)** und **Phase 3 (SFT-Warmstart vor GRPO)** auf ein Niveau zu heben, das +30 % über Standard-Pretraining liegt, reichen reine Web-Daten nicht aus.

#### P.1 Verifizierte CoT-Synthese (Zero-Slop-Prinzip)
1. **Regel 1 — Niemals unverifizierte Synthetic-Texte trainieren:**
   - Jedes synthetische `<thought>...</thought>`-Beispiel wird **gegen einen deterministischen Oracle-Check** (Ground-Truth-Antwort oder Python-Unit-Test) geprüft (*Rejection Sampling*).
   - Nur Lösungen, deren finales `\boxed{...}` exakt stimmt (bzw. deren Code alle Tests besteht), landen im Trainings-Set!
2. **Regel 2 — Multi-Path & Self-Correction Injection:**
   - Neben direkten Lösungen werden auch gezielt **20 % Recovery-Trajektorien** aufgenommen, in denen ein erster falscher Zwischenschritt erkannt (`"Wait, let me double check..."`) und korrigiert wird → trainiert natives Backtracking schon vor GRPO!
3. **Regel 3 — Format-Vereinheitlichung:**
   ```text
   <|im_start|>user
   {problem_statement}<|im_end|>
   <|im_start|>assistant
   <thought>
   {step_by_step_verified_reasoning}
   </thought>
   {concise_final_answer_with_boxed}<|im_end|>
   ```
   - `prompt_loss_weight = 0.02` (Prompt wird fast nicht geübt), `<thought>` bekommt `2.0x`, `\boxed{...}` bekommt `2.5x`.

---

### Anhang Q: Verifier-Katalog für Phase-3 GRPO (`Prime Intellect Environments`-kompatibel)

Damit unsere RL-Experimente nicht nur Axiom extrem stark machen, sondern auch direkt kompatibel zu **Prime Intellects `verifiers` / Environments Hub** sind:

1. **`AxiomMathVerifyEnv`:**
   - Quellen: `MATH` (Level 1–5), `GSM8K`, `OlympiadBench`, gefilterte `NuminaMath`-Aufgaben.
   - Verifier: `LaTeX -> SymPy` Parser mit Toleranz für äquivalente Schreibweisen (`\frac{1}{2}`, `0.5`, `50\%`), Timeout `1.0s` pro Sample.
2. **`AxiomCodeSandboxEnv`:**
   - Quellen: `MBPP+`, `HumanEval+`, `LiveCodeBench`-Style Python-Aufgaben.
   - Verifier: Isolierter Subprocess mit `resource.setrlimit` (CPU `3s`, RAM `512 MB`, keine Datei-/Netzwerk-Syscalls), führt `assert`-Suite aus.
3. **`AxiomLogicPuzzleEnv`:**
   - Quellen: Prozedural generierte `SAT / Knight-Knave / Graph-Coloring / Arithmetic-24`-Rätsel mit beliebig skalierbarer Schwierigkeit (Curriculum von `N=3` bis `N=10`).
   - **Vorteil:** Unendliche Menge an frischen, niemals im Pretraining gesehenen Aufgaben → **0 % Data-Contamination**, perfekter Test für echtes Reasoning!

---

### Anhang R: Cluster- & Multi-GPU Runbooks (Colab → RunPod / Prime Intellect)

#### R.1 Single-GPU Runbook (`Colab A100/L4/T4` oder `1x RTX 4090`)
```bash
# Auto-Profiler wählt automatisch Precision (BF16/FP16+Scaler), Attention & VRAM-Budget
export HF_TOKEN="hf_..."
export WANDB_API_KEY="wandb_v1_..."

python3 -u src/train/trainer_nvidia_cuda.py \
  --dataset-repo finny-tech/axiom-mega-harvest-1tb \
  --ckpt-repo finny-tech/axiom-1.7b-test \
  --total-params-b 1.7 --active-params-m 400.0 \
  --precision auto --batch-size auto --ckpt-mode auto \
  --optimizer muonclip --doc-masking \
  --lr 3e-4 --lr-schedule wsd --decay-frac 0.20 \
  --max-web-dups 1 --max-stem-dups 3 \
  --max-steps 25000 --save-every 1000 --eval-every 2500
```

#### R.2 Multi-GPU Single-Node Runbook (`8x H100` auf Prime Intellect)
```bash
# 8x H100-80GB SXM mit NCCL, FSDP2/DDP Auto-Dispatch, FA-3 & MuonClip
export HF_TOKEN="hf_..."
export WANDB_API_KEY="wandb_v1_..."
export NCCL_IB_DISABLE=0
export OMP_NUM_THREADS=8

torchrun --standalone --nproc_per_node=8 src/train/trainer_nvidia_cuda.py \
  --dataset-repo finny-tech/axiom-mega-harvest-1tb \
  --ckpt-repo finny-tech/axiom-4b-v11 \
  --total-params-b 4.0 --active-params-m 700.0 \
  --precision bf16 --distributed auto --doc-masking \
  --batch-size 8 --grad-accum 4 --seq-len 2048 \
  --optimizer muonclip --qk-clip-tau 100.0 \
  --lr 2e-4 --lr-schedule wsd --decay-frac 0.20 \
  --max-web-dups 1 --max-stem-dups 3 \
  --ema-decay 0.9995 --max-steps 100000 --save-every 1000 --eval-every 2500
```

#### R.3 GRPO Post-Training Runbook (`8x H100` nach Phase 2)
```bash
torchrun --standalone --nproc_per_node=8 src/train/trainer_nvidia_cuda.py \
  --mode grpo \
  --init-ckpt finny-tech/axiom-4b-v11 \
  --ckpt-repo finny-tech/axiom-4b-r1 \
  --grpo-group-size 16 --grpo-kl-beta 0.02 --grpo-max-gen-len 2048 \
  --lr 1e-5 --max-steps 5000 --save-every 250 --eval-every 250
```

---

### Anhang S: Zusammenfassung der erwarteten Verbesserungen gegenüber V9.8 / Baseline

| Dimension | Alter Stand (`V8/V9.8` Baseline) | Neuer Stand (`V11-OMEGA` Plan) | Erwarteter Effekt |
| :--- | :--- | :--- | :--- |
| **GPU-Kompatibilität** | Primär A100/L4 (kein `GradScaler`, kein Multi-GPU) | **Alle NVIDIA GPUs (`sm_70..sm_100`)** + `FSDP2`/`DDP` | Läuft auf T4/V100/L4/3090/4090/A100/H100/B200 |
| **Halluzinationen / Bleed** | Gepackte Docs ohne Masking/RoPE-Reset | **Block-Diagonal Attention + RoPE-Reset + MTP-Mask** | Eliminiert Cross-Document-Halluzinationen |
| **Daten-Effizienz** | Binäre 1x-Dedup + `"for "`-Regex-Bug | **Category-Bounded (`1x` Web, `3x` STEM) + Anti-Slop** | Tiefes STEM-Wissen ohne Web-Memorization |
| **Sample-Effizienz** | Reines `AdamW` + starrer `Cosine` | **MuonClip-Hybrid + WSD + Rho-1 + EMA** | **~1.5x–2.0x** schnelleres Loss-Convergence |
| **Reasoning (+30 % Ziel)** | Nur Pretraining | **WSD STEM Annealing + Verifiable GRPO** | Massiver Sprung auf `MATH`, `GSM8K`, `HumanEval` |
| **Inferenz-Geschwindigkeit** | Standard-Decoding | **438M/808M Aktiv + GQA 4:1 + MTP Self-Drafting** | **1.6x–2.2x** schnellere Generierung, minimaler KV-RAM |


---

## Teil V: Low-Level-Spezifikationen (FP8 Tile-Scaling, YaRN, Eval & GRPO-Code-Logik)

### Anhang T: Block- & Tile-Wise FP8 Mixed-Precision für Hopper/Blackwell/Ada (`--precision fp8`)

Inspiriert von **DeepSeek-V3**, um auf **H100 / H200 / B200 / L40S / RTX 4090** doppelte Tensor-Core-TFLOPs bei minimalem Genauigkeitsverlust zu erreichen:

#### T.1 Warum Standard-Per-Tensor-FP8 bei MoE/LLMs versagt
- Aktivierungen in Transformern haben häufig massive Channel-Outlier (`|x| > 50`).
- Ein einziger Tensor-weiter Skalierungsfaktor drückt 99,9 % der normalen Werte in die kleinsten `E4M3`-Stufen (Underflow/Quantisierungsrauschen).

#### T.2 Fine-Grained Tile/Block-Quantisierung
1. **Aktivierungen ($X \in \mathbb{R}^{M \times K}$):**
   - Zerlege entlang der Kontraktionsachse $K$ in **1 × 128 Tiles**.
   - Pro Tile: $s_x = \frac{\max(|X_{\text{tile}}|)}{448.0} + 10^{-12}$, $X_{\text{fp8}} = \text{cast}_{\text{E4M3}}(X_{\text{tile}} / s_x)$.
2. **Gewichte ($W \in \mathbb{R}^{N \times K}$):**
   - Zerlege in **128 × 128 Blöcke** (da Gewichte langsamer driften, reicht Block-Skalierung).
   - Pro Block: $s_w = \frac{\max(|W_{\text{block}}|)}{448.0} + 10^{-12}$, $W_{\text{fp8}} = \text{cast}_{\text{E4M3}}(W_{\text{block}} / s_w)$.
3. **Accumulation in FP32:**
   - Hopper `WGMMA` akkumuliert `E4M3 × E4M3` in FP32-Registern und skaliert mit `s_x * s_w` zurück nach BF16.
4. **FP8-Ausschlussliste (müssen immer BF16/FP32 bleiben):**
   - `embed_tokens`, `lm_head`, `router`, `RMSNorm`, `v_residual_lambda`, `loop_gate`, `loop_embeddings`, `expert_bias` und alle Loss-Berechnungen.

---

### Anhang U: YaRN & Dynamic NTK Context Extension (`2K → 8K → 32K → 64K`)

Um nach dem schnellen `2K`-Pretraining den Kontext ohne Qualitätsverlust auf `32K–64K` (für lange `<thought>`-Reasoning-Ketten und Multi-File-Code) zu erweitern:

#### U.1 Frequenz-Skalierung pro Dimension
Bei **YaRN** werden RoPE-Dimensionen je nach Wellenlänge in 3 Bänder aufgeteilt:
1. **Hohe Frequenzen (lokale Positionen):** Unverändert belassen (erhält exaktes lokales Token-Syntax-Verständnis).
2. **Mittlere Frequenzen:** Lineare Interpolation zwischen Original-Frequenz und skaliertem Faktor $s = L_{\text{target}} / L_{\text{train}}$.
3. **Niedrige Frequenzen (globale Positionen):** Vollständig mit Faktor $s$ gestreckt (`base_theta` von `1,000,000` auf `5,000,000` erhöht).
4. **Attention-Temperature-Faktor ($\sqrt{1/t}$):**
   $$\frac{1}{\sqrt{t}} = 0.1 \cdot \ln(s) + 1.0$$
   Skaliert die Attention-Logits leicht nach, damit die Softmax-Entropie bei `32K` stabil bleibt.

#### U.2 Long-Context-Annealing-Schedule
- **Steps `0 .. 85%`:** `seq_len = 2048` (maximale Tok/s).
- **Steps `85% .. 95%`:** `seq_len = 8192` (`batch_size` / 4, `grad_accum` * 4 → konstanter Token-Batch).
- **Steps `95% .. 100%`:** `seq_len = 32768` (`rope_theta = 5,000,000`, `doc_masking` zwingend aktiv).

---

### Anhang V: Automatisierte Eval-Suite — Exakte Metriken & Prompts

Die integrierte Eval-Funktion `run_periodic_eval(model, ema, tokenizer, cfg)` läuft bei jedem `--eval-every` Intervall auf Rank 0 (auf dem `ModelEMA`-Snapshot, falls aktiv):

1. **Held-Out Validation Loss & Perplexity:**
   - Feste 64-Batch-Samples (deterministischer Seed, **nicht** im Training enthalten) aus:
     - `val/fineweb_edu_ppl`
     - `val/finemath_ppl`
     - `val/python_code_ppl`
2. **Mini-MATH / GSM8K Probe (`eval/math_acc`):**
   - 20–50 deterministische Aufgaben mit `\boxed{...}`-Parser + SymPy-Vergleich.
   - Misst auch `eval/avg_thought_tokens` und `eval/format_compliance` (`<thought>...</thought>` vorhanden?).
3. **Code Execution Probe (`eval/code_pass1`):**
   - 10–20 Python-Funktionen (`is_prime`, `merge_sort`, `lcs`, `binary_search`, `json_flatten`, etc.) mit automatischem Unit-Test-Runner im Timeout-Subprocess.
4. **Anti-Hallucination & Document-Bleed Probe (`eval/bleed_score` & `eval/abstention_acc`):**
   - Füttert `[Fakt_Doc_A] + EOS + [Frage_über_unrelated_Doc_B]` und prüft, ob die Antwort Tokens/Fakten aus `Doc_A` halluziniert (Sollwert: `0 % Bleed` durch Block-Diagonal Document Masking!).
   - Füttert 10 unlösbare/widersprüchliche Fragen und misst, ob das Modell sauber Unsicherheit äußert statt Fakten zu erfinden.

---

### Anhang W: Checkliste der 32 Optimierungen nach Ziel-Kategorie

#### W.1 Kategorie A: Macht das LLM am Ende deutlich smarter (+30 % Reasoning)
1. **Recurrent-Core Loops (`20→30` / `24→36` effektive Layer)** mit normierter Residual-Injektion (`Sektion 6`).
2. **DeepSeekMoE Shared-Expert-Isolation** + Option auf `32–64` feingranulare Experten (`Sektion 7`).
3. **Auxiliary-Loss-Free Load Balancing** ohne Router-Gradienten-Störung (`Sektion 8`).
4. **Value-Residual (`v_first` Lerp)** für verlustfreien Feature-Zugriff über alle Tiefen (`Sektion 9`).
5. **QK-RMSNorm + Logit-Softcap (`30.0`)** für saubere Attention-Verteilung (`Sektion 9`).
6. **Multi-Token Prediction (`MTP` $t+2$)** für Multi-Step-Planning (`Sektion 10`).
7. **Block-Diagonal Document Masking + RoPE-Position-Reset** (0 % Cross-Document-Bleed, `Sektion 11`).
8. **Cross-Boundary MTP-Loss-Masking (`weight=0.0` über `EOS`)** (`Anhang C.3`).
9. **MuonClip-Hybrid (Newton-Schulz + RMS-Scaling + QK-Clip)** (`Sektion 13`).
10. **WSD LR-Schedule mit STEM/Code-Annealing** (`Sektion 14` & `28`).
11. **Selective Token Loss Weighting (`CoT 2.0x`, `\boxed{} 2.5x`, `Self-Corr 1.6x`, `Rho-1`)** (`Sektion 17`).
12. **Model EMA Weights (`0.9995`)** für glattere Generalisierung (`Sektion 18`).
13. **Category-Bounded Deduplication (`Web 1x`, `STEM/Math/CoT 3x`)** (`Sektion 26`).
14. **Multi-Stage Anti-Slop- & 5-Gramm-Repetition-Filter** (`Sektion 27`).
15. **Interleaved Domain Mixing** über alle 232 Shards (`Anhang J.2`).
16. **Verifiable Phase-3 GRPO** mit deterministischem SymPy-Math- & Python-Unit-Test-Reward (`Sektion 29` & `30`).

#### W.2 Kategorie B: Macht Training maximal schnell & Hardware-unabhängig
17. **Universal NVIDIA Auto-Profiler (`sm_70..sm_100`)** (`Sektion 1`).
18. **Adaptive Precision (`FP8` Tile-Scaling / `BF16` / `FP16 + GradScaler`)** (`Sektion 2`).
19. **Attention-Backend-Kaskade (`FA-3` → `FA-2 Native GQA` → `FlexAttention` → `MemEfficient`)** (`Sektion 3`).
20. **MoE-Backend-Kaskade (`CUTLASS F.grouped_mm` → `Triton Grouped-GEMM` → `Split-Linear`)** (`Sektion 4`).
21. **Auto-VRAM-Budgeter + 5-stufiges Activation Checkpointing + OOM-Guard** (`Sektion 5`).
22. **Custom `@triton.jit` 64-Bit In-Place Softcap-Focal-CE Kernel** (`Sektion 20`).
23. **Fused Add+RMSNorm, Fused QKV-Prep, Fused Split-SwiGLU** (`Sektion 21`).
24. **Zero-Atomic MoE Permute/Unpermute Autograd + 32-Bit Radix-Sort** (`Sektion 22`).
25. **Stochastic Strided MTP (`--mtp-stride 4`)** (`Sektion 10`).
26. **Multi-GPU FSDP2 (`fully_shard`) / DDP + `torch.compile`** (`Sektion 23` & `25`).
27. **Async Pinned-Memory Prefetcher + 64 MB Counting Bloom Dedup** (`Sektion 24` & `Anhang E`).
28. **Zero-Copy HF Milestone Commits (`CommitOperationCopy`) + `SIGTERM` Auto-Save** (`Sektion 24`).

#### W.3 Kategorie C: Macht das fertige LLM extrem effizient in der Inferenz
29. **Sparse-Aktivierung (`438M` bei `1.76B` bzw. `808M` bei `4.11B`)** (`Sektion 32`).
30. **GQA 4:1 (4x kleinerer KV-Cache)** für lange Reasoning-Ketten (`Sektion 32`).
31. **YaRN Context Extension (`2K → 32K/64K`)** ohne neue Parameter (`Sektion 12`).
32. **MTP Self-Speculative Decoding + HF/vLLM/INT4-Export-Bridge** (`Sektion 32` & `Anhang M`).

---

### Anhang X: Detaillierte Schritt-für-Schritt-Implementierungs-Reihenfolge

Wenn du mir nach dem Review dieses Plans das **"Go"** gibst, setzen wir den Code exakt in dieser sicheren Reihenfolge um (jeder Schritt wird einzeln verifiziert):

1. **Schritt 1 — Hardware- & Precision-Fundament:**
   - `HardwareProfile` (`sm_70..sm_100`), `GradScaler`-Support für `FP16` (`T4/V100`), dynamischer Triton-Dtype-Store und `Triton Grouped-GEMM` Fallback.
2. **Schritt 2 — Anti-Halluzinations-Core (`Document Masking + RoPE-Reset`):**
   - `compute_doc_and_pos_ids`, `flex_attention` / `flash_attn_varlen` / `SDPA`-Maske, `RotaryEmbedding(position_ids)`, Cross-Boundary-MTP-Masking (`weight=0.0`), **Test 06/07/08** (`0.0` Bleed-Diff).
3. **Schritt 3 — `MuonClipHybrid` + `ModelEMA` + `Router-Telemetry`:**
   - 3D-Batched Newton-Schulz, Consistent RMS Scaling, QK-Clip, EMA-Shadow-Weights, **Test 09**.
4. **Schritt 4 — `CountingBloomDedup` + `Anti-Slop` + `Interleaved Domain Mixing`:**
   - 64 MB `uint8` Ring-Sketch, 5-Gramm-/Boilerplate-Filter, **Test 10/11**.
5. **Schritt 5 — Multi-GPU `FSDP2` / `DDP` (`torchrun`) + Distributed `accum_counts` Sync:**
   - `fully_shard` Integration + Rank-0 Checkpoint-Konsolidierung.
6. **Schritt 6 — Automatisierte Eval-Suite & `grpo_trainer.py` (Phase 3):**
   - `AxiomMathVerifyEnv` (`SymPy`), `AxiomCodeSandboxEnv` (Unit-Tests), GRPO-Loop, **Test 14/15**.
7. **Schritt 7 — Live-Test auf `1.76B (438M active)`:**
   - Alle 15 Self-Tests grün → Launch auf A100/H100 → Benchmarks gegen alte `Step 48,500`-Baseline → **Code-Freeze** für `Axiom-4.11B`!


---

### Anhang Y: Detaillierte Reference-Blueprints für kritische Kernkomponenten

#### Y.1 `MuonClipHybrid.step()` — Vollständiger Ablauf
```python
class MuonClipHybrid:
    """
    Hybrid-Optimizer nach Moonshot AI (Moonlight / Kimi K2):
    - Matrix-Gruppe (2D Hidden & 3D MoE-Experts): Muon (5-Step Newton-Schulz + RMS-Scaling + Decoupled WD)
    - Vektor-/Embedding-/Router-Gruppe: Hardware-Fused AdamW
    - QK-Clip: Skaliert W_Q / W_K sanft zurück, sobald max(QK^T / sqrt(d)) > tau
    """
    def __init__(self, muon_params, adamw_params, lr=2e-4, wd=0.1, momentum=0.95, qk_clip_tau=100.0):
        self.muon_params = list(muon_params)
        self.lr = lr
        self.wd = wd
        self.momentum = momentum
        self.qk_clip_tau = qk_clip_tau
        self.muon_state = {}
        self.adamw = torch.optim.AdamW(adamw_params, lr=lr, betas=(0.9, 0.95), fused=torch.cuda.is_available())

    @torch.no_grad()
    def step(self, qk_max_logits: dict = None):
        for p in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad
            st = self.muon_state.setdefault(p, {"buf": torch.zeros_like(g)})
            buf = st["buf"]
            buf.mul_(self.momentum).add_(g)

            # Nesterov-Lookahead für schnellere Konvergenz
            update_in = g.add(buf, alpha=self.momentum)

            # 5-Step Newton-Schulz (unterstützt 2D [M, N] und 3D [E, M, N])
            ortho = zeropower_via_newtonschulz5(update_in, steps=5)

            # Consistent RMS Scaling (Moonlight): 0.2 * sqrt(max(M, N))
            m_dim, n_dim = p.shape[-2], p.shape[-1]
            rms_scale = 0.2 * math.sqrt(max(m_dim, n_dim))

            # Decoupled Weight Decay + Orthogonal Update
            if self.wd > 0.0:
                p.mul_(1.0 - self.lr * self.wd)
            p.add_(ortho.to(p.dtype), alpha=-self.lr * rms_scale)

        # Standard Fused AdamW für 1D, Embeddings, Norms & Router
        self.adamw.step()

        # QK-Clip Guard (falls Attention-Max-Logit > tau)
        if qk_max_logits:
            for qkv_weight, (s_max, qk_rows) in qk_max_logits.items():
                if s_max > self.qk_clip_tau:
                    gamma = math.sqrt(self.qk_clip_tau / s_max)
                    qkv_weight[:qk_rows].mul_(gamma)
```

#### Y.2 `CountingBloomDedup` — Konstanter 64-MB RAM-Sketch
```python
class CountingBloomDedup:
    """
    O(1) Tiered Deduplication mit konstantem Speicherbedarf (~64 MB RAM):
    - Zwei unabhängige 2^25-Byte-Tabellen (uint8, gesättigt bei 255)
    - Web-Texte: max_dups = 1 (keine Halluzinations-Verstärkung)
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
```

#### Y.3 `AxiomCodeSandboxEnv` — Sicherer Python-Unit-Test-Verifier für GRPO
```python
def verify_python_solution(generated_text: str, test_assertions: str, timeout_s: float = 3.0) -> float:
    """
    Extrahiert Python-Code aus der Modell-Antwort und prüft ihn isoliert
    im Subprocess mit CPU-/RAM-Limits.
    """
    code_match = re.findall(r"```python\s*(.*?)```", generated_text, re.DOTALL | re.IGNORECASE)
    if not code_match:
        return 0.0
    candidate_code = code_match[-1].strip()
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
```

#### Y.4 Zusammenfassende Architektur-Entscheidungs-Matrix

| Entscheidung | Gewählte Option in `V11-OMEGA` | Verworfenes Design | Begründung |
| :--- | :--- | :--- | :--- |
| **RL-Algorithmus** | **GRPO** (Group Relative, Critic-frei) | PPO (mit separatem 4B Critic) | 50 % weniger VRAM, einfacher, R1-erprobt |
| **MoE Load Balancing** | **Aux-Loss-Free Bias + Mini-Z-Loss** | Klassischer Router Aux-Loss | Kein Perplexity-Verlust durch Router-Zwang |
| **Sequence Packing** | **EOS + `doc_ids` Block-Mask + RoPE-Reset** | Naives Concat ohne Masking | Stoppt Cross-Document-Halluzinationen vollständig |
| **Deduplizierung** | **Tiered (`1x` Web / `3x` STEM) in 64 MB Sketch** | Harte `set()`-Dedup auf Raw-JSON | Behält STEM-Tiefe, vermeidet RAM-Overflow |
| **LR-Schedule** | **WSD (Warmup-Stable-Decay)** | Starr-Cosine über Gesamt-Steps | Ermöglicht jederzeit Branching & STEM-Annealing |
| **2D/3D Optimizer** | **MuonClip-Hybrid** (Newton-Schulz + QK-Clip) | Reines AdamW auf allen Parametern | ~2x bessere Sample-Effizienz pro Token |
| **Multi-GPU** | **FSDP2 (`fully_shard` + `DTensor`) / DDP** | Legacy FSDP1 (`FlatParameter`) | Volle `torch.compile`-Kompatibilität |
| **Inferenz-Speedup** | **MTP Self-Drafting + GQA 4:1** | Separates Draft-Modell | 1.6x–2.2x Speedup ohne Extra-VRAM |


---

### Anhang Z: Exakte Speicher- & FLOP-Kalkulationsformeln für jedes Cluster-Setup

#### Z.1 VRAM-Bedarf-Formel (Single-GPU / DDP vs. FSDP2)
Für ein Modell mit $P_{\text{total}}$ Parametern (in Milliarden) und $N_{\text{gpu}}$ GPUs:

1. **Ohne Sharding (Single-GPU oder DDP):**
   - **Gewichte (BF16/FP16):** $2 \cdot P_{\text{total}}$ GB (`1.76B` → `3.52 GB`, `4.11B` → `8.22 GB`).
   - **Gradienten (BF16/FP16):** $2 \cdot P_{\text{total}}$ GB (`1.76B` → `3.52 GB`, `4.11B` → `8.22 GB`).
   - **Optimizer-States:**
     - Mit `MuonClipHybrid`: Muon braucht nur **1 Momentum-Buffer** (`2 B/Param` in BF16) statt 2 FP32-Buffers (`8 B/Param`) wie AdamW!
     - `1.76B` mit `MuonClip` → nur `~4.2 GB` Optimizer-State statt `~14.1 GB` bei FP32-AdamW!
     - `4.11B` mit `MuonClip` → nur `~9.5 GB` Optimizer-State statt `~32.8 GB`!
   - **Aktivierungen (`ckpt_mode=none`):** Skaliert mit $B \cdot S \cdot L_{\text{eff}} \cdot H$ (`~18–26 GB` bei `Batch=8, Seq=2048` auf `4.11B`, mit Triton In-Place CE ohne FP32-Logit-Puffer).

2. **Mit FSDP2 (`fully_shard` über $N_{\text{gpu}}$ GPUs):**
   - Gewichte + Gradienten + Optimizer-States werden durch $N_{\text{gpu}}$ geteilt:
   - Auf `8x H100` benötigt selbst **`Axiom-30B`** pro GPU nur:
     $$\frac{(2 + 2 + 2.5) \times 30}{8} \approx 24.4\text{ GB VRAM}$$
     für Modell + Gradienten + Optimizer — es bleiben **über 55 GB VRAM pro H100** für Aktivierungen & große Batch-Sizes frei!

#### Z.2 FLOP-Budget-Formel (Chinchilla- & MoE-Skalierung)
Für ein Sparse-MoE-Modell zählt für die Rechenzeit primär die **aktive Parameterzahl** $P_{\text{active}}$ (plus Router/MTP-Overhead):
$$\text{Training FLOPs} \approx 6 \cdot P_{\text{active}} \cdot D_{\text{tokens}}$$
- **`Axiom-1.76B (438M active)` auf `50B` Tokens:**
  $$6 \times 4.38 \times 10^8 \times 5 \times 10^{10} \approx 1.31 \times 10^{20}\text{ FLOPs}$$
  Bei realen `~400 TFLOP/s` pro H100 (BF16) auf `8x H100` (`3.2 PFLOP/s` effektiv) → **`~11.4 Stunden`** reine Rechenzeit (oder mit `FP8` **`~6–7 Stunden`**)!
- **`Axiom-4.11B (808M active)` auf `100B` Tokens:**
  $$6 \times 8.08 \times 10^8 \times 1 \times 10^{11} \approx 4.85 \times 10^{20}\text{ FLOPs}$$
  Auf `8x H100` (`3.2 PFLOP/s` effektiv BF16) → **`~42 Stunden`** reine Rechenzeit (~`336 H100h`, also bequem innerhalb des **$3.500 / 1.500 H100h** Phase-1 Grants inklusive aller GRPO-Runs und Evals)!

---

> **Bereit zur Umsetzung:** Sobald du diesen Plan freigibst, starten wir mit **Schritt 1–7** in [trainer_nvidia_cuda.py](file:///d:/FinnyTech_Axiom_14B/src/train/trainer_nvidia_cuda.py) und führen alle **15 Self-Tests** aus.


#### Z.3 W&B-Telemetry & Live-Monitoring-Schema
Jeder Run loggt automatisch (auf Rank 0) alle `--log-every` Steps folgende strukturierten Gruppen nach **Weights & Biases** (`finnytech-axiom`):

- **`train/` (Optimierungs-Gesundheit):**
  - `train/t1_loss`, `train/t1_ema_loss`, `train/t2_mtp_loss`, `train/total_loss`, `train/z_loss`
  - `train/grad_norm`, `train/lr`, `train/qk_max_logit` (für QK-Clip Monitoring)
  - `train/tokens_trained_M`, `train/tok_per_sec`, `train/sec_per_step`
- **`moe/` (Router- & Experten-Balance):**
  - `moe/router_entropy_mean` (Warnschwelle bei Collapse)
  - `moe/load_max_over_avg` & `moe/load_min_over_avg`
  - `moe/dead_experts_count` (Anzahl Experten mit `< 5%` Durchschnittslast)
- **`data/` (Anti-Slop & Dedup-Statistik):**
  - `data/dups_skipped_web`, `data/dups_skipped_stem`, `data/slop_rejected`
  - `data/active_shard_idx`, `data/eos_docs_packed`
- **`sys/` (Hardware-Auslastung):**
  - `sys/vram_allocated_gb`, `sys/vram_reserved_gb`, `sys/gpu_util_pct`, `sys/power_w`
- **`eval/` (alle `--eval-every` Steps auf EMA-Weights):**
  - `eval/fineweb_edu_ppl`, `eval/finemath_ppl`, `eval/python_code_ppl`
  - `eval/math_acc`, `eval/code_pass1`, `eval/bleed_score`, `eval/abstention_acc`
- **`grpo/` (in Phase 3):**
  - `grpo/reward_mean`, `grpo/reward_std`, `grpo/correctness_rate`, `grpo/format_rate`
  - `grpo/kl_div`, `grpo/avg_completion_len`, `grpo/loop_penalties_triggered`
