# FinnyTech Axiom — Recurrent-Core Sparse-MoE & Verifiable Reasoning

Open-source Sparse Mixture-of-Experts (MoE) language model family trained from scratch with a custom Triton/CUTLASS CUDA engine and verifiable RL (GRPO) post-training.

## Key Architecture & Engine Highlights
- **Recurrent-Core Sparse-MoE:** `16` routed experts (`Top-2` routing) + `1` shared expert, `GQA 4:1`, `V-Residual` connections, and Multi-Token Prediction (`MTP`).
  - **1.76B Testbed (`438M` active):** `20` physical → `30` effective layers (`hidden=1024`, `2x` recurrent core loops).
  - **4.11B Scale (`808M` active):** `24` physical → `36` effective layers (`hidden=1280`, `2x` recurrent core loops).
- **Custom Hyperion / V10-APEX CUDA Engine (`src/train/trainer_nvidia_cuda.py`):**
  - **Custom `@triton.jit` 64-bit Online In-Place Softcap-Focal Cross-Entropy Kernel:** Eliminates FP32 logit buffers (~80 GB less HBM traffic/step).
  - **CUTLASS `F.grouped_mm` MoE:** Zero CPU-GPU syncs, 32-bit radix sort, zero-atomic permute/unpermute autograd, and auxiliary-loss-free bias load balancing + Z-loss.
  - **Fused Projections & Attention:** Fused `qkv_proj`, fused `shared_expert.gate_up_proj`, `F.scaled_dot_product_attention(..., enable_gqa=True)`, and stochastic strided MTP.
  - **Data & Anti-Slop Pipeline:** EOS-delimited document packing, WSD (Warmup-Stable-Decay) LR schedule, and category-bounded deduplication (`1x` web, up to `3x` high-signal STEM/Math/CoT).

## Quickstart
```bash
pip install -r requirements.txt

# Verify architecture & parameter count (1.76B / 438M active)
python src/train/trainer_nvidia_cuda.py --total-params-b 1.7 --active-params-m 400.0 --verify-only

# Train 1.76B testbed from scratch with WSD schedule & bounded dedup
export HF_TOKEN=your_hf_token
python src/train/trainer_nvidia_cuda.py \
  --dataset-repo finny-tech/axiom-mega-harvest-1tb \
  --ckpt-repo finny-tech/axiom-1.7b-test \
  --total-params-b 1.7 --active-params-m 400.0 \
  --batch-size 12 --seq-len 2048 --mtp-stride 4 \
  --lr 2e-4 --lr-schedule wsd --max-web-dups 1 --max-stem-dups 3 \
  --max-steps 25000 --no-resume
```

## Links & Checkpoints
- **Hugging Face Checkpoints (4.11B Step 70,000):** [finny-tech/axiom-checkpoints](https://huggingface.co/finny-tech/axiom-checkpoints)
- **Curated Dataset:** [finny-tech/axiom-master-dataset](https://huggingface.co/datasets/finny-tech/axiom-master-dataset)
- **W&B Telemetry:** [finnytech-axiom](https://wandb.ai/fuchsdany1989-sebastian-ott-schule/finnytech-axiom)

## License
Apache 2.0 / MIT
