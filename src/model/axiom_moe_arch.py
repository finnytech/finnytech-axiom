"""Standalone Axiom MoE architecture.

Architecture highlights
-----------------------
- Ultra-sparse auxiliary-free MoE (sigmoid-free softmax routing, bias-corrected
  expert selection, aux-loss-free load balancing via router-bias updates).
- Recursive latent depth on middle MoE layers: with ``num_reasoning_loops=L``
  the block computes ``h = core(norm(h + alpha * h_init))`` L times, reusing the
  same expert weights (latent recursion, zero extra expert params).
- QK-RMSNorm (per-head RMSNorm on queries/keys before RoPE).
- Value-residual attention: ``V_used^l = beta_l * V^l + (1 - beta_l) * V^1``
  with a per-layer learnable ``beta_l`` initialised to 0 (layers start anchored
  on the first layer's value projection).
- Multi-Token Prediction (MTP) head: ``mtp_depth`` chained DeepSeek-V3-style
  modules (shared embeddings, final norm and LM head). Depth k fuses the
  previous hidden state with the embedding of token j+k and predicts token
  j+k+1, i.e. one and two tokens beyond the trunk's own next-token
  prediction, with an auxiliary MTP cross-entropy loss; MTP blocks use dense
  SwiGLU FFNs so the preset parameter budgets hold.
- Dual-mode MoE router: ``use_xla_static_routing=False`` -> GPU fast top-k
  sparse dispatch; ``True`` -> XLA/TPU-friendly static einsum/masking path with
  no data-dependent shapes.

Presets are tuned to parameter budgets:
- Axiom-4B-A700M : ~3.9-4.1B total, ~680-750M active per token.
- Axiom-30B-A5B  : ~29.5-30.5B total, ~4.8-5.2B active per token.
Run this file directly to verify both presets on the meta device.
"""
import os
os.environ["HF_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"D:\FinnyTech_Axiom_14B\.cache\datasets"
os.environ["TORCH_HOME"] = r"D:\FinnyTech_Axiom_14B\.cache\torch"
os.environ["TMPDIR"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"
os.environ["TEMP"] = r"D:\FinnyTech_Axiom_14B\.cache\tmp"

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AxiomConfig:
    preset_name: str = "Axiom-4B-A700M"
    vocab_size: int = 32000
    hidden_size: int = 2048
    num_hidden_layers: int = 16
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: Optional[int] = None
    # Legacy dense-FFN field, kept for trainer/config compatibility; all FFNs
    # in Axiom are MoE and use moe_intermediate_size.
    intermediate_size: int = 5632
    moe_intermediate_size: int = 1152
    num_experts: int = 32
    num_experts_per_tok: int = 4
    router_bias_update_speed: float = 1e-3
    use_xla_static_routing: bool = False
    # Recursive latent depth: middle MoE layers re-run their expert core
    # num_reasoning_loops times via h = core(norm(h + alpha * h_init)).
    num_reasoning_loops: int = 2
    use_value_residual: bool = True
    rope_theta: float = 10000.0
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    mtp_depth: int = 2
    # Total weight of the MTP auxiliary loss, split evenly across depths.
    mtp_loss_weight: float = 0.3

    def __post_init__(self):
        if self.head_dim is None:
            assert self.hidden_size % self.num_attention_heads == 0
            self.head_dim = self.hidden_size // self.num_attention_heads
        assert self.num_attention_heads % self.num_key_value_heads == 0
        assert 1 <= self.num_experts_per_tok <= self.num_experts
        assert self.num_reasoning_loops >= 1
        # Recursive latent depth lives in the middle half of the stack:
        # layer indices in [L//4, L - L//4).
        self.recursive_start = self.num_hidden_layers // 4
        self.recursive_end = self.num_hidden_layers - self.num_hidden_layers // 4

    def layer_is_recursive(self, layer_idx: int) -> bool:
        return self.recursive_start <= layer_idx < self.recursive_end

    @classmethod
    def Axiom_4B_A700M(cls) -> "AxiomConfig":
        return cls(preset_name="Axiom-4B-A700M", vocab_size=32000, hidden_size=2048,
                   num_hidden_layers=16, num_attention_heads=16, num_key_value_heads=2,
                   moe_intermediate_size=1152, num_experts=32, num_experts_per_tok=4,
                   max_position_embeddings=4096, num_reasoning_loops=2, mtp_depth=2)

    @classmethod
    def Axiom_30B_A5B(cls) -> "AxiomConfig":
        return cls(preset_name="Axiom-30B-A5B", vocab_size=32000, hidden_size=3584,
                   num_hidden_layers=40, num_attention_heads=28, num_key_value_heads=4,
                   moe_intermediate_size=1024, num_experts=64, num_experts_per_tok=8,
                   max_position_embeddings=8192, num_reasoning_loops=2, mtp_depth=2)


PRESETS: Dict[str, type] = {
    "Axiom-4B-A700M": AxiomConfig.Axiom_4B_A700M,
    "Axiom-30B-A5B": AxiomConfig.Axiom_30B_A5B,
}


class RMSNorm(nn.Module):
    """RMSNorm computed in float32 for bf16/fp16 training stability."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).to(out_dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed rotary tables with lazy rebuild for longer sequences."""

    def __init__(self, head_dim: int, theta: float = 10000.0, max_seq_len: int = 4096):
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.zeros(1), persistent=False)
        self.register_buffer("sin_cached", torch.zeros(1), persistent=False)
        self._cached_len = 0

    def _build(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        self.cos_cached = freqs.cos()
        self.sin_cached = freqs.sin()
        self._cached_len = seq_len

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        if self._cached_len == 0 or seq_len > self._cached_len or self.cos_cached.device != device:
            self._build(max(seq_len, 2 * self._cached_len), device)
        return (self.cos_cached[:seq_len].to(dtype=dtype),
                self.sin_cached[:seq_len].to(dtype=dtype))


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [b, heads, s, head_dim]; cos/sin: [s, head_dim // 2]
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    cos = cos[None, None, :, : d // 2]
    sin = sin[None, None, :, : d // 2]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    """GQA attention with QK-RMSNorm and value-residual shortcut.

    Returns the attention output plus this layer's raw value projection
    ``V^l`` so the model can thread the first layer's ``V^1`` down the stack.
    Layers above the first mix: ``V_used = beta * V^l + (1 - beta) * V^1``.
    """

    def __init__(self, config: AxiomConfig, layer_idx: int):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.attn_dropout = config.attention_dropout
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.rotary = RotaryEmbedding(self.head_dim, config.rope_theta, config.max_position_embeddings)
        self.use_value_residual = config.use_value_residual and layer_idx > 0
        if self.use_value_residual:
            self.v_beta = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                v_anchor: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        cos, sin = self.rotary(s, x.device, q.dtype)
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)
        v_used = v
        if v_anchor is not None and self.use_value_residual:
            beta = self.v_beta.to(v.dtype)
            v_used = beta * v + (1.0 - beta) * v_anchor
        if self.num_kv_heads != self.num_heads:
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v_used = v_used.repeat_interleave(repeat, dim=1)
        if attention_mask is None:
            out = F.scaled_dot_product_attention(q, k, v_used, is_causal=True,
                                                 dropout_p=self.attn_dropout if self.training else 0.0)
        else:
            causal = torch.ones(s, s, dtype=torch.bool, device=x.device).tril().view(1, 1, s, s)
            key_ok = attention_mask[:, None, None, :].to(torch.bool)
            out = F.scaled_dot_product_attention(q, k, v_used, attn_mask=causal & key_ok,
                                                 is_causal=False,
                                                 dropout_p=self.attn_dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(b, s, self.num_heads * self.head_dim)
        return self.o_proj(out), v


class SwiGLUExpert(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class AuxiliaryFreeMoE(nn.Module):
    """Auxiliary-loss-free sparse MoE with dual-mode dispatch.

    Selection scores add the balance bias (bias affects *which* experts are
    picked); mixing weights come from the unbiased softmax, renormalised over
    the selected experts (DeepSeek-V3 style). ``use_xla_static_routing``
    switches between:

    - GPU fast top-k dispatch: exact sparse compute, only selected tokens run
      through each expert (data-dependent gather, zero wasted FLOPs).
    - XLA static routing: every expert runs on the full token tensor with
      static shapes, combined via masked einsum. XLA/TPU compiles this into a
      fixed-shape graph with no retrace on batch/token-count changes.
    """

    def __init__(self, config: AxiomConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.use_xla_static_routing = config.use_xla_static_routing
        self.bias_update_speed = config.router_bias_update_speed
        self.router = nn.Linear(config.hidden_size, self.num_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(self.num_experts))
        self.last_expert_load: Optional[torch.Tensor] = None
        self.experts = nn.ModuleList(
            [SwiGLUExpert(config.hidden_size, config.moe_intermediate_size) for _ in range(self.num_experts)])

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse)
        # The router bias must stay in float32: with bf16/fp16 master weights
        # the small bias updates (default 1e-3) would round to zero.
        if self.router_bias.dtype != torch.float32:
            self.router_bias.data = self.router_bias.data.float()

    def _route(self, flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.router(flat)
        sel = logits + self.router_bias.to(logits.dtype)
        topk_idx = torch.topk(sel, self.top_k, dim=-1).indices
        scores = torch.softmax(logits, dim=-1)
        topk_scores = torch.gather(scores, 1, topk_idx)
        topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return topk_scores, topk_idx

    def _dispatch_dynamic(self, flat: torch.Tensor, weights: torch.Tensor,
                          indices: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            mask = indices == i
            token_pos, slot = mask.nonzero(as_tuple=True)
            if token_pos.numel() == 0:
                continue
            w = weights[token_pos, slot].unsqueeze(-1).to(flat.dtype)
            out.index_add_(0, token_pos, expert(flat[token_pos]) * w)
        return out

    def _dispatch_static(self, flat: torch.Tensor, weights: torch.Tensor,
                         indices: torch.Tensor) -> torch.Tensor:
        # Dense per-expert mixing weights: [N, num_experts], zeros off the
        # selected top-k. All shapes are data-independent -> XLA-static.
        dense_w = torch.zeros(flat.shape[0], self.num_experts, dtype=flat.dtype, device=flat.device)
        dense_w = dense_w.scatter(1, indices, weights.to(flat.dtype))
        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            y = expert(flat)
            out = out + torch.einsum("n,nh->nh", dense_w[:, i], y)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, h = x.shape
        flat = x.view(-1, h)
        weights, indices = self._route(flat)
        if self.use_xla_static_routing:
            out = self._dispatch_static(flat, weights, indices)
        else:
            out = self._dispatch_dynamic(flat, weights, indices)
        if self.training and self.bias_update_speed > 0:
            with torch.no_grad():
                counts = torch.bincount(indices.reshape(-1), minlength=self.num_experts).float()
                # DeepSeek-V3 aux-loss-free rule: an expert loaded above the mean
                # has its selection bias decreased, below the mean increased.
                self.router_bias.add_(self.bias_update_speed * torch.sign(counts.mean() - counts))
                self.last_expert_load = counts.detach()
        return out.view(b, s, h)


class TransformerBlock(nn.Module):
    """Attention + FFN block; middle trunk layers carry recursive latent depth.

    ``use_moe=False`` builds a dense SwiGLU FFN instead of the sparse MoE; this
    is used by the MTP modules, which must stay lightweight so the preset
    parameter budgets hold.
    """

    def __init__(self, config: AxiomConfig, layer_idx: int, use_moe: bool = True):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = CausalSelfAttention(config, layer_idx)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if use_moe:
            self.ffn = AuxiliaryFreeMoE(config)
        else:
            self.ffn = SwiGLUExpert(config.hidden_size, config.moe_intermediate_size)
        self.num_loops = config.num_reasoning_loops if (
            use_moe and config.layer_is_recursive(layer_idx)) else 1
        if self.num_loops > 1:
            self.loop_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                v_anchor: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, v_cur = self.attn(self.attn_norm(x), attention_mask, v_anchor)
        x = x + attn_out
        h_init = self.ffn_norm(x)
        if self.num_loops == 1:
            return x + self.ffn(h_init), v_cur
        h = h_init
        for _ in range(self.num_loops):
            h = self.ffn(self.loop_norm(h + self.alpha * h_init))
        return x + h, v_cur


class MTPModule(nn.Module):
    """One Multi-Token Prediction step (DeepSeek-V3 style).

    Fuses the previous level's hidden state with the embedding of the token
    ``k`` positions ahead through ``eh_proj`` and runs a lightweight dense
    transformer block. Chaining ``mtp_depth`` modules yields predictions for
    t+1, t+2, ... while reusing the trunk embeddings, final norm and LM head.
    """

    def __init__(self, config: AxiomConfig):
        super().__init__()
        self.embed_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.block = TransformerBlock(config, layer_idx=0, use_moe=False)


class MTPHead(nn.Module):
    """Multi-Token Prediction head predicting the next ``mtp_depth`` tokens.

    For depth k the module input at position j is
    ``eh_proj(concat(final_norm(h_j^{k-1}), embed_norm(e_{j+k})))``; its output,
    projected by the shared LM head, must predict token ``j+k+1``. The sequence
    shrinks by k per depth. The shared final norm, embedding table and LM head
    weight are injected at forward time, so no vocab-sized parameters are
    allocated here. Returns per-depth logits and the weighted MTP loss.
    """

    def __init__(self, config: AxiomConfig):
        super().__init__()
        self.depth = config.mtp_depth
        self.loss_weight = config.mtp_loss_weight
        self.modules_list = nn.ModuleList([MTPModule(config) for _ in range(self.depth)])

    def forward(self, trunk_hidden: torch.Tensor, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor], labels: Optional[torch.Tensor],
                shared_norm: RMSNorm, embed_tokens: nn.Embedding,
                lm_head_weight: torch.Tensor) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
        _, seq_len, _ = trunk_hidden.shape
        vocab = lm_head_weight.shape[0]
        prev = trunk_hidden
        depth_weight = self.loss_weight / self.depth
        logits_per_depth: List[torch.Tensor] = []
        losses: List[torch.Tensor] = []
        for k in range(1, self.depth + 1):
            seq_k = seq_len - k
            if seq_k < 1:
                break
            module = self.modules_list[k - 1]
            h_prev = shared_norm(prev[:, :seq_k])
            e_next = module.embed_norm(embed_tokens(input_ids[:, k:]))
            h = module.eh_proj(torch.cat([h_prev, e_next], dim=-1))
            mask_k = attention_mask[:, :seq_k] if attention_mask is not None else None
            h, _ = module.block(h, mask_k)
            prev = h
            logits_k = F.linear(shared_norm(h), lm_head_weight)
            logits_per_depth.append(logits_k)
            if labels is not None:
                # Position j of depth k predicts input token j+k+1.
                targets = labels[:, k + 1:]
                if targets.shape[1] > 0:
                    loss_k = F.cross_entropy(
                        logits_k[:, :-1].reshape(-1, vocab).float(),
                        targets.reshape(-1),
                        ignore_index=-100,
                    )
                    losses.append(depth_weight * loss_k)
        mtp_loss = torch.stack(losses).sum() if losses else None
        return logits_per_depth, mtp_loss


@dataclass
class AxiomCausalLMOutput:
    """Forward output of ``AxiomMoEForCausalLM``."""

    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    mtp_logits: Optional[Tuple[torch.Tensor, ...]] = None
    mtp_loss: Optional[torch.Tensor] = None


class AxiomMoEForCausalLM(nn.Module):
    def __init__(self, config: AxiomConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(config, i) for i in range(config.num_hidden_layers)])
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp = MTPHead(config) if config.mtp_depth > 0 else None
        if self.embed_tokens.weight.device.type != "meta":
            self._init_weights()

    def _init_weights(self) -> None:
        init_range = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=init_range)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)
        # Residual-output scaling (GPT-2 style): stabilises deep residual
        # streams across attention o_proj and expert/FFN down_proj.
        out_scale = 1.0 / math.sqrt(2 * self.config.num_hidden_layers)
        blocks = list(self.layers)
        if self.mtp is not None:
            blocks += [module.block for module in self.mtp.modules_list]
        for block in blocks:
            block.attn.o_proj.weight.data.mul_(out_scale)
            ffn = block.ffn
            if isinstance(ffn, AuxiliaryFreeMoE):
                for expert in ffn.experts:
                    expert.down_proj.weight.data.mul_(out_scale)
            else:
                ffn.down_proj.weight.data.mul_(out_scale)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None,
                use_mtp: Optional[bool] = None) -> AxiomCausalLMOutput:
        x = self.embed_tokens(input_ids)
        v_anchor = None
        for layer in self.layers:
            x, v_anchor = layer(x, attention_mask, v_anchor)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        # MTP runs whenever it can contribute a training signal (training step
        # or labelled evaluation); pure inference skips it for speed.
        run_mtp = (self.training or labels is not None) if use_mtp is None else use_mtp
        mtp_logits: Optional[Tuple[torch.Tensor, ...]] = None
        mtp_loss: Optional[torch.Tensor] = None
        if run_mtp and self.mtp is not None and input_ids.shape[1] >= self.mtp.depth + 2:
            mtp_logits, mtp_loss = self.mtp(
                x, input_ids, attention_mask, labels,
                shared_norm=self.final_norm,
                embed_tokens=self.embed_tokens,
                lm_head_weight=self.lm_head.weight,
            )
            if loss is not None and mtp_loss is not None:
                loss = loss + mtp_loss
        return AxiomCausalLMOutput(loss=loss, logits=logits,
                                   mtp_logits=mtp_logits, mtp_loss=mtp_loss)


def _count_active_params(config: AxiomConfig, model: AxiomMoEForCausalLM) -> int:
    """Parameters touched per token in the main forward pass.

    Includes embeddings, attention, norms, routers and the top_k/num_experts
    fraction of expert weights; excludes inactive experts and the training-only
    MTP modules (auxiliary head, discarded at inference like DeepSeek-V3).
    Recursive loops reuse the same expert weights, so they do not add
    parameters (they multiply MoE FLOPs instead).
    """
    total = sum(p.numel() for p in model.parameters())
    expert_params = 0
    for layer in model.layers:
        for expert in layer.ffn.experts:
            expert_params += sum(p.numel() for p in expert.parameters())
    mtp_params = sum(p.numel() for p in model.mtp.parameters()) if model.mtp is not None else 0
    dense_active = total - expert_params - mtp_params
    active_expert_params = expert_params * (config.num_experts_per_tok / config.num_experts)
    return int(dense_active + active_expert_params)


def _analytic_param_count(config: AxiomConfig) -> int:
    """Closed-form parameter count, cross-checked against the meta model."""
    d, dh = config.hidden_size, config.head_dim
    attn = 2 * d * (config.num_attention_heads + config.num_key_value_heads) * dh
    moe = config.num_experts * (d + 3 * d * config.moe_intermediate_size)  # router + experts
    total = config.num_hidden_layers * (attn + moe + 2 * d + 2 * dh)  # + block/qk norms
    if config.use_value_residual:
        total += config.num_hidden_layers - 1  # v_beta on layers 1..L-1
    total += 2 * config.vocab_size * d  # token embeddings + untied lm_head
    total += d  # final norm
    recursive = sum(1 for i in range(config.num_hidden_layers) if config.layer_is_recursive(i))
    total += recursive * (d + 1)  # loop_norm + alpha per recursive layer
    # Per MTP module: eh_proj 2d*d, dense block (attn + SwiGLU), 3 norms + QK norms.
    total += config.mtp_depth * (2 * d * d + attn + 3 * d * config.moe_intermediate_size + 3 * d + 2 * dh)
    return total


def verify_architecture(preset_name: str) -> Dict[str, object]:
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}. Available: {sorted(PRESETS)}")
    config = PRESETS[preset_name]()
    with torch.device("meta"):
        model = AxiomMoEForCausalLM(config)
    total_params = sum(p.numel() for p in model.parameters())
    analytic_params = _analytic_param_count(config)
    if analytic_params != total_params:
        raise AssertionError(
            f"Analytic parameter count {analytic_params:,} != meta model count {total_params:,}")
    active_params = _count_active_params(config, model)
    num_recursive = sum(1 for i in range(config.num_hidden_layers) if config.layer_is_recursive(i))
    moe_depth_multiplier = 1.0 + (num_recursive / config.num_hidden_layers) * (config.num_reasoning_loops - 1)
    result = {
        "preset": preset_name,
        "total_params": total_params,
        "total_params_B": round(total_params / 1e9, 3),
        "active_params_per_token": active_params,
        "active_params_B": round(active_params / 1e9, 3),
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_experts": config.num_experts,
        "num_experts_per_tok": config.num_experts_per_tok,
        "num_reasoning_loops": config.num_reasoning_loops,
        "recursive_layers": [config.recursive_start, config.recursive_end],
        "num_recursive_layers": num_recursive,
        "moe_flops_depth_multiplier": round(moe_depth_multiplier, 3),
        "use_xla_static_routing": config.use_xla_static_routing,
        "mtp_depth": config.mtp_depth,
    }
    print("=" * 68)
    print(f" Axiom architecture verification : {preset_name}   (device: meta)")
    print("=" * 68)
    print(f" total_params            : {total_params:,}")
    print(f" active_params_per_token : {active_params:,}")
    print(f"   -> {total_params / 1e9:.3f}B total | {active_params / 1e9:.3f}B active/token | "
          f"sparsity {total_params / active_params:.2f}x")
    print(f"   layers={config.num_hidden_layers} hidden={config.hidden_size} "
          f"heads={config.num_attention_heads} (kv={config.num_key_value_heads}, "
          f"head_dim={config.head_dim})")
    print(f"   experts={config.num_experts} top-k={config.num_experts_per_tok} "
          f"expert_ffn={config.moe_intermediate_size} recursive_loops="
          f"{config.num_reasoning_loops} (layers {config.recursive_start}..{config.recursive_end - 1})")
    print(f"   mtp_depth={config.mtp_depth} (predicts t+1..t+{config.mtp_depth}, "
          f"shared embeddings/LM head) | routing=aux-loss-free (dynamic router bias)")
    print("=" * 68)
    return result


def _run_smoke_test() -> None:
    """Tiny CPU end-to-end check: forward, MTP t+1/t+2, loss, backward, bias update."""
    torch.manual_seed(0)
    config = AxiomConfig(
        preset_name="smoke-test", vocab_size=256, hidden_size=64, num_hidden_layers=4,
        num_attention_heads=8, num_key_value_heads=2, moe_intermediate_size=96,
        num_experts=8, num_experts_per_tok=2, num_reasoning_loops=2,
        mtp_depth=2, max_position_embeddings=64,
    )
    model = AxiomMoEForCausalLM(config)
    model.train()
    input_ids = torch.randint(0, config.vocab_size, (2, 12))
    labels = input_ids.clone()
    labels[0, -3:] = -100
    out = model(input_ids, labels=labels)
    assert out.logits.shape == (2, 12, config.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.mtp_logits is not None and len(out.mtp_logits) == 2
    assert [logits.shape for logits in out.mtp_logits] == [
        (2, 11, config.vocab_size), (2, 10, config.vocab_size)]
    assert out.mtp_loss is not None and torch.isfinite(out.mtp_loss)
    out.loss.backward()
    bias = model.layers[0].ffn.router_bias
    assert bias.abs().sum().item() > 0.0, "router bias did not update"
    assert bias.dtype == torch.float32
    assert model.embed_tokens.weight.grad is not None
    model.eval()
    with torch.no_grad():
        eval_out = model(input_ids)
    assert eval_out.mtp_logits is None and eval_out.loss is None
    print("[OK] smoke test: forward/backward, MTP t+1 & t+2, aux-free router bias all pass")


if __name__ == "__main__":
    verify_architecture("Axiom-4B-A700M")
    verify_architecture("Axiom-30B-A5B")
    _run_smoke_test()
