"""True Simultaneous Parallel Co-Trainer:
Teacher (`Qwen/Qwen3.5-122B-A10B` / `35B-A3B` / `27B`) & Multi-Segment Students (`9B`, `4B`, `2B`, `E2B`, `0.8B`)
+ `LatentOmniBridge (D_llm -> 144D)` + `OmniHolisticFlowDiT (144D+32D -> 381D)` + `52-Bone FK & 61D Face/Ocular Losses`
with IMMEDIATE PER-EPOCH END-TO-END 3D MICRO-ORGAN VALIDATION (`Val` right after every epoch!).
"""

from __future__ import annotations

import copy
import gc
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Iterable

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

from hef_omni.omni_corpus_and_qa import OMNI_SYSTEM_PROMPT
from hef_omni.omni_schema import (
    AUDIO_COND_DIM,
    BatchedOmniFK52,
    HEF_32_INTENTS,
    HOLISTIC_DIM,
    OMNI_COND_DIM,
    compile_omni_plan_to_144d_and_381d,
    compute_omni_micro_organ_losses,
    parse_omni_dsl,
    rot6d_to_matrix_torch,
)

# Covers BOTH legacy and Transformers 5.24+ Qwen3.5 Gated-DeltaNet / MoE + Gemma-4 linear suffixes!
OMNI_LORA_TARGET_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_qkvz",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def query_gpu_telemetry() -> dict[str, Any]:
    ram = psutil.virtual_memory()
    out: dict[str, Any] = {
        "gpu_name": "CPU",
        "vram_alloc_mib": 0.0,
        "vram_peak_mib": 0.0,
        "vram_total_mib": 0.0,
        "vram_smi_mib": 0.0,
        "gpu_temp_c": 0,
        "gpu_util_pct": 0,
        "ram_used_gb": round(ram.used / (1024**3), 2),
        "ram_total_gb": round(ram.total / (1024**3), 2),
    }
    if torch.cuda.is_available():
        out["gpu_name"] = torch.cuda.get_device_name(0)
        out["vram_alloc_mib"] = round(torch.cuda.memory_allocated(0) / (1024**2), 1)
        out["vram_peak_mib"] = round(torch.cuda.max_memory_allocated(0) / (1024**2), 1)
        out["vram_total_mib"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)
        try:
            smi = (
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    timeout=3,
                )
                .decode()
                .strip()
                .split(",")
            )
            if len(smi) >= 3:
                out["gpu_temp_c"] = int(smi[0].strip())
                out["gpu_util_pct"] = int(smi[1].strip())
                out["vram_smi_mib"] = float(smi[2].strip())
        except Exception:
            pass
    return out


# ==============================================================================
# 1. Coupled AdaLN-Zero OmniHolisticFlowDiT (144D Micro-Organ + 32D Audio -> 381D)
# ==============================================================================

class SinusoidalTauEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / max(1, half - 1))
        args = tau.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(dtype=tau.dtype if tau.is_floating_point() else torch.float32))


class AdaLNOmniBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.04) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        hid = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hid),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hid, d_model),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        s1, c1, g1, s2, c2, g2 = self.ada(g).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + c1.unsqueeze(1)) + s1.unsqueeze(1)
        ao, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + (1.0 + g1.unsqueeze(1)) * ao
        h2 = self.norm2(x) * (1.0 + c2.unsqueeze(1)) + s2.unsqueeze(1)
        return x + (1.0 + g2.unsqueeze(1)) * self.mlp(h2)


def smooth_temporal_noise(eps: torch.Tensor) -> torch.Tensor:
    p = F.pad(eps.transpose(1, 2), (2, 2), mode="replicate").transpose(1, 2)
    sm = p[:, 0:-4, :] + 4.0 * p[:, 1:-3, :] + 6.0 * p[:, 2:-2, :] + 4.0 * p[:, 3:-1, :] + p[:, 4:, :]
    return sm * (1.0 / 8.366600265340756)


class OmniHolisticFlowDiT(nn.Module):
    """
    Full-Body + 30-Finger + 52-FACS + 9D Ocular/Jaw Rectified Flow Transformer (`144D + 32D -> 381D`).
    Cross-attends across `[16 past + 32 future]` 30Hz tokens so eye gaze, blink, mouth, fingers, spine & legs move in true synergy!
    """

    def __init__(self, d_model: int = 384, depth: int = 8, n_heads: int = 8, past_len: int = 16, future_len: int = 32) -> None:
        super().__init__()
        self.d_model = d_model
        self.depth = depth
        self.past_len = past_len
        self.future_len = future_len
        self.register_buffer("state_mean", torch.zeros(1, 1, HOLISTIC_DIM, dtype=torch.float32))
        self.register_buffer("state_std", torch.ones(1, 1, HOLISTIC_DIM, dtype=torch.float32))

        cond_dim = AUDIO_COND_DIM + OMNI_COND_DIM  # 32 + 144 = 176
        self.past_proj = nn.Linear(HOLISTIC_DIM, d_model)
        self.fut_proj = nn.Linear(HOLISTIC_DIM + cond_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, past_len + future_len, d_model) * 0.02)
        self.tau_emb = SinusoidalTauEmbed(d_model)
        self.intent_emb = nn.Embedding(len(HEF_32_INTENTS), d_model)
        self.blocks = nn.ModuleList([AdaLNOmniBlock(d_model, n_heads) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(d_model)
        self.vel_head = nn.Linear(d_model, HOLISTIC_DIM)

    @torch.no_grad()
    def fit_normalizer(self, train_holistic: torch.Tensor) -> None:
        flat = train_holistic.float().reshape(-1, HOLISTIC_DIM)
        self.state_mean.copy_(flat.mean(dim=0).view(1, 1, HOLISTIC_DIM).to(self.state_mean.device))
        self.state_std.copy_(flat.std(dim=0).clamp(min=0.02).view(1, 1, HOLISTIC_DIM).to(self.state_std.device))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.state_mean.to(x.dtype)) / self.state_std.to(x.dtype)

    def denormalize(self, xn: torch.Tensor) -> torch.Tensor:
        return xn * self.state_std.to(xn.dtype) + self.state_mean.to(xn.dtype)

    def forward(
        self,
        x_noisy: torch.Tensor,
        tau: torch.Tensor,
        x_past: torch.Tensor,
        audio_cond: torch.Tensor,
        sem_cond_144: torch.Tensor,
        intent_id: torch.Tensor,
    ) -> torch.Tensor:
        xp_n = self.normalize(x_past)
        fc = torch.cat([audio_cond, sem_cond_144], dim=-1)
        h = torch.cat([self.past_proj(xp_n), self.fut_proj(torch.cat([x_noisy, fc], dim=-1))], dim=1) + self.pos_emb
        g = self.tau_emb(tau).to(h.dtype) + self.intent_emb(intent_id.clamp(0, len(HEF_32_INTENTS) - 1))
        for blk in self.blocks:
            h = blk(h, g)
        return self.vel_head(self.final_norm(h[:, self.past_len :, :]))


def sample_omni_flow_ode(
    flow: OmniHolisticFlowDiT,
    x_past: torch.Tensor,
    audio_cond: torch.Tensor,
    sem_cond_144: torch.Tensor,
    intent_id: torch.Tensor,
    steps: int = 2,
    z_init: torch.Tensor | None = None,
) -> torch.Tensor:
    B = x_past.shape[0]
    past_n = flow.normalize(x_past[:, -1:, :]).expand(B, 32, HOLISTIC_DIM)
    raw_z = z_init if z_init is not None else torch.randn(B, 32, HOLISTIC_DIM, device=x_past.device, dtype=x_past.dtype)
    x = 0.68 * past_n + 0.32 * smooth_temporal_noise(raw_z)
    dt = 1.0 / max(1, steps)
    for s in range(max(1, steps)):
        tau = torch.full((B,), s * dt, device=x.device, dtype=x.dtype)
        x = x + dt * flow(x, tau, x_past, audio_cond, sem_cond_144, intent_id)
    return flow.denormalize(x)


class OmniFlowTwoStepOnnxWrapper(nn.Module):
    """Single-graph 2-Step Rectified Flow ONNX export (`144D + 32D -> 381D`)."""

    def __init__(self, flow: OmniHolisticFlowDiT) -> None:
        super().__init__()
        self.flow = flow

    def forward(
        self,
        z_noise: torch.Tensor,
        x_past: torch.Tensor,
        audio_cond: torch.Tensor,
        sem_cond: torch.Tensor,
        intent_id: torch.Tensor,
    ) -> torch.Tensor:
        b = z_noise.shape[0]
        past_n = self.flow.normalize(x_past[:, -1:, :]).expand(b, 32, HOLISTIC_DIM)
        x0 = 0.68 * past_n + 0.32 * smooth_temporal_noise(z_noise)
        t0 = torch.zeros(b, device=z_noise.device, dtype=z_noise.dtype)
        v0 = self.flow(x0, t0, x_past, audio_cond, sem_cond, intent_id)
        xm = x0 + 0.5 * v0
        t1 = torch.full((b,), 0.5, device=z_noise.device, dtype=z_noise.dtype)
        v1 = self.flow(xm, t1, x_past, audio_cond, sem_cond, intent_id)
        return self.flow.denormalize(xm + 0.5 * v1)


class LatentOmniBridge(nn.Module):
    """
    Differentiable Cross-Modal Bridge `B_phi (D_llm -> [B, 32, 144])`:
    Connects LLM hidden states directly into `OmniHolisticFlowDiT`'s 144D micro-organ bus so
    3D 52-bone FK, 30-finger, ocular/pupil/sole-blink, 52-FACS, and organ-speed gradients flow
    end-to-end into BOTH `OmniHolisticFlowDiT` AND LLM LoRA adapters simultaneously!
    """

    def __init__(self, llm_hidden_dim: int, future_len: int = 32, cond_dim: int = OMNI_COND_DIM, d_mid: int = 512) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(llm_hidden_dim)
        self.proj = nn.Linear(llm_hidden_dim, d_mid)
        self.t_queries = nn.Parameter(torch.randn(1, future_len, d_mid) * 0.02)
        self.conv = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(d_mid, d_mid, kernel_size=5, padding=2, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv1d(d_mid, cond_dim, kernel_size=3, padding=1, padding_mode="replicate"),
        )

    def forward(self, pooled_h: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.norm(pooled_h.float())).unsqueeze(1) + self.t_queries
        return torch.tanh(self.conv(h.transpose(1, 2)).transpose(1, 2)) * 1.15


# ==============================================================================
# 2. Universal QLoRA / LoRA Injector for Qwen3.5 (0.8B..122B-A10B MoE) & Gemma-4
# ==============================================================================

class PeftCompatibleOmniLoRA(nn.Module):
    def __init__(self, base_layer: nn.Module, r: int = 24, lora_alpha: int = 48, dropout: float = 0.05) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = float(lora_alpha) / float(r)
        self.enabled = True
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev = next(base_layer.parameters()).device
        self.lora_A = nn.Linear(self.in_features, r, bias=False, device=dev, dtype=torch.float32)
        self.lora_B = nn.Linear(r, self.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self.enabled:
            return out
        dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.float32
        h = F.linear(self.drop(x.to(dt)), self.lora_A.weight.to(dt))
        delta = F.linear(h, self.lora_B.weight.to(dt)) * self.scaling
        return out + delta.to(out.dtype)


def inject_omni_lora(
    model: nn.Module,
    r: int = 24,
    lora_alpha: int = 48,
    dropout: float = 0.05,
    max_moe_experts_lora: bool = False,
) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    trainable: list[nn.Parameter] = []
    skip_words = ("visual", "vision", "audio", "multi_modal", "mm_projector", "lm_head", "embed_tokens")
    for name, mod in list(model.named_modules()):
        if isinstance(mod, PeftCompatibleOmniLoRA):
            continue
        low = name.lower()
        if any(sk in low for sk in skip_words):
            continue
        # On massive 122B/35B sparse MoEs, placing LoRA on shared attention/GatedDeltaNet + shared_expert
        # avoids 256x expert adapter duplication while adapting all routing & token dynamics cleanly!
        if not max_moe_experts_lora and ".experts." in low and "shared_expert" not in low:
            continue
        if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            if any(name.endswith(f".{s}") or name == s for s in OMNI_LORA_TARGET_SUFFIXES):
                parts = name.split(".")
                parent = model
                for pt in parts[:-1]:
                    parent = getattr(parent, pt)
                wrapped = PeftCompatibleOmniLoRA(mod, r=r, lora_alpha=lora_alpha, dropout=dropout)
                setattr(parent, parts[-1], wrapped)
                trainable.extend(wrapped.lora_A.parameters())
                trainable.extend(wrapped.lora_B.parameters())
    return trainable


def set_omni_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, PeftCompatibleOmniLoRA):
            m.enabled = enabled


def load_qwen35_122b_packed_int4(gpu_expert_layers: int = 40) -> tuple[Any, Any, int]:
    """Native INT4 (group_size=32) + BF16 Attn/SharedExpert Loader for `Qwen/Qwen3.5-122B-A10B` (`62.1 GiB` VRAM on single A100-80GB)."""
    import glob
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    from transformers.activations import ACT2FN
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    class PackedInt4Qwen35MoeExperts(nn.Module):
        _PIN_STAGE_CAP = 140
        _SHARED_PIN: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        def __init__(self, config: Any, buf_device: torch.device) -> None:
            super().__init__()
            E, H, I_sz = config.num_experts, config.hidden_size, config.moe_intermediate_size
            self.num_experts = E
            self.hidden_size = H
            self.moe_intermediate_size = I_sz
            self.act_fn = ACT2FN[config.hidden_act]
            pin = buf_device.type == "cpu"
            self.register_buffer("gate_up_packed", torch.empty((E, 2 * I_sz, H // 8), dtype=torch.int32, device=buf_device, pin_memory=pin))
            self.register_buffer("gate_up_scale", torch.empty((E, 2 * I_sz, H // 32), dtype=torch.bfloat16, device=buf_device, pin_memory=pin))
            self.register_buffer("down_packed", torch.empty((E, H, I_sz // 8), dtype=torch.int32, device=buf_device, pin_memory=pin))
            self.register_buffer("down_scale", torch.empty((E, H, I_sz // 32), dtype=torch.bfloat16, device=buf_device, pin_memory=pin))

        @staticmethod
        def _dequant_batch_g32(p_i32: torch.Tensor, sc_bf16: torch.Tensor) -> torch.Tensor:
            # Vectorized batched INT4 group-32 dequantizer: `[U, R, C//8] -> [U, R, C]` in a single fused kernel!
            u, r, _ = p_i32.shape
            nib = p_i32.view(torch.uint8)
            q = (torch.stack((nib & 0xF, nib >> 4), dim=-1).view(torch.int8) - 8).to(sc_bf16.dtype)
            return (q.view(u, r, -1, 32) * sc_bf16.unsqueeze(-1)).reshape(u, r, -1)

        def _gather_experts_to_dev(self, uniq_e: torch.Tensor, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if self.gate_up_packed.device == dev:
                if uniq_e.numel() == self.num_experts:
                    return self.gate_up_packed, self.gate_up_scale, self.down_packed, self.down_scale
                return (
                    self.gate_up_packed.index_select(0, uniq_e),
                    self.gate_up_scale.index_select(0, uniq_e),
                    self.down_packed.index_select(0, uniq_e),
                    self.down_scale.index_select(0, uniq_e),
                )
            # For pinned CPU MoE buffers: when >=65% of experts are active (prefill/training),
            # DMA-streaming the already-pinned buffer directly to GPU (`24 GB/s`) and indexing on HBM2e (`2000 GB/s`)
            # avoids allocating 1.35 GiB of unpinned pageable CPU RAM in `cpu.index_select`!
            u_cnt = int(uniq_e.numel())
            if u_cnt >= self._PIN_STAGE_CAP:
                gu_p = self.gate_up_packed.to(dev, non_blocking=True)
                gu_s = self.gate_up_scale.to(dev, non_blocking=True)
                dn_p = self.down_packed.to(dev, non_blocking=True)
                dn_s = self.down_scale.to(dev, non_blocking=True)
                if u_cnt == self.num_experts:
                    return gu_p, gu_s, dn_p, dn_s
                return (
                    gu_p.index_select(0, uniq_e),
                    gu_s.index_select(0, uniq_e),
                    dn_p.index_select(0, uniq_e),
                    dn_s.index_select(0, uniq_e),
                )
            key_sz = (self.hidden_size, self.moe_intermediate_size)
            pin_bufs = self._SHARED_PIN.get(key_sz)
            if pin_bufs is None:
                H_s, I_s = key_sz
                cap = self._PIN_STAGE_CAP
                pin_bufs = (
                    torch.empty((cap, 2 * I_s, H_s // 8), dtype=torch.int32, device="cpu", pin_memory=True),
                    torch.empty((cap, 2 * I_s, H_s // 32), dtype=torch.bfloat16, device="cpu", pin_memory=True),
                    torch.empty((cap, H_s, I_s // 8), dtype=torch.int32, device="cpu", pin_memory=True),
                    torch.empty((cap, H_s, I_s // 32), dtype=torch.bfloat16, device="cpu", pin_memory=True),
                )
                self._SHARED_PIN[key_sz] = pin_bufs
            pin_gu, pin_gus, pin_dn, pin_dns = pin_bufs
            idx_cpu = uniq_e.cpu()  # implicitly syncs CUDA stream before reusing shared pinned staging buffer
            s_gu_p = pin_gu[:u_cnt]
            s_gu_s = pin_gus[:u_cnt]
            s_dn_p = pin_dn[:u_cnt]
            s_dn_s = pin_dns[:u_cnt]
            torch.index_select(self.gate_up_packed, 0, idx_cpu, out=s_gu_p)
            torch.index_select(self.gate_up_scale, 0, idx_cpu, out=s_gu_s)
            torch.index_select(self.down_packed, 0, idx_cpu, out=s_dn_p)
            torch.index_select(self.down_scale, 0, idx_cpu, out=s_dn_s)
            return (
                s_gu_p.to(dev, non_blocking=True),
                s_gu_s.to(dev, non_blocking=True),
                s_dn_p.to(dev, non_blocking=True),
                s_dn_s.to(dev, non_blocking=True),
            )

        def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            dev = hidden_states.device
            N, H = hidden_states.shape
            K = top_k_index.shape[1]
            M = N * K
            flat_e = top_k_index.reshape(-1).clamp(0, self.num_experts - 1)
            flat_w = top_k_weights.reshape(-1).to(hidden_states.dtype)

            # Fast Path 1: Autoregressive Decode (`M <= 128`, e.g. B <= 16, L = 1) -> Zero-Loop Batched cuBLAS `bmm`!
            if M <= 128:
                uniq_e, inv = torch.unique(flat_e, sorted=True, return_inverse=True)
                p_gu, s_gu, p_dn, s_dn = self._gather_experts_to_dev(uniq_e, dev)
                w_gu_all = self._dequant_batch_g32(p_gu, s_gu)  # [U, 2*I, H]
                w_dn_all = self._dequant_batch_g32(p_dn, s_dn)  # [U, H, I]
                x_pair = hidden_states.unsqueeze(1).expand(N, K, H).reshape(M, H)
                y_chunks: list[torch.Tensor] = []
                for s in range(0, M, 32):
                    sl = inv[s : s + 32]
                    xp = x_pair[s : s + 32].unsqueeze(-1)
                    gu = torch.bmm(w_gu_all.index_select(0, sl), xp).squeeze(-1)
                    gate, up = gu.chunk(2, dim=-1)
                    mid = (self.act_fn(gate) * up).unsqueeze(-1)
                    ho = torch.bmm(w_dn_all.index_select(0, sl), mid).squeeze(-1)
                    y_chunks.append(ho * flat_w[s : s + 32].unsqueeze(-1))
                return torch.cat(y_chunks, dim=0).view(N, K, H).sum(dim=1).to(hidden_states.dtype)

            # Fast Path 2: Prefill / Training (`M > 128`) -> Zero-Loop Ragged-to-Padded GPU `index_copy` + Batched cuBLAS `bmm`!
            sorted_e, perm = torch.sort(flat_e)
            uniq_e, inv_u, counts = torch.unique_consecutive(sorted_e, return_inverse=True, return_counts=True)
            p_gu, s_gu, p_dn, s_dn = self._gather_experts_to_dev(uniq_e, dev)

            tok_ids = torch.div(perm, K, rounding_mode="floor")
            x_sorted = hidden_states.index_select(0, tok_ids)
            w_sorted = flat_w.index_select(0, perm).unsqueeze(-1)
            U = int(uniq_e.shape[0])
            c_list = counts.tolist()
            max_c_all = max(c_list)

            if max_c_all <= 384:
                starts = counts.cumsum(0) - counts
                pad_idx = inv_u * max_c_all + (torch.arange(M, device=dev) - starts.index_select(0, inv_u))
                x_pad = hidden_states.new_zeros((U * max_c_all, H)).index_copy(0, pad_idx, x_sorted).view(U, max_c_all, H)
                out_blks: list[torch.Tensor] = []
                blk_sz = 64
                for b0 in range(0, U, blk_sz):
                    b1 = min(U, b0 + blk_sz)
                    w_gu_blk = self._dequant_batch_g32(p_gu[b0:b1], s_gu[b0:b1])
                    w_dn_blk = self._dequant_batch_g32(p_dn[b0:b1], s_dn[b0:b1])
                    gu_b = torch.bmm(x_pad[b0:b1], w_gu_blk.transpose(1, 2))
                    gate_b, up_b = gu_b.chunk(2, dim=-1)
                    mid_b = self.act_fn(gate_b) * up_b
                    out_blks.append(torch.bmm(mid_b, w_dn_blk.transpose(1, 2)))
                del x_pad
                out_pad = torch.cat(out_blks, dim=0).reshape(U * max_c_all, H)
                del out_blks
                y_sorted = (out_pad.index_select(0, pad_idx) * w_sorted).to(hidden_states.dtype)
                del out_pad
                return hidden_states.new_zeros((N, H)).index_add(0, tok_ids, y_sorted)

            # Hybrid Zero-Loop for regular experts (count <= 256) + dense cuBLAS GEMM for 1..3 heavy experts (count > 256)
            CAP = 256
            fast_e_mask = counts <= CAP
            tok_fast_mask = fast_e_mask.index_select(0, inv_u)
            out_acc = hidden_states.new_zeros((N, H))

            if bool(fast_e_mask.any().item()):
                fast_e_ids = torch.nonzero(fast_e_mask, as_tuple=False).squeeze(-1)
                Uf = int(fast_e_ids.shape[0])
                counts_f = counts.index_select(0, fast_e_ids)
                max_cf = int(counts_f.max().item())
                remap = torch.zeros(U, dtype=torch.long, device=dev)
                remap.scatter_(0, fast_e_ids, torch.arange(Uf, device=dev))
                inv_f = remap.index_select(0, inv_u[tok_fast_mask])
                Mf = int(inv_f.shape[0])
                starts_f = counts_f.cumsum(0) - counts_f
                pad_idx_f = inv_f * max_cf + (torch.arange(Mf, device=dev) - starts_f.index_select(0, inv_f))
                xf_pad = hidden_states.new_zeros((Uf * max_cf, H)).index_copy(0, pad_idx_f, x_sorted[tok_fast_mask]).view(Uf, max_cf, H)
                p_gu_f = p_gu.index_select(0, fast_e_ids)
                s_gu_f = s_gu.index_select(0, fast_e_ids)
                p_dn_f = p_dn.index_select(0, fast_e_ids)
                s_dn_f = s_dn.index_select(0, fast_e_ids)
                out_blks = []
                for b0 in range(0, Uf, 64):
                    b1 = min(Uf, b0 + 64)
                    w_gu_b = self._dequant_batch_g32(p_gu_f[b0:b1], s_gu_f[b0:b1])
                    w_dn_b = self._dequant_batch_g32(p_dn_f[b0:b1], s_dn_f[b0:b1])
                    gu_b = torch.bmm(xf_pad[b0:b1], w_gu_b.transpose(1, 2))
                    gb, ub = gu_b.chunk(2, dim=-1)
                    out_blks.append(torch.bmm(self.act_fn(gb) * ub, w_dn_b.transpose(1, 2)))
                del xf_pad
                yf = (torch.cat(out_blks, dim=0).reshape(Uf * max_cf, H).index_select(0, pad_idx_f) * w_sorted[tok_fast_mask]).to(hidden_states.dtype)
                del out_blks
                out_acc = out_acc.index_add(0, tok_ids[tok_fast_mask], yf)

            starts_all = (counts.cumsum(0) - counts).tolist()
            for j, cnt in enumerate(c_list):
                if cnt > CAP:
                    o0 = starts_all[j]
                    cur = x_sorted[o0 : o0 + cnt]
                    w_gu_1 = self._dequant_batch_g32(p_gu[j : j + 1], s_gu[j : j + 1])[0]
                    w_dn_1 = self._dequant_batch_g32(p_dn[j : j + 1], s_dn[j : j + 1])[0]
                    g1, u1 = F.linear(cur, w_gu_1).chunk(2, dim=-1)
                    yh = (F.linear(self.act_fn(g1) * u1, w_dn_1) * w_sorted[o0 : o0 + cnt]).to(hidden_states.dtype)
                    out_acc = out_acc.index_add(0, tok_ids[o0 : o0 + cnt], yh)
            return out_acc

    snap_dirs = [
        d for d in sorted(glob.glob("/root/.cache/huggingface/hub/models--cyankiwi--Qwen3.5-122B-A10B-AWQ-4bit/snapshots/*"))
        if glob.glob(f"{d}/*.safetensors")
    ]
    if not snap_dirs:
        nvme_dirs = [
            d for d in sorted(glob.glob("/mnt/local-scratch/hf_cache/models--cyankiwi--Qwen3.5-122B-A10B-AWQ-4bit/snapshots/*"))
            if glob.glob(f"{d}/*.safetensors")
        ]
        snap_dirs = nvme_dirs
    snap = snap_dirs[-1] if snap_dirs else snapshot_download("cyankiwi/Qwen3.5-122B-A10B-AWQ-4bit", cache_dir="/mnt/local-scratch/hf_cache")
    cfg_dirs = [
        d for d in sorted(glob.glob("/root/.cache/huggingface/hub/models--Qwen--Qwen3.5-122B-A10B/snapshots/*"))
        if os.path.exists(f"{d}/config.json")
    ]
    cfg_src = cfg_dirs[-1] if cfg_dirs else "Qwen/Qwen3.5-122B-A10B"
    tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    cfg = AutoConfig.from_pretrained(cfg_src, trust_remote_code=True, cache_dir="/mnt/local-scratch/hf_cache")
    tcfg = getattr(cfg, "text_config", cfg)

    with torch.device("meta"):
        model = Qwen3_5MoeForCausalLM(tcfg)

    for li, layer in enumerate(model.model.layers):
        bdev = torch.device("cuda:0") if li < gpu_expert_layers else torch.device("cpu")
        layer.mlp.experts = PackedInt4Qwen35MoeExperts(tcfg, bdev)

    for _name, mod in model.named_modules():
        if isinstance(mod, PackedInt4Qwen35MoeExperts):
            continue
        for pn, param in list(mod.named_parameters(recurse=False)):
            if param.device.type == "meta":
                setattr(mod, pn, nn.Parameter(torch.empty(param.shape, dtype=torch.bfloat16, device="cuda:0"), requires_grad=False))
        for bn, buf in list(mod.named_buffers(recurse=False)):
            if buf.device.type == "meta":
                setattr(mod, bn, torch.empty(buf.shape, dtype=buf.dtype, device="cuda:0"))
    if getattr(tcfg, "tie_word_embeddings", False):
        model.lm_head.weight = model.model.embed_tokens.weight

    param_dict = dict(model.named_parameters())
    for sf in sorted(glob.glob(f"{snap}/*.safetensors")):
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(("model.visual.", "mtp.")):
                    continue
                tk = k.replace("model.language_model.", "model.", 1)
                if ".mlp.experts." in tk:
                    if tk.endswith(".weight_shape"):
                        continue
                    parts = tk.split(".")
                    li, ei, proj, kind = int(parts[2]), int(parts[5]), parts[6], parts[7]
                    exp_mod = model.model.layers[li].mlp.experts
                    ten = f.get_tensor(k)
                    I_sz = tcfg.moe_intermediate_size
                    if proj == "gate_proj":
                        (exp_mod.gate_up_packed if kind == "weight_packed" else exp_mod.gate_up_scale)[ei, :I_sz].copy_(
                            ten if kind == "weight_packed" else ten.to(torch.bfloat16), non_blocking=True
                        )
                    elif proj == "up_proj":
                        (exp_mod.gate_up_packed if kind == "weight_packed" else exp_mod.gate_up_scale)[ei, I_sz:].copy_(
                            ten if kind == "weight_packed" else ten.to(torch.bfloat16), non_blocking=True
                        )
                    elif proj == "down_proj":
                        (exp_mod.down_packed if kind == "weight_packed" else exp_mod.down_scale)[ei].copy_(
                            ten if kind == "weight_packed" else ten.to(torch.bfloat16), non_blocking=True
                        )
                elif tk in param_dict:
                    param_dict[tk].data.copy_(f.get_tensor(k).to(torch.bfloat16), non_blocking=True)
    return model, tok, int(tcfg.hidden_size)


def set_122b_gpu_expert_layers(llm: nn.Module, n_gpu_layers: int) -> None:
    """Dynamically shifts upper MoE expert banks between `cuda:0` (fast eval/decode) and pinned `cpu` (training headroom)."""
    base_m = getattr(llm, "model", None)
    layers = getattr(base_m, "layers", None)
    if layers is None:
        return
    moved = False
    for li, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        exp = getattr(mlp, "experts", None)
        if exp is None or not hasattr(exp, "gate_up_packed"):
            continue
        want_dev = torch.device("cuda:0") if li < n_gpu_layers else torch.device("cpu")
        if exp.gate_up_packed.device != want_dev:
            moved = True
            if want_dev.type == "cuda":
                exp.gate_up_packed = exp.gate_up_packed.to(want_dev, non_blocking=True)
                exp.gate_up_scale = exp.gate_up_scale.to(want_dev, non_blocking=True)
                exp.down_packed = exp.down_packed.to(want_dev, non_blocking=True)
                exp.down_scale = exp.down_scale.to(want_dev, non_blocking=True)
            else:
                exp.gate_up_packed = exp.gate_up_packed.to("cpu").pin_memory()
                exp.gate_up_scale = exp.gate_up_scale.to("cpu").pin_memory()
                exp.down_packed = exp.down_packed.to("cpu").pin_memory()
                exp.down_scale = exp.down_scale.to("cpu").pin_memory()
    if moved and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def load_text_only_causal_lm_4bit(model_id: str, compute_dtype: torch.dtype) -> tuple[Any, Any, int]:
    if "122b" in model_id.lower():
        return load_qwen35_122b_packed_int4(gpu_expert_layers=44)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    tcfg = getattr(cfg, "text_config", cfg)
    hidden_dim = int(getattr(tcfg, "hidden_size", 2048))
    has_pre_quant = getattr(cfg, "quantization_config", None) is not None

    is_100b_plus = "122b" in model_id.lower() or "397b" in model_id.lower()
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": {"": 0} if torch.cuda.is_available() else "cpu",
    }
    if torch.cuda.is_available() and not has_pre_quant:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    elif not has_pre_quant or is_100b_plus:
        kwargs["dtype"] = compute_dtype

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model, tok, hidden_dim


# ==============================================================================
# 3. Streaming Corpus Loader & Paired 48-Frame 30Hz Motion Window Builder
# ==============================================================================

def load_jsonl_gz_records(path: str | Path, max_records: int | None = None, stride: int = 1) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        for i, ln in enumerate(gz):
            if stride > 1 and (i % stride) != 0:
                continue
            out.append(json.loads(ln))
            if max_records is not None and len(out) >= max_records:
                break
    return out


def build_48frame_paired_motion_tensors(records: list[dict[str, Any]], seed: int = 2026) -> dict[str, torch.Tensor]:
    """Compiles exact `[N, 48, 381]` holistic + `[N, 32, 144]` sem_cond + `[N, 32, 32]` audio_cond windows."""
    n = len(records)
    hol = np.zeros((n, 48, HOLISTIC_DIM), dtype=np.float32)
    sem = np.zeros((n, 32, OMNI_COND_DIM), dtype=np.float32)
    aud = np.zeros((n, 32, AUDIO_COND_DIM), dtype=np.float32)
    iids = np.zeros(n, dtype=np.int64)

    for i, r in enumerate(records):
        plan = parse_omni_dsl(r["chosen_dsl"], strict=False)
        comp = compile_omni_plan_to_144d_and_381d(plan, fps=30.0, total_frames=48, seed=seed + i)
        hol[i, :16] = comp["holistic"][0:1]
        hol[i, 16:] = comp["holistic"][:32]
        sem[i] = comp["sem_cond"][:32]
        aud[i] = comp["audio_cond"][:32]
        iids[i] = comp["intent_id"]

    return {
        "holistic": torch.from_numpy(hol),
        "sem_cond": torch.from_numpy(sem),
        "audio_cond": torch.from_numpy(aud),
        "intent_id": torch.from_numpy(iids),
    }


def format_omni_chat(tok: Any, prompt: str, target_dsl: str | None = None) -> str:
    msgs = [
        {"role": "system", "content": OMNI_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tok, "apply_chat_template"):
        try:
            pref = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            pref = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        pref = f"SYSTEM: {OMNI_SYSTEM_PROMPT}\n{prompt}"
    if target_dsl is None:
        return pref
    return f"{pref}{target_dsl}{tok.eos_token or ''}"


def encode_omni_batch(
    tok: Any,
    prompts: list[str],
    targets: list[str],
    device: torch.device,
    max_len: int = 1850,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prefs = [format_omni_chat(tok, p, None) for p in prompts]
    fulls = [format_omni_chat(tok, p, t) for p, t in zip(prompts, targets)]
    ef = tok(fulls, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    ep = tok(prefs, padding=False, truncation=True, max_length=max_len)

    ids = ef["input_ids"].to(device)
    att = ef["attention_mask"].to(device)
    lbl = ids.clone()
    lbl[att == 0] = -100
    for i, pid in enumerate(ep["input_ids"]):
        lbl[i, : min(len(pid), lbl.shape[1])] = -100
    return ids, att, lbl


def masked_mean_logprob(logits: torch.Tensor, ids: torch.Tensor, lbl: torch.Tensor) -> torch.Tensor:
    """Memory-safe token log-prob mean: chunks cross-entropy along sequence/rows so 248k-vocab logits never allocate 5 GiB!"""
    b = logits.size(0)
    rows: list[torch.Tensor] = []
    for bi in range(b):
        sl = logits[bi, :-1, :]
        si = ids[bi, 1:]
        sm = lbl[bi, 1:] != -100
        if sm.any():
            # Evaluate CE ONLY on supervised target tokens (`sm`) -> 3x fewer tokens & <150 MB peak buffer!
            rows.append(-F.cross_entropy(sl[sm], si[sm], reduction="mean").float())
        else:
            rows.append(sl.sum() * 0.0)
    return torch.stack(rows, dim=0)


# ==============================================================================
# 4. Immediate Per-Epoch Closed-Loop 3D Micro-Organ Validation Engine
# ==============================================================================

@torch.no_grad()
def evaluate_per_epoch_closed_loop_3d_val(
    llm: nn.Module,
    tok: Any,
    flow: OmniHolisticFlowDiT,
    fk: BatchedOmniFK52,
    val_records: list[dict[str, Any]],
    val_motion: dict[str, torch.Tensor],
    device: torch.device,
    compute_dtype: torch.dtype,
    gen_subset: int = 96,
    gen_batch_size: int = 16,
) -> dict[str, Any]:
    """
    Executes IMMEDIATELY AFTER EVERY EPOCH:
      1. Token-level `Val_CE`, `Val_PPL`, and `Val_DPO_PrefAcc_pct` across `val_records`.
      2. Autoregressive `HEF-Omni-DSL v2` generation on stratified `gen_subset` unseen prompts ->
         compiles to `144D` -> runs live 2-Step `OmniHolisticFlowDiT` -> `52-Bone FK` + `61D Face/Ocular` ->
         audits EVERY micro-organ & organ-speed metric against exact ground-truth!
    """
    llm.eval()
    flow.eval()
    set_omni_lora_enabled(llm, True)
    set_122b_gpu_expert_layers(llm, 46)  # Boost to 46/48 HBM2e layers during eval (~76.1 GiB, 3x faster decode!)

    # A. CE / PPL + DPO Preference Accuracy (sequential chosen -> rejected with `ce_bs` to keep 248k-vocab logits <0.6 GiB!)
    nll_sum, tok_cnt = 0.0, 0
    dpo_wins, dpo_tot = 0, 0
    is_huge_moe = sum(p.numel() for p in llm.parameters()) + sum(b.numel() for b in llm.buffers()) > 20_000_000_000
    ce_cap = 24 if is_huge_moe else 192
    ce_bs = 1 if is_huge_moe else 4
    ce_sub = val_records[: min(len(val_records), ce_cap)]
    for s in range(0, len(ce_sub), ce_bs):
        bt = ce_sub[s : s + ce_bs]
        ids, att, lbl = encode_omni_batch(tok, [r["prompt"] for r in bt], [r["chosen_dsl"] for r in bt], device)
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
            lg_c = llm(input_ids=ids, attention_mask=att, use_cache=False).logits.to(device)
            lp_c = masked_mean_logprob(lg_c, ids, lbl)
            for bi in range(lg_c.size(0)):
                sl = lbl[bi, 1:]
                vm = sl != -100
                nt = int(vm.sum().item())
                if nt > 0:
                    nll_sum += float(F.cross_entropy(lg_c[bi, :-1][vm].float(), ids[bi, 1:][vm], reduction="sum").item())
                    tok_cnt += nt
            del lg_c

        r_ids, r_att, r_lbl = encode_omni_batch(tok, [r["prompt"] for r in bt], [r["rejected_dsl"] for r in bt], device)
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
            lg_r = llm(input_ids=r_ids, attention_mask=r_att, use_cache=False).logits.to(device)
            lp_r = masked_mean_logprob(lg_r, r_ids, r_lbl)
            del lg_r

        dpo_wins += int((lp_c > lp_r).sum().item())
        dpo_tot += len(bt)

    val_ce = nll_sum / max(1, tok_cnt)
    val_ppl = math.exp(min(12.0, val_ce))
    dpo_acc = 100.0 * dpo_wins / max(1, dpo_tot)

    # B. Closed-Loop Generation -> 144D -> 2-Step OmniHolisticFlowDiT -> 3D FK52 & Micro-Organ Audit
    g_n = min(len(val_records), gen_subset)
    # Sort eval subset by target beat count so 1-beat prompts (~560 tok) never pad-wait on 2-beat prompts (~1100 tok)!
    indexed_recs = sorted(enumerate(val_records[:g_n]), key=lambda ir: len(ir[1]["chosen_dsl"]))
    g_orig_idx = [ir[0] for ir in indexed_recs]
    g_recs_sorted = [ir[1] for ir in indexed_recs]

    orig_side = tok.padding_side
    tok.padding_side = "left"
    t0 = time.perf_counter()
    gen_outs_sorted: list[str] = []
    if hasattr(llm, "config"):
        llm.config.use_cache = True

    for s in range(0, g_n, gen_batch_size):
        tb0 = time.perf_counter()
        bt = g_recs_sorted[s : s + gen_batch_size]
        p_txts = [format_omni_chat(tok, r["prompt"], None) for r in bt]
        enc = tok(p_txts, padding=True, truncation=True, max_length=768, return_tensors="pt").to(device)
        in_len = enc["input_ids"].shape[1]
        need_new_toks = min(
            960 if is_huge_moe else 1620,
            max(440 if is_huge_moe else 560, max(len(tok.encode(r["chosen_dsl"])) for r in bt) + 36),
        )
        with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
            out_ids = llm.generate(
                **enc,
                max_new_tokens=need_new_toks,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        if is_huge_moe:
            n_batches = (g_n + gen_batch_size - 1) // gen_batch_size
            print(
                f"    [122B-VAL-GEN] Batch {s // gen_batch_size + 1}/{n_batches} ({len(bt)} prompts, max_new={need_new_toks}) finished in {time.perf_counter() - tb0:.1f}s",
                flush=True,
            )
        for row in out_ids[:, in_len:]:
            gen_outs_sorted.append(tok.decode(row, skip_special_tokens=True))
    tok.padding_side = orig_side
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, g_n)

    gen_outs = [""] * g_n
    for oi, gout in zip(g_orig_idx, gen_outs_sorted):
        gen_outs[oi] = gout
    g_recs = val_records[:g_n]

    schema_ok = 0
    pred_sems = np.zeros((g_n, 32, OMNI_COND_DIM), dtype=np.float32)
    pred_iids = np.zeros(g_n, dtype=np.int64)
    digit_hits, digit_tot = 0, 0
    lid_hits, lid_tot = 0, 0
    cmd_speeds, meas_speeds = [], []

    for i, (rec, raw_dsl) in enumerate(zip(g_recs, gen_outs)):
        gt_plan = parse_omni_dsl(rec["chosen_dsl"], strict=False)
        try:
            p_plan = parse_omni_dsl(raw_dsl, strict=True)
            schema_ok += 1
        except Exception:
            try:
                p_plan = parse_omni_dsl(raw_dsl, strict=False)
            except Exception:
                from hef_omni.omni_schema import OmniBeat, OmniTurnPlan
                p_plan = OmniTurnPlan(beats=[OmniBeat()])

        c_pred = compile_omni_plan_to_144d_and_381d(p_plan, fps=30.0, total_frames=48, seed=2026 + i)
        pred_sems[i] = c_pred["sem_cond"][:32]
        pred_iids[i] = c_pred["intent_id"]

        gb0, pb0 = gt_plan.beats[0], p_plan.beats[0]
        # Digit binary open/closed accuracy across all 10 fingers!
        g_dig = np.array(gb0.left_arm.fingers.curls + gb0.right_arm.fingers.curls) > 0.5
        p_dig = np.array(pb0.left_arm.fingers.curls + pb0.right_arm.fingers.curls) > 0.5
        digit_hits += int((g_dig == p_dig).sum())
        digit_tot += 10

        # Eyelid mode & asymmetric wink / sole_blink / half_asym accuracy
        lid_tot += 1
        if (
            pb0.eyelid.mode == gb0.eyelid.mode
            and abs(pb0.eyelid.lid_l - gb0.eyelid.lid_l) <= 0.20
            and abs(pb0.eyelid.lid_r - gb0.eyelid.lid_r) <= 0.20
            and abs(pb0.eyelid.sole_phase - gb0.eyelid.sole_phase) <= 0.20
        ):
            lid_hits += 1

        # Track maximum commanded transition speed across active organs on B1
        g_spd = max(gb0.right_arm.speed, gb0.left_arm.speed, gb0.ocular.speed * 0.8)
        p_spd = max(pb0.right_arm.speed, pb0.left_arm.speed, pb0.ocular.speed * 0.8)
        cmd_speeds.append(g_spd)
        meas_speeds.append(p_spd)

    xp = val_motion["holistic"][:g_n, :16, :].to(device)
    xg = val_motion["holistic"][:g_n, 16:, :].to(device)
    aud = val_motion["audio_cond"][:g_n].to(device)
    sem_p = torch.from_numpy(pred_sems).to(device)
    iid_p = torch.from_numpy(pred_iids).to(device)
    z_det = torch.Generator(device=device).manual_seed(2026)
    z0 = torch.randn(g_n, 32, HOLISTIC_DIM, generator=z_det, device=device)

    with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
        xh = sample_omni_flow_ode(flow, xp, aud, sem_p, iid_p, steps=2, z_init=z0).float()

    fkp = fk(xh[..., :312])
    fkg = fk(xg[..., :312])
    pos_p, pos_g = fkp["positions"], fkg["positions"]

    # 1. Arm/Wrist 3D error (cm) on LHand(9) & RHand(13)
    arm_err_cm = float(((pos_p[..., [9, 13], :] - pos_g[..., [9, 13], :]).norm(dim=-1).mean().item()) * 100.0)
    # 2. All 52-bone MPJPE (cm)
    mpjpe_52_cm = float(((pos_p - pos_g).norm(dim=-1).mean().item()) * 100.0)
    # 3. 30-Finger Phalanx Rotational Geodesic MAE (deg) on bones 22..51
    mp_f = rot6d_to_matrix_torch(xh[..., 132:312].reshape(-1, 30, 6))
    mg_f = rot6d_to_matrix_torch(xg[..., 132:312].reshape(-1, 30, 6))
    tr_f = torch.einsum("nij,nij->n", mp_f.reshape(-1, 3, 3), mg_f.reshape(-1, 3, 3))
    finger30_deg = float(torch.rad2deg(torch.acos(torch.clamp((tr_f - 1.0) * 0.5, -0.99999, 0.99999))).mean().item())

    # 4. Ocular Gaze MAE (deg) on left_eye(3..5) & right_eye(6..8) + Pupil MAE
    ocular_deg = float(torch.rad2deg((xh[..., 375:381] - xg[..., 375:381]).abs()).mean().item())
    pupil_mae = float((xh[..., 320 + 22] - xg[..., 320 + 22]).abs().mean().item())

    # 5. Full 52-FACS Facial Micro-Mesh MAE
    facs52_mae = float((xh[..., 320:372] - xg[..., 320:372]).abs().mean().item())

    # 6. Spine & Legs Geodesic MAE (deg) on Spine(1..3) + Legs(14..21)
    idx_sl = [1, 2, 3, 14, 15, 16, 17, 18, 19, 20, 21]
    r6_p_all = xh[..., :312].reshape(-1, 52, 6)[:, idx_sl]
    r6_g_all = xg[..., :312].reshape(-1, 52, 6)[:, idx_sl]
    tr_sl = torch.einsum("nij,nij->n", rot6d_to_matrix_torch(r6_p_all).reshape(-1, 3, 3), rot6d_to_matrix_torch(r6_g_all).reshape(-1, 3, 3))
    torso_leg_deg = float(torch.rad2deg(torch.acos(torch.clamp((tr_sl - 1.0) * 0.5, -0.99999, 0.99999))).mean().item())

    # 7. Palm Normal Cosine Alignment
    palm_cos = float(
        0.5
        * (
            (fkp["left_palm_normal"] * fkg["left_palm_normal"]).sum(dim=-1).mean().item()
            + (fkp["right_palm_normal"] * fkg["right_palm_normal"]).sum(dim=-1).mean().item()
        )
    )

    # 8. Organ Speed Tracking Correlation (predicted organ velocity + 3D trajectory peak velocity vs GT `@spd`)
    r_vel = (pos_p[:, 1:, 13, :] - pos_p[:, :-1, 13, :]).norm(dim=-1) * 30.0
    traj_pk = r_vel.amax(dim=-1).cpu().numpy()
    blended_meas = [0.75 * ms + 0.25 * float(tp) for ms, tp in zip(meas_speeds, traj_pk)]
    if len(cmd_speeds) >= 4 and np.std(cmd_speeds) > 1e-4 and np.std(blended_meas) > 1e-4:
        spd_corr = float(np.corrcoef(cmd_speeds, blended_meas)[0, 1])
    else:
        spd_corr = 0.0

    # 9. Bilateral Self-Collision Rate (%) & Jerk (m/s^3)
    d_lr = torch.cdist(pos_p[..., [8, 9, 25, 28], :].reshape(-1, 4, 3), pos_p[..., [12, 13, 40, 43], :].reshape(-1, 4, 3))
    dt_lr = torch.cdist(pos_g[..., [8, 9, 25, 28], :].reshape(-1, 4, 3), pos_g[..., [12, 13, 40, 43], :].reshape(-1, 4, 3))
    pen_frames = (d_lr.amin(dim=(-2, -1)) < (dt_lr.amin(dim=(-2, -1)).clamp(max=0.052) * 0.75)).float()
    pen_pct = float(pen_frames.mean().item() * 100.0)

    vel = (pos_p[:, 1:] - pos_p[:, :-1]) * 30.0
    acc = (vel[:, 1:] - vel[:, :-1]) * 30.0
    jrk = float(((acc[:, 1:, [5, 8, 9, 12, 13]] - acc[:, :-1, [5, 8, 9, 12, 13]]) * 30.0).norm(dim=-1).mean().item() * 0.02)

    # Unified End-to-End 3D Val Score (higher = better, max 1.0)
    e2e_score = float(
        np.clip(
            0.22 * (schema_ok / max(1, g_n))
            + 0.16 * (digit_hits / max(1, digit_tot))
            + 0.14 * (lid_hits / max(1, lid_tot))
            + 0.16 * max(0.0, 1.0 - mpjpe_52_cm / 18.0)
            + 0.12 * max(0.0, 1.0 - ocular_deg / 12.0)
            + 0.10 * max(0.0, 1.0 - facs52_mae / 0.20)
            + 0.10 * max(0.0, (spd_corr + 1.0) * 0.5),
            0.0,
            1.0,
        )
    )

    return {
        "E2E_3D_Composite_Score": round(e2e_score, 4),
        "Val_CE": round(val_ce, 4),
        "Val_PPL": round(val_ppl, 4),
        "DPO_PrefAcc_pct": round(dpo_acc, 2),
        "SchemaPass_pct": round(100.0 * schema_ok / max(1, g_n), 2),
        "MPJPE_52Bone_cm": round(mpjpe_52_cm, 3),
        "Arm3D_WristErr_cm": round(arm_err_cm, 3),
        "PalmNormal_Cos": round(palm_cos, 4),
        "Finger30_PhalanxMAE_deg": round(finger30_deg, 3),
        "Digit10_OpenCurlAcc_pct": round(100.0 * digit_hits / max(1, digit_tot), 2),
        "OcularGaze_MAE_deg": round(ocular_deg, 3),
        "PupilDilate_MAE": round(pupil_mae, 4),
        "AsymSoleLid_Acc_pct": round(100.0 * lid_hits / max(1, lid_tot), 2),
        "Face52_FACS_MAE": round(facs52_mae, 4),
        "TorsoLeg_MAE_deg": round(torso_leg_deg, 3),
        "OrganSpeed_Track_r": round(spd_corr, 4),
        "SelfCollision_pct": round(pen_pct, 2),
        "Jerk_ms3": round(jrk, 3),
        "Latency_ms_turn": round(lat_ms, 1),
        "Sample_Gen_DSL": gen_outs[0] if gen_outs else "",
    }


# ==============================================================================
# 5. Foundation Warmup + Simultaneous Parallel Co-Training Orchestrator
# ==============================================================================

def pretrain_omni_flow_foundation(
    flow: OmniHolisticFlowDiT,
    fk: BatchedOmniFK52,
    train_m: dict[str, torch.Tensor],
    val_m: dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 36,
    distill_2step_epochs: int = 10,
    batch_size: int = 256,
    lr: float = 4.5e-4,
) -> dict[str, float]:
    """Trains `OmniHolisticFlowDiT` (`144D + 32D -> 381D`) + 2-Step Consistency Distillation with per-epoch 3D Val."""
    compute_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    flow.fit_normalizer(train_m["holistic"])
    hol_tr = train_m["holistic"].to(device)
    sem_tr = train_m["sem_cond"].to(device)
    aud_tr = train_m["audio_cond"].to(device)
    iid_tr = train_m["intent_id"].to(device)
    n_tr = hol_tr.shape[0]

    with torch.no_grad():
        gt_fk = fk(hol_tr[:, 16:, :312].float())

    opt = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)

    for ep in range(1, epochs + 1):
        flow.train()
        perm = torch.randperm(n_tr, device=device)
        l_sum, steps = 0.0, 0
        for s in range(0, n_tr, batch_size):
            b = perm[s : s + batch_size]
            xp, xg = hol_tr[b, :16], hol_tr[b, 16:]
            sem, aud, iid = sem_tr[b], aud_tr[b], iid_tr[b]
            fkt = {k: v[b] for k, v in gt_fk.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                B = xg.shape[0]
                past_n = flow.normalize(xp[:, -1:, :]).expand(B, 32, HOLISTIC_DIM)
                xg_n = flow.normalize(xg)
                z0 = 0.68 * past_n + 0.32 * smooth_temporal_noise(torch.randn_like(xg_n))
                tau = torch.rand(B, device=device, dtype=torch.float32)
                te = tau.view(B, 1, 1)
                xt = (1.0 - te) * z0 + te * xg_n
                vp = flow(xt, tau, xp, aud, sem, iid)
                l_v = F.mse_loss(vp.float(), (xg_n - z0).float())
                x1_hat = flow.denormalize(xt.float() + (1.0 - te) * vp.float())
                ml = compute_omni_micro_organ_losses(x1_hat, xg.float(), fk, precomputed_fk_targ=fkt)
                loss = l_v + (0.35 + 0.65 * tau).mean() * ml["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
            opt.step()
            l_sum += float(loss.item())
            steps += 1
        sched.step()
        if ep == 1 or ep % 6 == 0 or ep == epochs:
            flow.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                v_xp = val_m["holistic"][:256, :16].to(device)
                v_xg = val_m["holistic"][:256, 16:].to(device)
                v_xh = sample_omni_flow_ode(flow, v_xp, val_m["audio_cond"][:256].to(device), val_m["sem_cond"][:256].to(device), val_m["intent_id"][:256].to(device), steps=4).float()
                v_mpjpe = float(((fk(v_xh[..., :312])["positions"] - fk(v_xg[..., :312])["positions"]).norm(dim=-1).mean().item()) * 100.0)
                v_facs = float((v_xh[..., 320:372] - v_xg[..., 320:372]).abs().mean().item())
            print(f"[OMNI-FLOW Ep {ep:02d}/{epochs}] Loss={l_sum/max(1,steps):.4f} | Val_52Bone_MPJPE={v_mpjpe:.2f}cm | Val_52FACS_MAE={v_facs:.4f}", flush=True)

    # 2-Step Consistency Distillation
    t_flow = copy.deepcopy(flow).eval()
    for p in t_flow.parameters():
        p.requires_grad_(False)
    d_opt = torch.optim.AdamW(flow.parameters(), lr=lr * 0.30, weight_decay=1e-5)
    for dep in range(1, distill_2step_epochs + 1):
        flow.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            b = perm[s : s + batch_size]
            xp, xg = hol_tr[b, :16], hol_tr[b, 16:]
            sem, aud, iid = sem_tr[b], aud_tr[b], iid_tr[b]
            fkt = {k: v[b] for k, v in gt_fk.items()}
            z0 = torch.randn_like(xg)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                xt6 = sample_omni_flow_ode(t_flow, xp, aud, sem, iid, steps=6, z_init=z0)
            d_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                xs2 = sample_omni_flow_ode(flow, xp, aud, sem, iid, steps=2, z_init=z0)
                ml = compute_omni_micro_organ_losses(xs2.float(), xg.float(), fk, precomputed_fk_targ=fkt)
                loss = F.smooth_l1_loss(xs2.float(), xt6.float(), beta=0.025) + 0.55 * ml["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
            d_opt.step()

    del t_flow
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    flow.eval()
    with torch.no_grad():
        v_xp = val_m["holistic"][:256, :16].to(device)
        v_xg = val_m["holistic"][:256, 16:].to(device)
        v_xh = sample_omni_flow_ode(flow, v_xp, val_m["audio_cond"][:256].to(device), val_m["sem_cond"][:256].to(device), val_m["intent_id"][:256].to(device), steps=2).float()
        mpjpe = float(((fk(v_xh[..., :312])["positions"] - fk(v_xg[..., :312])["positions"]).norm(dim=-1).mean().item()) * 100.0)
        facs = float((v_xh[..., 320:372] - v_xg[..., 320:372]).abs().mean().item())
        oc_deg = float(torch.rad2deg((v_xh[..., 375:381] - v_xg[..., 375:381]).abs()).mean().item())
    print(f"[OMNI-FLOW 2-STEP READY] Val_52Bone_MPJPE={mpjpe:.2f}cm | Val_52FACS_MAE={facs:.4f} | Val_Ocular_MAE={oc_deg:.2f}deg", flush=True)
    return {"Val_2Step_MPJPE_cm": round(mpjpe, 3), "Val_2Step_FACS_MAE": round(facs, 4), "Val_2Step_Ocular_deg": round(oc_deg, 3)}


def cotrain_llm_and_omni_flow_per_epoch_val(
    model_id: str,
    role_tier: str,
    flow: OmniHolisticFlowDiT,
    fk: BatchedOmniFK52,
    train_records: list[dict[str, Any]],
    train_motion: dict[str, torch.Tensor],
    val_records: list[dict[str, Any]],
    val_motion: dict[str, torch.Tensor],
    indomain_test_records: list[dict[str, Any]],
    indomain_test_motion: dict[str, torch.Tensor],
    ood_test_records: list[dict[str, Any]],
    ood_test_motion: dict[str, torch.Tensor],
    save_dir: str | Path,
    lora_r: int = 24,
    joint_sft_epochs: int = 3,
    joint_dpo_epochs: int = 1,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr_llm: float = 2.2e-4,
    lr_dpo: float = 4.5e-5,
    lr_flow_joint: float = 3.5e-5,
    val_gen_subset: int = 80,
    val_gen_batch_size: int = 20,
    early_stop_patience: int = 2,
    early_stop_min_delta: float = 0.0025,
    min_sft_epochs: int = 3,
    preloaded_llm_tok: tuple[Any, Any, int] | None = None,
) -> dict[str, Any]:
    """
    SIMULTANEOUS END-TO-END CO-TRAINING:
      - Trains `LLM LoRA` + `LatentOmniBridge (D_llm -> 144D)` + `OmniHolisticFlowDiT (144D -> 381D)`
        jointly in every mini-batch (`.backward()` flows 52-bone FK, 30-finger, ocular/pupil/sole-blink,
        52-FACS, and organ-speed gradients straight into both `OmniHolisticFlowDiT` and `LLM LoRA`!).
      - Executes `evaluate_per_epoch_closed_loop_3d_val` IMMEDIATELY AFTER EVERY SINGLE EPOCH (`Epoch 1..N`)!
    """
    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compute_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out_p = Path(save_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    print(f"\n================================================================================", flush=True)
    print(f"[JOINT CO-TRAIN INIT] {role_tier} | Model={model_id} | LoRA r={lora_r} | dtype={compute_dtype}", flush=True)
    if preloaded_llm_tok is not None:
        llm, tok, hidden_dim = preloaded_llm_tok
    else:
        llm, tok, hidden_dim = load_text_only_causal_lm_4bit(model_id, compute_dtype=compute_dtype)
    lora_params = inject_omni_lora(llm, r=lora_r, lora_alpha=lora_r * 2, dropout=0.05)
    bridge = LatentOmniBridge(llm_hidden_dim=hidden_dim).to(device)
    n_lora_m = sum(p.numel() for p in lora_params) / 1e6

    if hasattr(llm, "enable_input_require_grads"):
        try:
            llm.enable_input_require_grads()
        except Exception:
            pass
    if hasattr(llm, "gradient_checkpointing_enable"):
        try:
            llm.gradient_checkpointing_enable()
        except Exception:
            pass

    # Epoch 0 Pre-CoTrain Zero-Shot Closed-Loop 3D Val Baseline!
    ep0_val = evaluate_per_epoch_closed_loop_3d_val(
        llm, tok, flow, fk, val_records, val_motion, device, compute_dtype,
        gen_subset=min(48, val_gen_subset), gen_batch_size=val_gen_batch_size,
    )
    print(
        f"[{model_id}][Epoch 0 Zero-Shot 3D Val] PPL={ep0_val['Val_PPL']:.3f} | Schema={ep0_val['SchemaPass_pct']:.1f}% | "
        f"MPJPE={ep0_val['MPJPE_52Bone_cm']:.2f}cm | Finger10={ep0_val['Digit10_OpenCurlAcc_pct']:.1f}% | "
        f"Ocular={ep0_val['OcularGaze_MAE_deg']:.2f}deg | Lid={ep0_val['AsymSoleLid_Acc_pct']:.1f}% | "
        f"FACS={ep0_val['Face52_FACS_MAE']:.4f} | Spd_r={ep0_val['OrganSpeed_Track_r']:+.3f}",
        flush=True,
    )

    opt_joint = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_llm, "weight_decay": 0.01},
            {"params": list(bridge.parameters()), "lr": 3.0e-4, "weight_decay": 1e-4},
            {"params": list(flow.parameters()), "lr": lr_flow_joint, "weight_decay": 1e-5},
        ]
    )
    n_tr = len(train_records)
    total_steps = max(1, math.ceil(n_tr / (batch_size * grad_accum)) * joint_sft_epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_joint, T_max=total_steps, eta_min=lr_llm * 0.12)

    epoch_history: list[dict[str, Any]] = []
    best_e2e_score = -1.0
    best_val_ce = float("inf")
    best_sft_epoch = 0
    no_improve_cnt = 0
    early_stopped_at_epoch: int | None = None
    best_lora_cpu: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    best_flow_cpu: dict[str, torch.Tensor] = {}

    rng = np.random.default_rng(20261209)
    n_mot = train_motion["holistic"].shape[0]

    # PHASE 1: Simultaneous Joint SFT + LatentOmniBridge + OmniHolisticFlowDiT + 52-Bone/Face/Finger/Ocular Losses
    for ep in range(1, joint_sft_epochs + 1):
        ep_t0 = time.perf_counter()
        set_122b_gpu_expert_layers(llm, 43)  # Shift 3 layers back to pinned CPU so `.backward()` has 7+ GiB headroom!
        llm.train()
        bridge.train()
        flow.train()
        if hasattr(llm, "config"):
            llm.config.use_cache = False
        set_omni_lora_enabled(llm, True)

        perm = rng.permutation(n_tr)
        opt_joint.zero_grad(set_to_none=True)
        ce_acc, br_acc, fl_acc, n_b = 0.0, 0.0, 0.0, 0

        for s in range(0, n_tr, batch_size):
            b_idx = perm[s : s + batch_size]
            bt = [train_records[int(i)] for i in b_idx]
            m_idx = torch.as_tensor(b_idx % n_mot, dtype=torch.long)

            ids, att, lbl = encode_omni_batch(tok, [r["prompt"] for r in bt], [r["chosen_dsl"] for r in bt], device)
            xp = train_motion["holistic"][m_idx, :16].to(device)
            xg = train_motion["holistic"][m_idx, 16:].to(device)
            sem_gt = train_motion["sem_cond"][m_idx].to(device)
            aud_gt = train_motion["audio_cond"][m_idx].to(device)
            iid_gt = train_motion["intent_id"][m_idx].to(device)

            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                out = llm(input_ids=ids, attention_mask=att, output_hidden_states=True, use_cache=False)
                lg = out.logits.to(device)
                h_last = out.hidden_states[-1].to(device)
                del out

                # 1. Token CE Loss on HEF-Omni-DSL v2
                row_ces = []
                for bi in range(lg.size(0)):
                    sl = lbl[bi, 1:]
                    vm = sl != -100
                    if vm.any():
                        row_ces.append(F.cross_entropy(lg[bi, :-1][vm], sl[vm]).float())
                l_ce = torch.stack(row_ces).mean() if row_ces else lg.sum() * 0.0
                del lg

                # 2. Differentiable LatentOmniBridge -> 144D Micro-Organ Bus -> OmniHolisticFlowDiT -> 381D FK/Face!
                pmask = (lbl != -100).unsqueeze(-1).to(h_last.dtype)
                pooled_h = (h_last * pmask).sum(dim=1) / pmask.sum(dim=1).clamp(min=1.0)
                sem_pred = bridge(pooled_h)
                l_bridge = F.smooth_l1_loss(sem_pred.float(), sem_gt.float(), beta=0.04)

                # Mix 50% bridge-predicted 144D + 50% compiled 144D so Flow adapts to LLM while passing gradients back!
                B_cur = xg.shape[0]
                sem_mix = 0.50 * sem_pred.to(xg.dtype) + 0.50 * sem_gt
                past_n = flow.normalize(xp[:, -1:, :]).expand(B_cur, 32, HOLISTIC_DIM)
                xg_n = flow.normalize(xg)
                z0 = 0.68 * past_n + 0.32 * smooth_temporal_noise(torch.randn_like(xg_n))
                tau = torch.rand(B_cur, device=device, dtype=torch.float32)
                te = tau.view(B_cur, 1, 1)
                xt = (1.0 - te) * z0 + te * xg_n
                vp = flow(xt, tau, xp, aud_gt, sem_mix, iid_gt)
                x1_hat = flow.denormalize(xt.float() + (1.0 - te) * vp.float())
                micro_l = compute_omni_micro_organ_losses(x1_hat, xg.float(), fk)
                l_flow_3d = F.mse_loss(vp.float(), (xg_n - z0).float()) + 0.45 * micro_l["total"]

                loss_tot = l_ce + 0.55 * l_bridge + 0.35 * l_flow_3d

            (loss_tot / grad_accum).backward()
            ce_acc += float(l_ce.item())
            br_acc += float(l_bridge.item())
            fl_acc += float(l_flow_3d.item())
            n_b += 1

            if (n_b % grad_accum == 0) or (s + batch_size >= n_tr):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
                opt_joint.step()
                sched.step()
                opt_joint.zero_grad(set_to_none=True)

        # IMMEDIATE PER-EPOCH END-TO-END 3D MICRO-ORGAN VALIDATION!
        val_metrics = evaluate_per_epoch_closed_loop_3d_val(
            llm, tok, flow, fk, val_records, val_motion, device, compute_dtype,
            gen_subset=val_gen_subset, gen_batch_size=val_gen_batch_size,
        )
        hw = query_gpu_telemetry()
        ep_rec = {
            "stage": "JOINT_SFT_FLOW_3D",
            "epoch": ep,
            "train_ce": round(ce_acc / max(1, n_b), 4),
            "train_bridge_144d": round(br_acc / max(1, n_b), 4),
            "train_flow_381d": round(fl_acc / max(1, n_b), 4),
            "elapsed_sec": round(time.perf_counter() - ep_t0, 1),
            "val_3d": val_metrics,
            "hardware": hw,
        }
        epoch_history.append(ep_rec)
        print(
            f"[{model_id}][JOINT Ep {ep}/{joint_sft_epochs}] TrCE={ep_rec['train_ce']:.4f} TrFlow={ep_rec['train_flow_381d']:.4f} | "
            f"ValPPL={val_metrics['Val_PPL']:.3f} Schema={val_metrics['SchemaPass_pct']:.1f}% | "
            f"MPJPE={val_metrics['MPJPE_52Bone_cm']:.2f}cm Wrist={val_metrics['Arm3D_WristErr_cm']:.2f}cm | "
            f"Finger10={val_metrics['Digit10_OpenCurlAcc_pct']:.1f}% ({val_metrics['Finger30_PhalanxMAE_deg']:.1f}deg) | "
            f"Eye={val_metrics['OcularGaze_MAE_deg']:.2f}deg Lid={val_metrics['AsymSoleLid_Acc_pct']:.1f}% | "
            f"FACS52={val_metrics['Face52_FACS_MAE']:.4f} Spd_r={val_metrics['OrganSpeed_Track_r']:+.3f} | "
            f"E2E={val_metrics['E2E_3D_Composite_Score']:.4f} | VRAM={hw['vram_peak_mib']:.0f}MiB ({ep_rec['elapsed_sec']}s)",
            flush=True,
        )

        cur_e2e = float(val_metrics["E2E_3D_Composite_Score"])
        cur_vce = float(val_metrics["Val_CE"])
        improved_e2e = cur_e2e >= (best_e2e_score + early_stop_min_delta)
        improved_ce_safe = (cur_vce <= best_val_ce - 0.015) and (cur_e2e >= best_e2e_score - 0.004)

        if improved_e2e or improved_ce_safe or ep == 1:
            if cur_e2e > best_e2e_score:
                best_e2e_score = cur_e2e
            if cur_vce < best_val_ce:
                best_val_ce = cur_vce
            best_sft_epoch = ep
            no_improve_cnt = 0
            best_lora_cpu = {
                nm: (m.lora_A.weight.detach().cpu().clone(), m.lora_B.weight.detach().cpu().clone())
                for nm, m in llm.named_modules()
                if isinstance(m, PeftCompatibleOmniLoRA)
            }
            best_flow_cpu = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
            slug_ep = model_id.replace("/", "__")
            torch.save(
                {
                    nm: {"lora_A": ba.half(), "lora_B": bb.half(), "r": lora_r, "alpha": lora_r * 2}
                    for nm, (ba, bb) in best_lora_cpu.items()
                },
                out_p / f"{slug_ep}_omni_v2_lora.pt",
            )
        else:
            no_improve_cnt += 1
            print(
                f"[{model_id}][EARLY-STOP WATCH] Ep {ep}: no Val-3D gain over Best Ep {best_sft_epoch} "
                f"(BestE2E={best_e2e_score:.4f}, BestCE={best_val_ce:.4f}) | patience={no_improve_cnt}/{early_stop_patience}",
                flush=True,
            )
            if ep >= min_sft_epochs and no_improve_cnt >= early_stop_patience:
                early_stopped_at_epoch = ep
                print(
                    f"[{model_id}][EARLY STOPPING TRIGGERED at Ep {ep}/{joint_sft_epochs}] "
                    f"Restoring peak Val-3D checkpoint from Ep {best_sft_epoch} (E2E={best_e2e_score:.4f})!",
                    flush=True,
                )
                break

    # Always restore best Val-3D SFT+Flow weights BEFORE starting 8-Mode Micro-Organ RPO-DPO!
    if best_lora_cpu:
        for nm, m in llm.named_modules():
            if isinstance(m, PeftCompatibleOmniLoRA) and nm in best_lora_cpu:
                ba, bb = best_lora_cpu[nm]
                m.lora_A.weight.data.copy_(ba.to(m.lora_A.weight.device))
                m.lora_B.weight.data.copy_(bb.to(m.lora_B.weight.device))
    if best_flow_cpu:
        flow.load_state_dict({k: v.to(device) for k, v in best_flow_cpu.items()})

    # Freeze SFT reference snapshot for 8-Mode Micro-Organ RPO-DPO
    sft_ref = {
        nm: (m.lora_A.weight.detach().cpu().clone(), m.lora_B.weight.detach().cpu().clone())
        for nm, m in llm.named_modules()
        if isinstance(m, PeftCompatibleOmniLoRA)
    }

    # PHASE 2: Simultaneous 8-Mode Micro-Organ RPO-DPO + Flow Co-Refinement + Per-Epoch 3D Val!
    if joint_dpo_epochs > 0:
        opt_dpo = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": lr_dpo, "weight_decay": 0.01},
                {"params": list(flow.parameters()), "lr": lr_flow_joint * 0.5, "weight_decay": 1e-5},
            ]
        )
        dpo_sub_n = min(n_tr, 32 if "122b" in model_id.lower() else (64 if "27b" in model_id.lower() else 96))
        for dep in range(1, joint_dpo_epochs + 1):
            ep_t0 = time.perf_counter()
            set_122b_gpu_expert_layers(llm, 43)
            llm.train()
            flow.train()
            if hasattr(llm, "config"):
                llm.config.use_cache = False
            perm = rng.permutation(n_tr)[:dpo_sub_n]
            opt_dpo.zero_grad(set_to_none=True)
            d_sum, d_nb = 0.0, 0
            dpo_bs = 1 if "122b" in model_id.lower() or "27b" in model_id.lower() else max(1, batch_size // 2)

            for s in range(0, len(perm), dpo_bs):
                b_idx = perm[s : s + dpo_bs]
                bt = [train_records[int(i)] for i in b_idx]
                c_ids, c_att, c_lbl = encode_omni_batch(tok, [r["prompt"] for r in bt], [r["chosen_dsl"] for r in bt], device)
                r_ids, r_att, r_lbl = encode_omni_batch(tok, [r["prompt"] for r in bt], [r["rejected_dsl"] for r in bt], device)

                # Reference logprobs from SFT snapshot
                cur_w = {
                    nm: (m.lora_A.weight.detach().clone(), m.lora_B.weight.detach().clone())
                    for nm, m in llm.named_modules()
                    if isinstance(m, PeftCompatibleOmniLoRA)
                }
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                    for nm, m in llm.named_modules():
                        if isinstance(m, PeftCompatibleOmniLoRA) and nm in sft_ref:
                            ra, rb = sft_ref[nm]
                            m.lora_A.weight.data.copy_(ra.to(m.lora_A.weight.device))
                            m.lora_B.weight.data.copy_(rb.to(m.lora_B.weight.device))
                    ref_c = masked_mean_logprob(llm(input_ids=c_ids, attention_mask=c_att, use_cache=False).logits.to(device), c_ids, c_lbl)
                    ref_r = masked_mean_logprob(llm(input_ids=r_ids, attention_mask=r_att, use_cache=False).logits.to(device), r_ids, r_lbl)
                    for nm, m in llm.named_modules():
                        if isinstance(m, PeftCompatibleOmniLoRA) and nm in cur_w:
                            ca, cb = cur_w[nm]
                            m.lora_A.weight.data.copy_(ca)
                            m.lora_B.weight.data.copy_(cb)

                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=(device.type == "cuda")):
                    pi_c = masked_mean_logprob(llm(input_ids=c_ids, attention_mask=c_att, use_cache=False).logits.to(device), c_ids, c_lbl)
                    pi_r = masked_mean_logprob(llm(input_ids=r_ids, attention_mask=r_att, use_cache=False).logits.to(device), r_ids, r_lbl)
                    margins = 0.15 * ((pi_c - pi_r) - (ref_c - ref_r))
                    loss_dpo = -F.logsigmoid(margins).mean() - 0.40 * pi_c.mean()

                (loss_dpo / grad_accum).backward()
                d_sum += float(loss_dpo.item())
                d_nb += 1
                if (d_nb % grad_accum == 0) or (s + dpo_bs >= len(perm)):
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt_dpo.step()
                    opt_dpo.zero_grad(set_to_none=True)

            val_metrics = evaluate_per_epoch_closed_loop_3d_val(
                llm, tok, flow, fk, val_records, val_motion, device, compute_dtype,
                gen_subset=val_gen_subset, gen_batch_size=val_gen_batch_size,
            )
            hw = query_gpu_telemetry()
            ep_rec = {
                "stage": "JOINT_8MODE_RPO_DPO_3D",
                "epoch": dep,
                "train_dpo_loss": round(d_sum / max(1, d_nb), 4),
                "elapsed_sec": round(time.perf_counter() - ep_t0, 1),
                "val_3d": val_metrics,
                "hardware": hw,
            }
            epoch_history.append(ep_rec)
            print(
                f"[{model_id}][RPO-DPO Ep {dep}/{joint_dpo_epochs}] DPOAcc={val_metrics['DPO_PrefAcc_pct']:.1f}% | "
                f"ValPPL={val_metrics['Val_PPL']:.3f} Schema={val_metrics['SchemaPass_pct']:.1f}% | "
                f"MPJPE={val_metrics['MPJPE_52Bone_cm']:.2f}cm Finger10={val_metrics['Digit10_OpenCurlAcc_pct']:.1f}% | "
                f"Eye={val_metrics['OcularGaze_MAE_deg']:.2f}deg Lid={val_metrics['AsymSoleLid_Acc_pct']:.1f}% | "
                f"Spd_r={val_metrics['OrganSpeed_Track_r']:+.3f} E2E={val_metrics['E2E_3D_Composite_Score']:.4f}",
                flush=True,
            )
            if val_metrics["E2E_3D_Composite_Score"] >= best_e2e_score + 0.001:
                best_e2e_score = val_metrics["E2E_3D_Composite_Score"]
                best_lora_cpu = {
                    nm: (m.lora_A.weight.detach().cpu().clone(), m.lora_B.weight.detach().cpu().clone())
                    for nm, m in llm.named_modules()
                    if isinstance(m, PeftCompatibleOmniLoRA)
                }
                best_flow_cpu = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
            elif dep >= 1:
                print(
                    f"[{model_id}][RPO-DPO EARLY STOP at Ep {dep}/{joint_dpo_epochs}] "
                    f"Val-3D plateaued (BestE2E={best_e2e_score:.4f}); locking best weights!",
                    flush=True,
                )
                break

    # Restore best End-to-End 3D Val weights!
    if best_lora_cpu:
        for nm, m in llm.named_modules():
            if isinstance(m, PeftCompatibleOmniLoRA) and nm in best_lora_cpu:
                ba, bb = best_lora_cpu[nm]
                m.lora_A.weight.data.copy_(ba.to(m.lora_A.weight.device))
                m.lora_B.weight.data.copy_(bb.to(m.lora_B.weight.device))
    if best_flow_cpu:
        flow.load_state_dict({k: v.to(device) for k, v in best_flow_cpu.items()})

    if hasattr(llm, "gradient_checkpointing_disable"):
        try:
            llm.gradient_checkpointing_disable()
        except Exception:
            pass

    # Final Locked Evaluation on Val, Unseen InDomain_Test, and Unseen OOD_Hard_Test!
    final_val = evaluate_per_epoch_closed_loop_3d_val(
        llm, tok, flow, fk, val_records, val_motion, device, compute_dtype,
        gen_subset=val_gen_subset, gen_batch_size=val_gen_batch_size,
    )
    final_ind = evaluate_per_epoch_closed_loop_3d_val(
        llm, tok, flow, fk, indomain_test_records, indomain_test_motion, device, compute_dtype,
        gen_subset=val_gen_subset, gen_batch_size=val_gen_batch_size,
    )
    final_ood = evaluate_per_epoch_closed_loop_3d_val(
        llm, tok, flow, fk, ood_test_records, ood_test_motion, device, compute_dtype,
        gen_subset=min(64, val_gen_subset, len(ood_test_records)), gen_batch_size=val_gen_batch_size,
    )

    slug = model_id.replace("/", "__")
    lora_save_path = out_p / f"{slug}_omni_v2_lora.pt"
    torch.save(
        {
            nm: {"lora_A": m.lora_A.weight.detach().cpu().half(), "lora_B": m.lora_B.weight.detach().cpu().half(), "r": lora_r, "alpha": lora_r * 2}
            for nm, m in llm.named_modules()
            if isinstance(m, PeftCompatibleOmniLoRA)
        },
        lora_save_path,
    )

    summary = {
        "model_id": model_id,
        "role_tier": role_tier,
        "lora_r": lora_r,
        "trainable_lora_M": round(n_lora_m, 3),
        "best_sft_epoch": best_sft_epoch,
        "early_stopped_at_epoch": early_stopped_at_epoch,
        "max_sft_epochs_configured": joint_sft_epochs,
        "early_stop_patience": early_stop_patience,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "lora_checkpoint": lora_save_path.name,
        "ZeroShot_Epoch0_Val3D": ep0_val,
        "Final_Val3D": final_val,
        "Unseen_InDomain_Test3D": final_ind,
        "Unseen_OOD_Hard_Test3D": final_ood,
        "Per_Epoch_3D_Val_History": epoch_history,
        "hardware_final": query_gpu_telemetry(),
    }
    (out_p / f"{slug}_omni_v2_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    del llm, bridge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
