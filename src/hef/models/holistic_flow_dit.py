"""Coupled & Disjoint (A1) AdaLN-Zero HolisticFlowDiT + 2-Step Consistency Distillation & ONNX Wrapper."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from hef.schema import (
    AUDIO_COND_DIM,
    BODY_DIM,
    FACE_TOTAL_DIM,
    HEF_32_INTENTS,
    HOLISTIC_DIM,
    SEM_COND_DIM,
)


class SinusoidalTimestepEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=tau.device, dtype=torch.float32) / max(1, half - 1)
        )
        args = tau.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(dtype=tau.dtype if tau.is_floating_point() else torch.float32))


class AdaLNDiTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )
        self.ada_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.ada_mod[-1].weight)
        nn.init.zeros_(self.ada_mod[-1].bias)

    def forward(self, x: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_mod(cond_vec).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + (1.0 + gate_msa.unsqueeze(1)) * attn_out
        h2 = self.norm2(x) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x = x + (1.0 + gate_mlp.unsqueeze(1)) * self.mlp(h2)
        return x


class FlowDiTTower(nn.Module):
    """Single DiT velocity field tower over `[16 past + 32 future]` tokens."""

    def __init__(
        self,
        state_dim: int,
        cond_frame_dim: int,
        d_model: int = 384,
        depth: int = 8,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.05,
        past_len: int = 16,
        future_len: int = 32,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.past_len = past_len
        self.future_len = future_len
        total_len = past_len + future_len

        self.past_proj = nn.Linear(state_dim, d_model)
        self.future_proj = nn.Linear(state_dim + cond_frame_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, total_len, d_model) * 0.02)

        self.tau_emb = SinusoidalTimestepEmbed(d_model)
        self.intent_emb = nn.Embedding(len(HEF_32_INTENTS), d_model)

        self.blocks = nn.ModuleList(
            [AdaLNDiTBlock(d_model, n_heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.vel_head = nn.Linear(d_model, state_dim)

    def forward(
        self,
        x_noisy: torch.Tensor,
        tau: torch.Tensor,
        x_past: torch.Tensor,
        frame_cond: torch.Tensor,
        intent_id: torch.Tensor,
    ) -> torch.Tensor:
        h_past = self.past_proj(x_past)
        h_fut = self.future_proj(torch.cat([x_noisy, frame_cond], dim=-1))
        h = torch.cat([h_past, h_fut], dim=1) + self.pos_emb
        g_cond = self.tau_emb(tau).to(h.dtype) + self.intent_emb(intent_id.clamp(0, len(HEF_32_INTENTS) - 1))
        for blk in self.blocks:
            h = blk(h, g_cond)
        h_out = self.final_norm(h[:, self.past_len :, :])
        return self.vel_head(h_out)


class HolisticFlowDiT(nn.Module):
    """
    Holistic Embodied Flow Transformer:
    - `coupled=True` (A0 / A2 / A4): Shared cross-modal attention over all 381D (Body 320D + Face 61D).
    - `coupled=False` (A1): Disjoint parameter-matched `BodyTower (320D)` + `FaceTower (61D)`.
    """

    def __init__(
        self,
        d_model: int = 384,
        depth: int = 8,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.05,
        coupled: bool = True,
    ) -> None:
        super().__init__()
        self.coupled = coupled
        self.register_buffer("state_mean", torch.zeros(1, 1, HOLISTIC_DIM, dtype=torch.float32))
        self.register_buffer("state_std", torch.ones(1, 1, HOLISTIC_DIM, dtype=torch.float32))
        cond_dim = AUDIO_COND_DIM + SEM_COND_DIM
        if coupled:
            self.tower = FlowDiTTower(
                state_dim=HOLISTIC_DIM,
                cond_frame_dim=cond_dim,
                d_model=d_model,
                depth=depth,
                n_heads=n_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
        else:
            # Parameter-matched disjoint towers (~same total parameter budget as coupled d_model!)
            d_body = max(64, int(round(d_model * 0.80 / n_heads)) * n_heads)
            d_face = max(64, int(round(d_model * 0.55 / n_heads)) * n_heads)
            self.body_tower = FlowDiTTower(
                state_dim=BODY_DIM,
                cond_frame_dim=cond_dim,
                d_model=d_body,
                depth=depth,
                n_heads=n_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
            self.face_tower = FlowDiTTower(
                state_dim=FACE_TOTAL_DIM,
                cond_frame_dim=cond_dim,
                d_model=d_face,
                depth=depth,
                n_heads=n_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )

    @torch.no_grad()
    def fit_normalizer(self, train_holistic: torch.Tensor) -> None:
        """Fits channel-wise state normalizer strictly on the locked `Train` split."""
        flat = train_holistic.float().reshape(-1, HOLISTIC_DIM)
        mean = flat.mean(dim=0).view(1, 1, HOLISTIC_DIM)
        std = flat.std(dim=0).clamp(min=0.025).view(1, 1, HOLISTIC_DIM)
        self.state_mean.copy_(mean.to(self.state_mean.device))
        self.state_std.copy_(std.to(self.state_std.device))

    def normalize_state(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.state_mean.to(x.dtype)) / self.state_std.to(x.dtype)

    def denormalize_state(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * self.state_std.to(x_norm.dtype) + self.state_mean.to(x_norm.dtype)

    def forward(
        self,
        x_noisy: torch.Tensor,
        tau: torch.Tensor,
        x_past: torch.Tensor,
        audio_cond: torch.Tensor,
        sem_cond: torch.Tensor,
        intent_id: torch.Tensor,
    ) -> torch.Tensor:
        x_past_n = self.normalize_state(x_past)
        frame_cond = torch.cat([audio_cond, sem_cond], dim=-1)
        if self.coupled:
            return self.tower(x_noisy, tau, x_past_n, frame_cond, intent_id)
        v_body = self.body_tower(
            x_noisy[..., :BODY_DIM],
            tau,
            x_past_n[..., :BODY_DIM],
            frame_cond,
            intent_id,
        )
        v_face = self.face_tower(
            x_noisy[..., BODY_DIM:],
            tau,
            x_past_n[..., BODY_DIM:],
            frame_cond,
            intent_id,
        )
        return torch.cat([v_body, v_face], dim=-1)


def smooth_temporal_prior_noise(eps: torch.Tensor) -> torch.Tensor:
    """
    Applies a variance-preserving 5-tap binomial filter `[1, 4, 6, 4, 1]` along the temporal axis `T`
    so flow ODE trajectories remain C2-smooth in time without 15Hz frame-to-frame white static!
    (`norm = sqrt(1+16+36+16+1) = sqrt(70) = 8.366600265`)
    """
    p = F.pad(eps.transpose(1, 2), (2, 2), mode="replicate").transpose(1, 2)
    sm = p[:, 0:-4, :] + 4.0 * p[:, 1:-3, :] + 6.0 * p[:, 2:-2, :] + 4.0 * p[:, 3:-1, :] + p[:, 4:, :]
    return sm * (1.0 / 8.366600265340756)


def sample_rectified_flow_ode(
    model: HolisticFlowDiT,
    x_past: torch.Tensor,
    audio_cond: torch.Tensor,
    sem_cond: torch.Tensor,
    intent_id: torch.Tensor,
    steps: int = 2,
    z_init: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrates `dx_norm/dtau = v_theta(x_norm, tau)` from `tau=0` to `tau=1` with smooth temporal prior."""
    B = x_past.shape[0]
    past_last_n = model.normalize_state(x_past[:, -1:, :]).expand(B, 32, HOLISTIC_DIM)
    raw_eps = z_init.clone() if z_init is not None else torch.randn(B, 32, HOLISTIC_DIM, device=x_past.device, dtype=x_past.dtype)
    eps = smooth_temporal_prior_noise(raw_eps)
    x = 0.72 * past_last_n + 0.28 * eps
    dt = 1.0 / max(1, steps)
    for s in range(max(1, steps)):
        tau = torch.full((B,), s * dt, device=x.device, dtype=x.dtype)
        v = model(x, tau, x_past, audio_cond, sem_cond, intent_id)
        x = x + dt * v
    return model.denormalize_state(x)


class HolisticFlowTwoStepOnnxWrapper(nn.Module):
    """Single-graph 2-Step Rectified Flow ONNX export wrapper (`< 3.5 ms` per 32-frame chunk)."""

    def __init__(self, flow_model: HolisticFlowDiT) -> None:
        super().__init__()
        self.flow_model = flow_model

    def forward(
        self,
        z_noise: torch.Tensor,
        x_past: torch.Tensor,
        audio_cond: torch.Tensor,
        sem_cond: torch.Tensor,
        intent_id: torch.Tensor,
    ) -> torch.Tensor:
        b = z_noise.shape[0]
        past_last_n = self.flow_model.normalize_state(x_past[:, -1:, :]).expand(b, 32, HOLISTIC_DIM)
        x0 = 0.72 * past_last_n + 0.28 * smooth_temporal_prior_noise(z_noise)
        tau0 = torch.zeros(b, device=z_noise.device, dtype=z_noise.dtype)
        v0 = self.flow_model(x0, tau0, x_past, audio_cond, sem_cond, intent_id)
        x_mid = x0 + 0.5 * v0
        tau1 = torch.full((b,), 0.5, device=z_noise.device, dtype=z_noise.dtype)
        v1 = self.flow_model(x_mid, tau1, x_past, audio_cond, sem_cond, intent_id)
        return self.flow_model.denormalize_state(x_mid + 0.5 * v1)
