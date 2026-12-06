"""Paper 1 Architecture Baseline (A3): Conditional RVQ + MLP Sequence Predictor on identical 381D split."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hef.schema import AUDIO_COND_DIM, HEF_32_INTENTS, HOLISTIC_DIM, SEM_COND_DIM


class VectorQuantizerLayer(nn.Module):
    def __init__(self, num_codes: int = 256, code_dim: int = 192) -> None:
        super().__init__()
        self.codebook = nn.Embedding(num_codes, code_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = z.reshape(-1, z.shape[-1])
        dists = (
            flat.pow(2).sum(dim=-1, keepdim=True)
            - 2.0 * flat @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(dim=-1, keepdim=True).t()
        )
        indices = dists.argmin(dim=-1)
        z_q = self.codebook(indices).reshape_as(z)
        commit_loss = F.mse_loss(z, z_q.detach()) + 0.25 * F.mse_loss(z_q, z.detach())
        z_q_st = z + (z_q - z).detach()
        return z_q_st, commit_loss


class RVQMlpBaseline(nn.Module):
    """
    Reproduces Paper 1's discrete RVQ + 3-layer MLP policy paradigm on the identical
    `[16 past + 32 future]` 381D dataset split for fair Ablation A3 comparison.
    """

    def __init__(self, hidden_dim: int = 512, code_dim: int = 192, num_quantizers: int = 4) -> None:
        super().__init__()
        cond_in = HOLISTIC_DIM + AUDIO_COND_DIM + SEM_COND_DIM + 64
        self.intent_emb = nn.Embedding(len(HEF_32_INTENTS), 64)
        self.encoder = nn.Sequential(
            nn.Linear(cond_in, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, code_dim),
        )
        self.quantizers = nn.ModuleList([VectorQuantizerLayer(256, code_dim) for _ in range(num_quantizers)])
        self.decoder = nn.Sequential(
            nn.Linear(code_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, HOLISTIC_DIM),
        )

    def forward(
        self,
        x_past: torch.Tensor,
        audio_cond: torch.Tensor,
        sem_cond: torch.Tensor,
        intent_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Repeat last past frame as anchor observation (matching frame-reactive MLP servo in Paper 1)
        anchor = x_past[:, -1:, :].expand(-1, 32, -1)
        i_emb = self.intent_emb(intent_id.clamp(0, len(HEF_32_INTENTS) - 1)).unsqueeze(1).expand(-1, 32, -1)
        obs = torch.cat([anchor, audio_cond, sem_cond, i_emb], dim=-1)
        z = self.encoder(obs)

        residual = z
        z_sum = torch.zeros_like(z)
        vq_loss = z.new_zeros(())
        for q in self.quantizers:
            zq, closs = q(residual)
            z_sum = z_sum + zq
            residual = residual - zq.detach()
            vq_loss = vq_loss + closs

        out = anchor + self.decoder(z_sum)
        return out, vq_loss
