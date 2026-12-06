"""Self-Contained LoRA / QLoRA SFT + Kinematic-Preference DPO Trainer & Multi-Teacher Distiller."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGET_LINEAR_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkvz",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class PeftCompatibleLoRALinear(nn.Module):
    """Zero-external-PEFT-dependency LoRA adapter supporting both FP16/BF16 and bitsandbytes 4-bit base layers."""

    def __init__(self, base_layer: nn.Module, r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        in_f = getattr(base_layer, "in_features", None)
        out_f = getattr(base_layer, "out_features", None)
        if in_f is None or out_f is None:
            raise ValueError(f"Unsupported linear layer type: {type(base_layer)}")

        self.in_features = int(in_f)
        self.out_features = int(out_f)
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = float(lora_alpha) / float(r)
        self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        dev = next(base_layer.parameters()).device
        self.lora_A = nn.Linear(self.in_features, r, bias=False, device=dev, dtype=torch.float32)
        self.lora_B = nn.Linear(r, self.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_f32 = self.dropout(x.to(torch.float32))
        delta = self.lora_B(self.lora_A(x_f32)) * self.scaling
        return base_out + delta.to(base_out.dtype)


def inject_lora_adapters(
    model: nn.Module,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_suffixes: Iterable[str] = TARGET_LINEAR_SUFFIXES,
) -> list[nn.Parameter]:
    suffixes = tuple(target_suffixes)
    for p in model.parameters():
        p.requires_grad_(False)

    trainable: list[nn.Parameter] = []
    skip_substrings = ("visual", "vision", "audio", "multi_modal", "mm_projector", "lm_head")
    for name, module in list(model.named_modules()):
        if isinstance(module, PeftCompatibleLoRALinear):
            continue
        if any(sk in name.lower() for sk in skip_substrings):
            continue
        has_io = hasattr(module, "in_features") and hasattr(module, "out_features")
        if has_io and any(name.endswith(f".{s}") or name == s for s in suffixes):
            parts = name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            wrapped = PeftCompatibleLoRALinear(module, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
            setattr(parent, parts[-1], wrapped)
            trainable.extend(wrapped.lora_A.parameters())
            trainable.extend(wrapped.lora_B.parameters())
    return trainable


def compute_masked_sequence_logprobs(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Fused-CUDA cross-entropy sequence log-prob (avoids 256k-vocab float32 log_softmax memory spike!)."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = response_mask[:, 1:].float()
    b_sz, seq_l, vocab = shift_logits.shape
    token_lp = -F.cross_entropy(
        shift_logits.view(b_sz * seq_l, vocab),
        shift_labels.view(b_sz * seq_l),
        reduction="none",
    ).view(b_sz, seq_l).float()
    denom = shift_mask.sum(dim=-1).clamp(min=1.0)
    return (token_lp * shift_mask).sum(dim=-1) / denom


def compute_kinematic_dpo_loss(
    policy_chosen_lp: torch.Tensor,
    policy_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    beta: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Reference-anchored Direct Preference Optimization loss + implicit preference accuracy
    rewarding anatomically valid inward-palm & clean open/closed eyelid plans over corrupted plans.
    """
    pi_logratios = policy_chosen_lp - policy_rejected_lp
    ref_logratios = ref_chosen_lp - ref_rejected_lp
    margins = beta * (pi_logratios - ref_logratios)
    loss = -F.logsigmoid(margins).mean()
    pref_acc = (margins > 0).float().mean()
    return loss, pref_acc
