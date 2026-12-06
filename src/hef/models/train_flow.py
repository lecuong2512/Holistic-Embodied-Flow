"""Rectified Flow + 2-Step Consistency Distillation Trainer, Ablation Runner (A0..A3), and ONNX Exporter."""

from __future__ import annotations

import copy
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from hef.eval.metrics_suite import compute_full_hef_evaluation_metrics, format_auroc_telemetry_line
from hef.models.fk_and_losses import BatchedCanonicalFK52, compute_holistic_geometric_losses
from hef.models.holistic_flow_dit import (
    HolisticFlowDiT,
    HolisticFlowTwoStepOnnxWrapper,
    sample_rectified_flow_ode,
)
from hef.models.rvq_mlp_baseline import RVQMlpBaseline
from hef.retarget.avatar_sdf_and_ik import OPEN_VRM_PROFILES, apply_hef_post_filter
from hef.schema import AUDIO_COND_DIM, HOLISTIC_DIM, SEM_COND_DIM


def query_live_hardware_telemetry() -> dict[str, Any]:
    """Captures real-time GPU VRAM (alloc/peak/total), GPU Temp/Util, System RAM, and Disk telemetry."""
    ram = psutil.virtual_memory()
    info: dict[str, Any] = {
        "gpu_name": "CPU",
        "vram_alloc_mib": 0.0,
        "vram_peak_mib": 0.0,
        "vram_total_mib": 0.0,
        "vram_smi_used_mib": 0.0,
        "gpu_temp_c": 0,
        "gpu_util_pct": 0,
        "ram_used_gb": round(ram.used / 1e9, 2),
        "ram_total_gb": round(ram.total / 1e9, 2),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["vram_alloc_mib"] = round(torch.cuda.memory_allocated(0) / (1024**2), 1)
        info["vram_peak_mib"] = round(torch.cuda.max_memory_allocated(0) / (1024**2), 1)
        info["vram_total_mib"] = round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1)
        try:
            smi = (
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=temperature.gpu,utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=3,
                )
                .decode()
                .strip()
                .split(",")
            )
            if len(smi) >= 3:
                info["gpu_temp_c"] = int(smi[0].strip())
                info["gpu_util_pct"] = int(smi[1].strip())
                info["vram_smi_used_mib"] = float(smi[2].strip())
        except Exception:
            pass
    return info


def load_npz_split_dataset(npz_path: str | Path) -> dict[str, torch.Tensor]:
    data = np.load(npz_path)
    return {
        "holistic": torch.from_numpy(data["holistic"].astype(np.float32)),
        "audio_cond": torch.from_numpy(data["audio_cond"].astype(np.float32)),
        "sem_cond": torch.from_numpy(data["sem_cond"].astype(np.float32)),
        "palm_mask": torch.from_numpy(data["palm_mask"].astype(np.float32)),
        "intent_id": torch.from_numpy(data["intent_id"].astype(np.int64)),
    }


@torch.no_grad()
def evaluate_variant_on_split(
    model: nn.Module,
    arch: str,
    split_tensors: dict[str, torch.Tensor],
    fk: BatchedCanonicalFK52,
    device: torch.device,
    ode_steps: int = 2,
    post_filter: str = "c2_sdf",
    avatar_key: str = "MIRAI_OpenVRM_Base",
    batch_size: int = 64,
    deterministic_seed: int = 2026,
) -> dict[str, float]:
    model.eval()
    hol = split_tensors["holistic"]
    aud = split_tensors["audio_cond"]
    sem = split_tensors["sem_cond"]
    iid = split_tensors["intent_id"]
    N = hol.shape[0]

    preds_list: list[np.ndarray] = []
    gen = torch.Generator(device=device)
    gen.manual_seed(deterministic_seed)

    # Warmup + timed latency measurement
    t0_lat = time.perf_counter()
    n_batches = 0
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        xp = hol[s:e, :16, :].to(device)
        ac = aud[s:e].to(device)
        sc = sem[s:e].to(device)
        it = iid[s:e].to(device)
        if arch == "rvq_mlp_baseline":
            out, _ = model(xp, ac, sc, it)
        else:
            z0 = torch.randn((e - s, 32, HOLISTIC_DIM), generator=gen, device=device, dtype=xp.dtype)
            out = sample_rectified_flow_ode(model, xp, ac, sc, it, steps=ode_steps, z_init=z0)
        preds_list.append(out.float().cpu().numpy())
        n_batches += 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_infer_ms = (time.perf_counter() - t0_lat) * 1000.0
    ms_per_chunk = total_infer_ms / max(1, N)

    raw_preds = np.concatenate(preds_list, axis=0)
    fk_cpu = BatchedCanonicalFK52()
    env = OPEN_VRM_PROFILES[avatar_key]
    filtered_preds = apply_hef_post_filter(raw_preds, fk=fk_cpu, envelope=env, mode=post_filter, fps=30.0)

    n_params = sum(p.numel() for p in model.parameters())
    params_m = n_params / 1e6
    size_mb = (n_params * 2.0) / (1024**2)  # FP16/ONNX deployment footprint

    return compute_full_hef_evaluation_metrics(
        pred_381d=filtered_preds,
        gt_381d=hol[:, 16:, :].numpy(),
        audio_cond=aud.numpy(),
        fk=fk_cpu,
        envelope=env,
        fps=30.0,
        params_m=params_m,
        model_size_mb=size_mb,
        latency_ms_per_chunk=ms_per_chunk,
        chunk_frames=32,
    )


def train_hef_variant(
    variant_name: str,
    train_tensors: dict[str, torch.Tensor],
    val_tensors: dict[str, torch.Tensor],
    save_dir: str | Path,
    arch: str = "holistic_flow_dit",
    coupled: bool = True,
    geom_loss: bool = True,
    d_model: int = 384,
    depth: int = 8,
    n_heads: int = 8,
    epochs: int = 60,
    distill_epochs: int = 12,
    batch_size: int = 64,
    lr: float = 3e-4,
    eval_every: int = 10,
    seed: int = 2026,
    report_fn: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    Trains an ablation variant (`A0_HEF_Full`, `A1`, `A2`, `A3`) on the identical locked `Train` split,
    runs 2-Step Rectified Flow Consistency Distillation for Flow variants, saves best checkpoint,
    and streams rich medical-AUROC + hardware telemetry at every `eval_every` epoch.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    save_p = Path(save_dir)
    save_p.mkdir(parents=True, exist_ok=True)

    fk = BatchedCanonicalFK52().to(device)
    if arch == "rvq_mlp_baseline":
        model: nn.Module = RVQMlpBaseline(hidden_dim=512, code_dim=192, num_quantizers=4).to(device)
    else:
        model = HolisticFlowDiT(d_model=d_model, depth=depth, n_heads=n_heads, coupled=coupled).to(device)
        model.fit_normalizer(train_tensors["holistic"])

    ds_hol = train_tensors["holistic"].to(device)
    ds_aud = train_tensors["audio_cond"].to(device)
    ds_sem = train_tensors["sem_cond"].to(device)
    ds_pmask = train_tensors["palm_mask"].to(device)
    ds_iid = train_tensors["intent_id"].to(device)
    n_train = ds_hol.shape[0]

    with torch.no_grad():
        gt_fk_all = fk(ds_hol[:, 16:, :312].float()) if geom_loss else None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    history: list[dict[str, Any]] = []
    best_auroc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(1, epochs + 1):
        model.train()
        ep_losses = {"total": 0.0, "flow": 0.0, "fk": 0.0, "palm": 0.0, "lid": 0.0, "skate": 0.0}
        n_steps = 0
        perm = torch.randperm(n_train, device=device)

        for s_idx in range(0, n_train, batch_size):
            b_idx = perm[s_idx : s_idx + batch_size]
            hol = ds_hol[b_idx]
            aud = ds_aud[b_idx]
            sem = ds_sem[b_idx]
            pmask = ds_pmask[b_idx]
            iid = ds_iid[b_idx]
            fk_targ_b = (
                {k: v[b_idx] for k, v in gt_fk_all.items()}
                if gt_fk_all is not None
                else None
            )

            x_past = hol[:, :16, :]
            x_gt = hol[:, 16:, :]
            opt.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                if arch == "rvq_mlp_baseline":
                    x_pred, vq_loss = model(x_past, aud, sem, iid)
                    g_dict = compute_holistic_geometric_losses(
                        x_pred.float(), x_gt.float(), pmask.float(), fk, enable_geom=geom_loss, precomputed_fk_targ=fk_targ_b
                    )
                    loss_flow = vq_loss.float()
                    loss_total = loss_flow + g_dict["total_geom"]
                else:
                    B = x_gt.shape[0]
                    past_last_n = model.normalize_state(x_past[:, -1:, :]).expand(B, 32, HOLISTIC_DIM)
                    x_gt_n = model.normalize_state(x_gt)
                    z0 = 0.65 * past_last_n + 0.35 * torch.randn_like(x_gt_n)
                    tau = torch.rand(B, device=device, dtype=torch.float32)
                    tau_exp = tau.view(B, 1, 1)
                    x_tau = (1.0 - tau_exp) * z0 + tau_exp * x_gt_n
                    v_target = x_gt_n - z0

                    # Classifier-free / conditioning robustness dropout (5%)
                    sem_in = sem * (torch.rand(B, 1, 1, device=device) > 0.05).to(sem.dtype)
                    v_pred = model(x_tau, tau, x_past, aud, sem_in, iid)
                    loss_flow = F.mse_loss(v_pred.float(), v_target.float())

                    # Single-step Euler clean state estimate x1_hat in physical 381D space
                    x1_hat_n = x_tau.float() + (1.0 - tau_exp) * v_pred.float()
                    x1_hat = model.denormalize_state(x1_hat_n)
                    geom_w = (0.35 + 0.65 * tau).mean()
                    g_dict = compute_holistic_geometric_losses(
                        x1_hat, x_gt.float(), pmask.float(), fk, enable_geom=geom_loss, precomputed_fk_targ=fk_targ_b
                    )
                    loss_total = loss_flow + geom_w * g_dict["total_geom"]

            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_losses["total"] += float(loss_total.item())
            ep_losses["flow"] += float(loss_flow.item())
            ep_losses["fk"] += float(g_dict["fk_pos"].item())
            ep_losses["palm"] += float(g_dict["palm_normal"].item())
            ep_losses["lid"] += float(g_dict["eyelid_bimodal"].item())
            ep_losses["skate"] += float(g_dict["foot_skate"].item())
            n_steps += 1

        sched.step()
        for k in ep_losses:
            ep_losses[k] = round(ep_losses[k] / max(1, n_steps), 5)

        if ep == 1 or ep % eval_every == 0 or ep == epochs:
            val_m = evaluate_variant_on_split(
                model,
                arch=arch,
                split_tensors=val_tensors,
                fk=fk,
                device=device,
                ode_steps=(1 if arch == "rvq_mlp_baseline" else 4),
                post_filter="c2_sdf",
            )
            hw = query_live_hardware_telemetry()
            rec = {
                "variant": variant_name,
                "stage": "flow_train",
                "epoch": ep,
                "lr": round(sched.get_last_lr()[0], 7),
                "losses": ep_losses,
                "val_metrics": val_m,
                "hardware": hw,
            }
            history.append(rec)
            if val_m["Composite_HEF_AUROC"] >= best_auroc:
                best_auroc = val_m["Composite_HEF_AUROC"]
                best_state = copy.deepcopy(model.state_dict())
            if report_fn is not None:
                report_fn(rec)
            else:
                print(
                    f"[{variant_name}][Ep {ep:03d}/{epochs}] "
                    f"Loss={ep_losses['total']:.4f} (Flow={ep_losses['flow']:.4f}, FK={ep_losses['fk']:.4f}, "
                    f"Palm={ep_losses['palm']:.4f}, Lid={ep_losses['lid']:.4f}) | "
                    f"{format_auroc_telemetry_line(val_m)} | "
                    f"VRAM={hw['vram_alloc_mib']:.0f}/{hw['vram_total_mib']:.0f}MiB (Peak {hw['vram_peak_mib']:.0f}MiB, {hw['gpu_temp_c']}C)"
                )

    model.load_state_dict(best_state)

    # Phase 2: 2-Step Rectified Flow Consistency Distillation (`10-step Teacher -> 2-step Student`)
    if arch == "holistic_flow_dit" and distill_epochs > 0:
        teacher = copy.deepcopy(model).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        d_opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.35, weight_decay=1e-5)

        for dep in range(1, distill_epochs + 1):
            model.train()
            d_loss_sum = 0.0
            d_steps = 0
            perm_d = torch.randperm(n_train, device=device)
            for s_idx in range(0, n_train, batch_size):
                b_idx = perm_d[s_idx : s_idx + batch_size]
                hol = ds_hol[b_idx]
                aud = ds_aud[b_idx]
                sem = ds_sem[b_idx]
                pmask = ds_pmask[b_idx]
                iid = ds_iid[b_idx]
                fk_targ_b = (
                    {k: v[b_idx] for k, v in gt_fk_all.items()}
                    if gt_fk_all is not None
                    else None
                )
                x_past = hol[:, :16, :]
                x_gt = hol[:, 16:, :]
                z0 = torch.randn_like(x_gt)

                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                    x_teacher_8 = sample_rectified_flow_ode(teacher, x_past, aud, sem, iid, steps=8, z_init=z0)

                d_opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                    x_student_2 = sample_rectified_flow_ode(model, x_past, aud, sem, iid, steps=2, z_init=z0)
                    loss_distill = F.smooth_l1_loss(x_student_2.float(), x_teacher_8.float(), beta=0.03)
                    g_dict = compute_holistic_geometric_losses(
                        x_student_2.float(), x_gt.float(), pmask.float(), fk, enable_geom=geom_loss, precomputed_fk_targ=fk_targ_b
                    )
                    loss_tot = loss_distill + 0.55 * g_dict["total_geom"]
                loss_tot.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                d_opt.step()
                d_loss_sum += float(loss_tot.item())
                d_steps += 1

            if dep == distill_epochs or dep % max(1, distill_epochs // 2) == 0:
                val_2s = evaluate_variant_on_split(
                    model, arch=arch, split_tensors=val_tensors, fk=fk, device=device, ode_steps=2, post_filter="c2_sdf"
                )
                hw = query_live_hardware_telemetry()
                rec_d = {
                    "variant": variant_name,
                    "stage": "2step_distill",
                    "epoch": dep,
                    "losses": {"distill_total": round(d_loss_sum / max(1, d_steps), 5)},
                    "val_metrics": val_2s,
                    "hardware": hw,
                }
                history.append(rec_d)
                print(
                    f"[{variant_name}][Distill 2-Step Ep {dep:02d}/{distill_epochs}] "
                    f"Loss={rec_d['losses']['distill_total']:.4f} | {format_auroc_telemetry_line(val_2s)} | "
                    f"VRAM={hw['vram_alloc_mib']:.0f}/{hw['vram_total_mib']:.0f}MiB"
                )

    ckpt_path = save_p / f"{variant_name}.pt"
    torch.save(
        {
            "variant": variant_name,
            "arch": arch,
            "coupled": coupled,
            "geom_loss": geom_loss,
            "d_model": d_model,
            "depth": depth,
            "n_heads": n_heads,
            "state_dict": model.state_dict(),
            "history": history,
        },
        ckpt_path,
    )
    (save_p / f"{variant_name}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"model": model, "checkpoint": str(ckpt_path), "history": history}


def export_holistic_flow_2step_onnx(
    flow_model: HolisticFlowDiT,
    onnx_out_path: str | Path,
) -> dict[str, Any]:
    """Exports single-graph 2-Step `HolisticFlowTwoStepOnnxWrapper` to standalone single-file ONNX."""
    out_p = Path(onnx_out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = copy.deepcopy(flow_model).cpu().float().eval()
    wrapper = HolisticFlowTwoStepOnnxWrapper(cpu_model).eval()

    z_noise = torch.randn(1, 32, HOLISTIC_DIM, dtype=torch.float32)
    x_past = torch.randn(1, 16, HOLISTIC_DIM, dtype=torch.float32)
    aud = torch.randn(1, 32, AUDIO_COND_DIM, dtype=torch.float32)
    sem = torch.randn(1, 32, SEM_COND_DIM, dtype=torch.float32)
    iid = torch.tensor([5], dtype=torch.int64)

    torch.onnx.export(
        wrapper,
        (z_noise, x_past, aud, sem, iid),
        str(out_p),
        input_names=["z_noise", "x_past", "audio_cond", "sem_cond", "intent_id"],
        output_names=["holistic_future_381d"],
        dynamic_axes={
            "z_noise": {0: "batch"},
            "x_past": {0: "batch"},
            "audio_cond": {0: "batch"},
            "sem_cond": {0: "batch"},
            "intent_id": {0: "batch"},
            "holistic_future_381d": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    # Consolidate any external data if PyTorch created a `.data` companion
    import onnx

    proto = onnx.load(str(out_p), load_external_data=True)
    onnx.save_model(proto, str(out_p), save_as_external_data=False)
    data_sidecar = Path(str(out_p) + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    size_mb = round(out_p.stat().st_size / (1024**2), 3)
    return {"onnx_path": str(out_p), "size_mb": size_mb}
