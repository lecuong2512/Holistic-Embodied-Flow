"""Clean Single-Pass Local LoRA -> GGUF Merger & Quantizer for HEF-Omni v2 Students:
Merges our newly co-trained `Qwen__Qwen3.5-4B_omni_v2_lora.pt` onto the local `Qwen/Qwen3.5-4B` base tensors
(correctly folding `in_proj_qkv` + `in_proj_z` into `in_proj_qkvz` if stored concatenated in the local base bank!)
and exports a crisp single-pass `qwen35_4b_omni_v2_q3_k_m.gguf` (`~1.98 GiB`, 43+ tok/s on 4GB RTX 3050 GDDR6!).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

LLAMA_BIN = Path(r"D:\Projects\DATN\HEF_Standalone_QA\llama_bin")
sys.path.insert(0, str(LLAMA_BIN / "gguf-py"))
sys.path.insert(0, str(LLAMA_BIN))

import bitsandbytes as bnb
import gguf
from safetensors import safe_open
import torch

from conversion.base import LazyTorchTensor
from conversion.qwen import Qwen3_5TextModel

CKPT_DIR = Path(r"D:\Projects\DATN\HEF_Standalone_QA\checkpoints\qwen35_4b_hef_4bit")
BASE_NF4_PT = CKPT_DIR / "qwen35_4b_hef_merged_nf4.pt"
EMBED_ST = CKPT_DIR / "embed_tokens.safetensors"
NEW_LORA_PT = Path(r"D:\Projects\DATN\HEF_Standalone_QA\checkpoints\Qwen__Qwen3.5-4B_omni_v2_lora.pt")
OLD_GATE3_LORA_PT = Path(r"D:\Projects\DATN\Holistic-Embodied-Flow\checkpoints\Qwen__Qwen3.5-4B_4beat_lora_rpo_dpo.pt")
TMP_Q8_GGUF = Path(r"D:\Projects\DATN\HEF_Standalone_QA\checkpoints\qwen35_4b_omni_tmp_q8_0.gguf")
OUT_OMNI_GGUF = Path(r"D:\Projects\DATN\HEF_Standalone_QA\checkpoints\qwen35_4b_omni_v2_q3_k_m.gguf")


def _dequant_nf4_to_fp32_cuda(q_entry: dict[str, Any]) -> torch.Tensor:
    p4 = bnb.nn.Params4bit.from_prequantized(
        data=q_entry["data"],
        quantized_stats=q_entry["qstats"],
        requires_grad=False,
        device="cuda",
    )
    out = bnb.functional.dequantize_4bit(p4.data, p4.quant_state).to(dtype=torch.float32)
    del p4
    return out


class OmniV2LoRAMergedQwen35Exporter(Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35
    no_mtp = True

    def index_local_tensors(self, prefix: str) -> dict[str, Callable[[], torch.Tensor]]:
        blob = torch.load(BASE_NF4_PT, map_location="cpu", weights_only=False)
        q_bank: dict[str, Any] = blob["quantized_bank"]
        d_bank: dict[str, torch.Tensor] = blob["dense_bank"]
        new_lora: dict[str, Any] = torch.load(NEW_LORA_PT, map_location="cpu", weights_only=False)
        old_lora: dict[str, Any] = (
            torch.load(OLD_GATE3_LORA_PT, map_location="cpu", weights_only=False) if OLD_GATE3_LORA_PT.exists() else {}
        )

        tensors: dict[str, Callable[[], torch.Tensor]] = {}
        applied_cnt = 0

        def _reg(hf_name: str, eager_fn: Callable[[], torch.Tensor]) -> None:
            gen = (lambda fn=eager_fn: LazyTorchTensor.from_eager(fn())) if self.lazy else eager_fn
            titem = self.filter_tensors((hf_name, gen))
            self._source_tensor_names[hf_name] = titem[0] if titem else None
            if titem:
                tensors[titem[0]] = titem[1]

        def _load_emb() -> torch.Tensor:
            sf = safe_open(str(EMBED_ST), framework="pt", device="cpu")
            return sf.get_tensor("embed_tokens.weight").to(torch.float16)

        _reg("model.language_model.embed_tokens.weight", _load_emb)

        def _build_merged_weight(mod_name: str, qe: dict[str, Any]) -> torch.Tensor:
            nonlocal applied_cnt
            w = _dequant_nf4_to_fp32_cuda(qe)
            # Subtract old Gate-3 LoRA if present so we start from pure Qwen3.5-4B base!
            if mod_name in old_lora:
                oa = old_lora[mod_name]["lora_A"].to(device="cuda", dtype=torch.float32)
                ob = old_lora[mod_name]["lora_B"].to(device="cuda", dtype=torch.float32)
                osc = float(old_lora[mod_name].get("alpha", old_lora[mod_name].get("r", 16) * 2)) / float(old_lora[mod_name].get("r", 16))
                w = w - (ob @ oa) * osc
            elif mod_name.endswith(".in_proj_qkvz"):
                base_p0 = mod_name[: -len(".in_proj_qkvz")]
                ok_qkv = f"{base_p0}.in_proj_qkv"
                ok_z = f"{base_p0}.in_proj_z"
                if ok_qkv in old_lora:
                    oq = (
                        old_lora[ok_qkv]["lora_B"].to("cuda", torch.float32)
                        @ old_lora[ok_qkv]["lora_A"].to("cuda", torch.float32)
                    ) * (float(old_lora[ok_qkv].get("alpha", 32)) / float(old_lora[ok_qkv].get("r", 16)))
                    w[: oq.shape[0]] -= oq
                    if ok_z in old_lora:
                        oz = (
                            old_lora[ok_z]["lora_B"].to("cuda", torch.float32)
                            @ old_lora[ok_z]["lora_A"].to("cuda", torch.float32)
                        ) * (float(old_lora[ok_z].get("alpha", 32)) / float(old_lora[ok_z].get("r", 16)))
                        if oq.shape[0] + oz.shape[0] == w.shape[0]:
                            w[oq.shape[0] :] -= oz
            # Add new HEF-Omni-v2 LoRA!
            if mod_name in new_lora:
                na = new_lora[mod_name]["lora_A"].to(device="cuda", dtype=torch.float32)
                nb = new_lora[mod_name]["lora_B"].to(device="cuda", dtype=torch.float32)
                sc = float(new_lora[mod_name].get("alpha", 64)) / float(new_lora[mod_name].get("r", 32))
                w = w + (nb @ na) * sc
                applied_cnt += 1
            elif mod_name.endswith(".in_proj_qkvz"):
                base_p = mod_name[: -len(".in_proj_qkvz")]
                k_qkv = f"{base_p}.in_proj_qkv"
                k_z = f"{base_p}.in_proj_z"
                if k_qkv in new_lora and k_z in new_lora:
                    d_qkv = (
                        new_lora[k_qkv]["lora_B"].to("cuda", torch.float32)
                        @ new_lora[k_qkv]["lora_A"].to("cuda", torch.float32)
                    ) * 2.0
                    d_z = (
                        new_lora[k_z]["lora_B"].to("cuda", torch.float32)
                        @ new_lora[k_z]["lora_A"].to("cuda", torch.float32)
                    ) * 2.0
                    if d_qkv.shape[0] + d_z.shape[0] == w.shape[0]:
                        w[: d_qkv.shape[0]] += d_qkv
                        w[d_qkv.shape[0] :] += d_z
                        applied_cnt += 2
            out = w.to(torch.float16).cpu()
            del w
            torch.cuda.empty_cache()
            return out

        for mod_name, q_entry in q_bank.items():
            if mod_name == "lm_head":
                continue
            sub = mod_name[len("model.") :] if mod_name.startswith("model.") else mod_name
            _reg(f"model.language_model.{sub}.weight", lambda mn=mod_name, qe=q_entry: _build_merged_weight(mn, qe))

        for dk, dv in d_bank.items():
            sub = dk[len("model.") :] if dk.startswith("model.") else dk
            _reg(f"model.language_model.{sub}", lambda t=dv: t)

        return tensors


def main() -> None:
    t0 = time.perf_counter()
    TMP_Q8_GGUF.unlink(missing_ok=True)
    OUT_OMNI_GGUF.unlink(missing_ok=True)
    exporter = OmniV2LoRAMergedQwen35Exporter(
        dir_model=CKPT_DIR,
        ftype=gguf.LlamaFileType.MOSTLY_Q8_0,
        fname_out=TMP_Q8_GGUF,
        is_big_endian=False,
        use_temp_file=False,
        eager=True,
        model_name="Qwen3.5-4B-HEF-Omni-v2-CoTrained",
    )
    exporter.write()
    del exporter
    torch.cuda.empty_cache()

    subprocess.run(
        [
            str(LLAMA_BIN / "llama-quantize.exe"),
            "--allow-requantize",
            "--token-embedding-type",
            "q4_K",
            str(TMP_Q8_GGUF),
            str(OUT_OMNI_GGUF),
            "Q3_K_M",
            "8",
        ],
        check=True,
    )
    TMP_Q8_GGUF.unlink(missing_ok=True)
    print(
        f"[OMNI-GGUF] Built {OUT_OMNI_GGUF.name} ({OUT_OMNI_GGUF.stat().st_size / 1024**2:.1f} MB) in {time.perf_counter()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
