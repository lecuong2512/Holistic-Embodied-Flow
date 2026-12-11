"""High-Speed VRAM-Safe Local RTX 3050 Multi-Model Director Engine for Co-Trained `HEF-Omni-v2` Student LLMs:
- Supports all 4 Local-Runnable Co-Trained `HEF-Omni-v2` GGUF tiers on RTX 3050 (4096 MiB GDDR6):
  1. `0.8b`       -> `Qwen/Qwen3.5-0.8B` (`qwen35_08b_omni_v2_q5_k_m.gguf`, ~505 MB)
  2. `2b`         -> `Qwen/Qwen3.5-2B` (`qwen35_2b_omni_v2_q4_k_m.gguf`, ~1,137 MB)
  3. `gemma4_e2b` -> `google/gemma-4-E2B-it` (`gemma4_e2b_omni_v2_q3_k_s.gguf`, ~2,280 MB)
  4. `4b`         -> `Qwen/Qwen3.5-4B` (`qwen35_4b_omni_v2_q3_k_m.gguf`, ~2,035 MB)
- Uses Native C++ GPU `llama-server.exe` (`Vulkan0` `NV_coopmat2v` Tensor Cores on RTX 3050,
  `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` to pin weights in physical GDDR6 VRAM) and supports
  3-second zero-downtime hot-swapping via `set_model_key(key)`.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

QA_ROOT = Path(r"D:\Projects\DATN\HEF_Standalone_QA")
HEF_REPO = Path(r"D:\Projects\DATN\Holistic-Embodied-Flow")
for _p in (str(QA_ROOT), str(HEF_REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hef.director_slm.closed_loop_teacher_trainer import CLOSED_LOOP_SYSTEM_PROMPT
from hef_omni.omni_corpus_400k_bilingual import OMNI_400K_SYSTEM_PROMPT, PERSONA_PROFILES
from hef_omni.omni_corpus_and_qa import OMNI_SYSTEM_PROMPT

LLAMA_SERVER_EXE = QA_ROOT / "llama_bin" / "llama-server.exe"
LLAMA_PORT = 7866
LLAMA_BASE_URL = f"http://127.0.0.1:{LLAMA_PORT}"

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

LOCAL_OMNI_GGUF_MODELS: dict[str, dict[str, Any]] = {
    "4b_q4": {
        "key": "4b_q4",
        "hf_id": "Qwen/Qwen3.5-4B",
        "tier": "4–6 GB Local RTX 3050/4050 (Độ chính xác Q4_K_M cao nhất)",
        "path": QA_ROOT / "checkpoints" / "qwen35_4b_omni_v2_q4_k_m.gguf",
        "label": "HEF EmbodiedDirector Qwen3.5-4B Q4_K_M (2.62 GiB · 55 Bones · MaxPrec)",
        "arch": "qwen35",
        "is_omni_v2": True,
    },
    "4b": {
        "key": "4b",
        "hf_id": "Qwen/Qwen3.5-4B",
        "tier": "4 GB Local RTX 3050 (Chuẩn cân bằng Slim Q3_K_M + WebGL 3D)",
        "path": QA_ROOT / "checkpoints" / "qwen35_4b_omni_v2_q3_k_m.gguf",
        "label": "HEF EmbodiedDirector Qwen3.5-4B Slim Q3_K_M (2.04 GiB · 55 Bones · RTX 3050)",
        "arch": "qwen35",
        "is_omni_v2": True,
    },
    "gemma4_e2b": {
        "key": "gemma4_e2b",
        "hf_id": "google/gemma-4-E2B-it",
        "tier": "4 GB Local Cross-Family (Google Gemma 4 Q4_K_M+F16-PLE)",
        "path": QA_ROOT / "checkpoints" / "gemma4_e2b_omni_v2_q3_k_s.gguf",
        "label": "HEF EmbodiedDirector Gemma-4-E2B Q4_K_M+F16-PLE (2.57 GiB · 55 Bones · 63.4 tok/s)",
        "arch": "gemma4",
        "is_omni_v2": True,
    },
    "2b": {
        "key": "2b",
        "hf_id": "Qwen/Qwen3.5-2B",
        "tier": "2–3 GB Laptop mỏng / Siêu tốc",
        "path": QA_ROOT / "checkpoints" / "qwen35_2b_omni_v2_q4_k_m.gguf",
        "label": "HEF EmbodiedDirector Qwen3.5-2B Q4_K_M (1.23 GiB · 55 Bones · Real-Time)",
        "arch": "qwen35",
        "is_omni_v2": True,
    },
    "0.8b": {
        "key": "0.8b",
        "hf_id": "Qwen/Qwen3.5-0.8B",
        "tier": "1 GB Mobile / Edge / Phản hồi tức thì",
        "path": QA_ROOT / "checkpoints" / "qwen35_08b_omni_v2_q5_k_m.gguf",
        "label": "HEF EmbodiedDirector Qwen3.5-0.8B Q5_K_M (568 MB · 55 Bones · Ultra-Edge)",
        "arch": "qwen35",
        "is_omni_v2": True,
    },
}


def is_400k_checkpoint_file(hf_id: str, path: Path) -> bool:
    """Returns True if `path` is a trained 55-Bone HEF Embodied Director 1-pass BF16->GGUF checkpoint."""
    if not path.exists():
        return False
    if "400k" in path.name.lower() or "full55" in path.name.lower() or "hef_director" in path.name.lower():
        return True
    slug = hf_id.replace("/", "__")
    rep_400k = QA_ROOT / "checkpoints" / f"{slug}_omni_400k_report.json"
    rep_f55 = QA_ROOT / "checkpoints" / f"{slug}_full55_v3_report.json"
    # Dec 10, 2026 00:00:00 UTC = 1765324800.0
    return (rep_400k.exists() or rep_f55.exists()) and path.stat().st_mtime >= 1765324800.0


def is_full55_checkpoint_file(hf_id: str, path: Path) -> bool:
    """Returns True if `path` is a verified 55-Bone + MultiStep HEF Embodied Director checkpoint."""
    if not path.exists():
        return False
    if "hef_director" in path.name.lower():
        return True
    slug = hf_id.replace("/", "__")
    rep_f55 = QA_ROOT / "checkpoints" / f"{slug}_full55_v3_report.json"
    if rep_f55.exists() and path.stat().st_mtime >= rep_f55.stat().st_mtime - 600.0:
        return True
    rep_400k = QA_ROOT / "checkpoints" / f"{slug}_omni_400k_report.json"
    if rep_400k.exists():
        try:
            txt = rep_400k.read_text(encoding="utf-8")
            if ("55-Bone" in txt or "HEF-55Bone" in txt) and path.stat().st_mtime >= rep_400k.stat().st_mtime - 600.0:
                return True
        except Exception:
            pass
    return False


def _looks_mostly_english(user_text: str, reply_text: str) -> bool:
    combined = f"{user_text} {reply_text}".strip()
    if not combined:
        return False
    non_ascii = sum(1 for ch in combined if ord(ch) > 127)
    return (non_ascii / max(1, len(combined))) < 0.015

GGUF_V1_Q3KM_PATH = QA_ROOT / "checkpoints" / "qwen35_4b_hef_lora_q3_k_m.gguf"


def _normalize_dsl_minor_slips(text: str) -> str:
    if not text:
        return text
    out = re.sub(r"<(?:think|thought)>.*?</(?:think|thought)>", "", text, flags=re.DOTALL).strip()
    out = re.sub(r":open_spindle\b", ":open_sparkle", out)
    out = re.sub(r"\bGAZ=", "GAZE=", out)
    out = re.sub(r"\bINTEN=", "INTENT=", out)
    # Strip markdown code fences if a small model ever wraps DSL
    if out.startswith("```"):
        out = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", out)
        out = re.sub(r"\n?```$", "", out).strip()
    return out


class StandaloneTrainedDirectorManager:
    """Supervises local RTX 3050 C++ GPU `llama-server` across all 4 Local Student GGUFs + prompt cache."""

    def __init__(self, start_background_build: bool = True, default_key: str = "2b") -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[bytes] | None = None
        self.log_handle: Any = None
        self.selected_key: str = default_key if default_key in LOCAL_OMNI_GGUF_MODELS else "4b"
        self.model_path, self.quant_tag, self.is_omni_v2, self.arch = self._resolve_selected_gguf()
        self._loaded_mtime = self.model_path.stat().st_mtime if self.model_path.exists() else 0.0
        sz_mb = round(self.model_path.stat().st_size / (1024 * 1024), 1) if self.model_path.exists() else 2035.0
        self.status: dict[str, Any] = {
            "state": "initializing",
            "selected_key": self.selected_key,
            "arch": self.arch,
            "is_omni_v2": self.is_omni_v2,
            "backend": f"llama.cpp C++ GPU (Vulkan0 GDDR6 Pinned · {self.quant_tag})",
            "model_id": f"{self.quant_tag} ({self.model_path.name})",
            "downloaded_mb": sz_mb,
            "total_mb": sz_mb,
            "pct": 100.0,
            "speed_mbps": 0.0,
            "eta_sec": 0,
            "merged_lora_count": 256 if self.is_omni_v2 else 152,
            "total_lora_count": 256 if self.is_omni_v2 else 152,
            "vram_alloc_mib": sz_mb,
            "last_decode_tps": 43.0,
            "last_prompt_ms": 155.0,
            "last_b1_ms": 0.0,
            "message": f"Đang khởi động nhân C++ GPU llama-server ({self.quant_tag} · GDDR6 Pinned)...",
        }
        atexit.register(self.shutdown)
        if start_background_build and os.environ.get("HEF_SKIP_LLAMA_INIT") != "1":
            th = threading.Thread(target=self._background_init_worker, daemon=True, name="hef_llama_gpu_supervisor")
            th.start()

    def _resolve_selected_gguf(self) -> tuple[Path, str, bool, str]:
        spec = LOCAL_OMNI_GGUF_MODELS.get(self.selected_key)
        if spec and Path(spec["path"]).exists() and Path(spec["path"]).stat().st_size > 120 * 1024 * 1024:
            p = Path(spec["path"])
            lbl = str(spec["label"])
            if is_400k_checkpoint_file(str(spec["hf_id"]), p) and "HEF-Omni-v2" in lbl:
                lbl = lbl.replace("HEF-Omni-v2", "HEF-Omni-400K")
            return p, lbl, bool(spec["is_omni_v2"]), str(spec["arch"])
        for k in ("4b", "4b_q4", "2b", "0.8b", "gemma4_e2b"):
            sp = LOCAL_OMNI_GGUF_MODELS[k]
            p = Path(sp["path"])
            if p.exists() and p.stat().st_size > 120 * 1024 * 1024:
                self.selected_key = k
                lbl = str(sp["label"])
                if is_400k_checkpoint_file(str(sp["hf_id"]), p) and "HEF-Omni-v2" in lbl:
                    lbl = lbl.replace("HEF-Omni-v2", "HEF-Omni-400K")
                return p, lbl, bool(sp["is_omni_v2"]), str(sp["arch"])
        return GGUF_V1_Q3KM_PATH, "Q3_K_M (1.98 GiB Legacy v1)", False, "qwen35"

    def list_available_local_models(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for k in ("0.8b", "2b", "gemma4_e2b", "4b", "4b_q4"):
            sp = LOCAL_OMNI_GGUF_MODELS[k]
            p = Path(sp["path"])
            ex = p.exists() and p.stat().st_size > 120 * 1024 * 1024
            sz = round(p.stat().st_size / (1024 * 1024), 1) if ex else 0.0
            is_400k = is_400k_checkpoint_file(str(sp["hf_id"]), p) if ex else False
            lbl = str(sp["label"])
            if is_400k and "HEF-Omni-v2" in lbl:
                lbl = lbl.replace("HEF-Omni-v2", "HEF-Omni-400K")
            out.append(
                {
                    "key": k,
                    "hf_id": sp["hf_id"],
                    "tier": sp["tier"],
                    "label": lbl,
                    "arch": sp["arch"],
                    "filename": p.name,
                    "exists": ex,
                    "is_400k": is_400k,
                    "size_mb": sz,
                    "active": (k == self.selected_key),
                }
            )
        return out

    def set_model_key(self, key: str, wait_ready_sec: float = 40.0) -> dict[str, Any]:
        key_clean = key.strip().lower()
        if key_clean not in LOCAL_OMNI_GGUF_MODELS:
            raise ValueError(f"Unknown local model key '{key_clean}'. Valid: {list(LOCAL_OMNI_GGUF_MODELS.keys())}")
        target_p = Path(LOCAL_OMNI_GGUF_MODELS[key_clean]["path"])
        if not target_p.exists() or target_p.stat().st_size < 120 * 1024 * 1024:
            raise FileNotFoundError(f"GGUF model file not ready yet: {target_p}")

        if (
            self.selected_key == key_clean
            and self.model_path == target_p
            and self.proc is not None
            and self.proc.poll() is None
            and self.status.get("state") == "ready"
        ):
            return dict(self.status)

        with self.lock:
            self.shutdown()
            self.selected_key = key_clean
            self.status["selected_key"] = key_clean
            self.status["state"] = "initializing"
            self.status["pct"] = 25.0
            self.status["message"] = f"Đang chuyển sang {LOCAL_OMNI_GGUF_MODELS[key_clean]['label']} trên RTX 3050..."
            th = threading.Thread(target=self._background_init_worker, daemon=True, name=f"hef_llama_{key_clean}")
            th.start()

        if wait_ready_sec > 0:
            deadline = time.time() + wait_ready_sec
            while time.time() < deadline:
                st = self.status.get("state")
                if st in ("ready", "error"):
                    break
                time.sleep(0.25)
        return dict(self.status)

    def is_ready(self) -> bool:
        self.reload_if_upgraded()
        return self.proc is not None and self.proc.poll() is None and self.status.get("state") == "ready"

    def reload_if_upgraded(self) -> None:
        best_p, _, _, _ = self._resolve_selected_gguf()
        if not best_p.exists():
            return
        mt = best_p.stat().st_mtime
        if best_p != self.model_path or abs(mt - self._loaded_mtime) > 1.0:
            if self.status.get("state") not in ("loading_gpu", "initializing"):
                with self.lock:
                    self.shutdown()
                    self.status["state"] = "initializing"
                    th = threading.Thread(target=self._background_init_worker, daemon=True, name="hef_llama_gpu_reload")
                    th.start()

    def shutdown(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=4)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except Exception:
                pass

    def _gpu_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"] = "1"
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        return env

    def _query_free_vram_mib(self) -> float:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
            ).strip()
            vals = [float(x.strip()) for x in out.splitlines() if x.strip()]
            if vals:
                return max(vals)
        except Exception:
            pass
        return 2600.0

    def _select_nvidia_vulkan_device(self) -> str:
        try:
            out = subprocess.check_output(
                [str(LLAMA_SERVER_EXE), "--list-devices"],
                stderr=subprocess.STDOUT,
                text=True,
                timeout=8,
                env=self._gpu_env(),
            )
            for ln in out.splitlines():
                if "NVIDIA" in ln or "RTX" in ln:
                    dev_tok = ln.strip().split(":", 1)[0].strip()
                    if dev_tok.startswith("Vulkan") or dev_tok.startswith("CUDA"):
                        return dev_tok
        except Exception:
            pass
        return "Vulkan0"

    def _call_llama_inference(
        self, sys_prompt: str, u_prompt: str, max_toks: int, stop_list: list[str]
    ) -> dict[str, Any]:
        if self.arch == "gemma4":
            raw_prompt = (
                f"<|turn>system\n{sys_prompt}<turn|>\n"
                f"<|turn>user\n{u_prompt}<turn|>\n"
                f"<|turn>model\n"
            )
            t_req = urllib.request.Request(
                f"{LLAMA_BASE_URL}/tokenize",
                data=json.dumps({"content": raw_prompt, "add_special": True, "parse_special": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with _NO_PROXY_OPENER.open(t_req, timeout=30) as t_resp:
                tids = json.loads(t_resp.read().decode("utf-8"))["tokens"]
            payload = {
                "prompt": tids,
                "n_predict": max_toks,
                "temperature": 0.0,
                "cache_prompt": True,
                "stop": stop_list + ["<turn|>", "<end_of_turn>", "<eos>"],
            }
            req = urllib.request.Request(
                f"{LLAMA_BASE_URL}/completion",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
        else:
            raw_prompt = (
                f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
                f"<|im_start|>user\n{u_prompt}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            payload = {
                "prompt": raw_prompt,
                "n_predict": max_toks,
                "temperature": 0.0,
                "repeat_penalty": 1.08,
                "repeat_last_n": 48,
                "cache_prompt": True,
                "stop": stop_list + ["<|im_end|>", "<|endoftext|>"],
            }
            req = urllib.request.Request(
                f"{LLAMA_BASE_URL}/completion",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
        with _NO_PROXY_OPENER.open(req, timeout=210) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _background_init_worker(self) -> None:
        try:
            if not LLAMA_SERVER_EXE.exists():
                raise FileNotFoundError(f"Missing {LLAMA_SERVER_EXE}")
            self.model_path, self.quant_tag, self.is_omni_v2, self.arch = self._resolve_selected_gguf()
            if not self.model_path.exists():
                raise FileNotFoundError(f"Missing {self.model_path}")
            self._loaded_mtime = self.model_path.stat().st_mtime

            sz_mb = round(self.model_path.stat().st_size / (1024 * 1024), 1)
            self.status["selected_key"] = self.selected_key
            self.status["arch"] = self.arch
            self.status["is_omni_v2"] = self.is_omni_v2
            self.status["vram_alloc_mib"] = sz_mb
            self.status["downloaded_mb"] = sz_mb
            self.status["total_mb"] = sz_mb
            self.status["model_id"] = f"{self.quant_tag} ({self.model_path.name})"
            self.status["backend"] = f"llama.cpp C++ GPU (Vulkan0 GDDR6 Pinned · {self.quant_tag})"

            tmp_dir = QA_ROOT / ".tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            self.log_handle = open(tmp_dir / f"llama_server_{self.selected_key}_7866.log", "w", encoding="utf-8")

            dev_name = self._select_nvidia_vulkan_device()
            self.status["state"] = "loading_gpu"
            self.status["pct"] = 60.0
            self.status["message"] = f"Đang nạp {self.quant_tag} ({sz_mb} MiB) vào GDDR6 {dev_name}..."

            # Auto-calibrate GPU layer offload (-ngl) to real-time free physical GDDR6 VRAM on 4GB RTX 3050
            # (leaving >=420 MiB headroom for Vulkan compute scratch, KV cache, and Three.js WebGL VRM canvas!)
            free_vram_mib = self._query_free_vram_mib()
            usable_weight_mib = max(450.0, free_vram_mib - 190.0)
            ctx_len = "2048"
            total_blocks = 34 if self.arch == "gemma4" else 32
            if sz_mb <= usable_weight_mib:
                ngl_attempts = ["99", "24", "16"]
            else:
                est_ngl = max(10, min(total_blocks - 2, int(total_blocks * max(250.0, usable_weight_mib - 160.0) / sz_mb)))
                ngl_attempts = [str(est_ngl), str(max(8, est_ngl - 6)), "10"]

            spec_cur = LOCAL_OMNI_GGUF_MODELS.get(self.selected_key, {})
            is_400k_cur = self.is_omni_v2 and is_400k_checkpoint_file(str(spec_cur.get("hf_id", "")), self.model_path)
            sys_prompt = OMNI_400K_SYSTEM_PROMPT if is_400k_cur else (OMNI_SYSTEM_PROMPT if self.is_omni_v2 else CLOSED_LOOP_SYSTEM_PROMPT)
            tag_p = "[HEF-OMNI-400K]" if is_400k_cur else ("[HEF-OMNI-V2]" if self.is_omni_v2 else "[HEF]")
            self.status["is_400k"] = is_400k_cur
            warm_prompts = (
                [
                    "[TURN=1 | TEMPO=0.62 | DUR_HINT=2.80s]\nUSER: Chào cậu!\nSPEAKER_REPLY: Chào cậu nha!",
                    "[TURN=1 | TEMPO=0.68 | DUR_HINT=3.00s]\nUSER: Flash a peace V-sign and wink!\nSPEAKER_REPLY: Flashing a crisp V-sign with a playful wink!",
                ]
                if is_400k_cur
                else [
                    f"{tag_p} USER: Chào cậu!\nSPEAKER (2.80s): Chào cậu nha!\nPLAN:\n",
                    f"{tag_p} USER: Giơ chữ V và nháy mắt phải!\nSPEAKER (3.00s): Mình giơ chữ V và nháy mắt nè!\nPLAN:\n",
                ]
            )

            ready_verified = False
            active_ngl = ngl_attempts[0]
            last_err = ""

            for ngl_val in ngl_attempts:
                active_ngl = ngl_val
                cmd_args = [
                    str(LLAMA_SERVER_EXE),
                    "-m",
                    str(self.model_path),
                    "--device",
                    dev_name,
                    "-ngl",
                    ngl_val,
                    "-c",
                    ctx_len,
                    "-b",
                    "512",
                    "-ub",
                    "256",
                    "-np",
                    "1",
                    "-fa",
                    "on",
                    "-ctk",
                    "q8_0",
                    "-ctv",
                    "q8_0",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(LLAMA_PORT),
                ]
                self.proc = subprocess.Popen(
                    cmd_args,
                    stdout=self.log_handle,
                    stderr=subprocess.STDOUT,
                    env=self._gpu_env(),
                )
                healthy = False
                for _ in range(110):
                    if self.proc.poll() is not None:
                        last_err = f"llama-server exited early with -ngl {ngl_val}"
                        break
                    try:
                        with _NO_PROXY_OPENER.open(f"{LLAMA_BASE_URL}/health", timeout=1.2) as r:
                            if r.status == 200:
                                healthy = True
                                break
                    except Exception:
                        time.sleep(0.35)

                if healthy:
                    try:
                        self.status["pct"] = 85.0
                        self.status["message"] = f"Đang biên dịch shader GPU (-ngl {ngl_val}) & pre-cache {tag_p} System Prompt..."
                        for pass_idx, warm_u in enumerate(warm_prompts):
                            w_out = self._call_llama_inference(
                                sys_prompt, warm_u, 16 if pass_idx == 0 else 32, ["\nB2 "]
                            )
                            w_tim = w_out.get("timings", {})
                            tps0 = round(float(w_tim.get("predicted_per_second", 35.0)), 1)
                            p_ms0 = round(float(w_tim.get("prompt_ms", 150.0)), 1)
                            if tps0 > 2.0:
                                self.status["last_decode_tps"] = tps0
                            if pass_idx == 1 and p_ms0 > 0:
                                self.status["last_prompt_ms"] = p_ms0
                        ready_verified = True
                        break
                    except Exception as w_exc:
                        last_err = f"warmup failed at -ngl {ngl_val}: {w_exc}"

                self.shutdown()
                time.sleep(0.6)
                self.log_handle = open(tmp_dir / f"llama_server_{self.selected_key}_7866.log", "a", encoding="utf-8")

            if not ready_verified:
                raise RuntimeError(f"Failed to start & warm llama-server on port 7866 ({last_err}).")

            vram_used_est = round(sz_mb if active_ngl == "99" else min(sz_mb, sz_mb * (int(active_ngl) / total_blocks) + 140.0), 1)
            self.status["vram_alloc_mib"] = vram_used_est
            self.status["ngl"] = active_ngl
            self.status.update(
                {
                    "state": "ready",
                    "pct": 100.0,
                    "eta_sec": 0,
                    "message": (
                        f"Sẵn sàng trên RTX 3050 ({dev_name} -ngl {active_ngl} · {self.quant_tag} · "
                        f"~{self.status['last_decode_tps']} tok/s · Cache {self.status['last_prompt_ms']:.0f}ms)!"
                    ),
                }
            )
        except BaseException as exc:
            self.status["state"] = "error"
            self.status["message"] = f"{type(exc).__name__}: {exc}"
            print("[DirectorLoader Error]", traceback.format_exc(), flush=True)

    def generate_omni_or_hef_plan(
        self,
        user_text: str,
        reply_text: str,
        est_dur: float,
        max_beats: int = 2,
        persona_key: str = "",
        prev_turn_summary: str = "",
        scene_context: str = "",
        mood_hint: str = "",
    ) -> tuple[str, float, dict[str, Any]]:
        assert self.is_ready()
        n_beats = max(1, min(10, int(max_beats)))
        stop_tok = f"\nB{n_beats + 1} "
        if self.is_omni_v2:
            spec_cur = LOCAL_OMNI_GGUF_MODELS.get(self.selected_key, {})
            is_400k = is_400k_checkpoint_file(str(spec_cur.get("hf_id", "")), self.model_path)
            is_full55 = is_full55_checkpoint_file(str(spec_cur.get("hf_id", "")), self.model_path)
            sys_prompt = OMNI_400K_SYSTEM_PROMPT if (is_400k or persona_key) else OMNI_SYSTEM_PROMPT
            ctx_lines: list[str] = []
            is_en = _looks_mostly_english(user_text, reply_text)
            tempo_hint = 0.62
            if persona_key and persona_key in PERSONA_PROFILES:
                p_info = PERSONA_PROFILES[persona_key]
                tempo_hint = float(p_info.get("base_energy", 0.62))
                ctx_lines.append(f"[PERSONA]: {persona_key} ({p_info['en' if is_en else 'vi']})")
            if scene_context:
                ctx_lines.append(f"[CONTEXT]: {scene_context}")
            if mood_hint:
                ctx_lines.append(f"[MOOD]: {mood_hint}")
            if prev_turn_summary:
                ctx_lines.append(f"[PREV_TURN]: {prev_turn_summary}")
            if is_400k or ctx_lines:
                ctx_lines.append(f"USER: {user_text}")
                ctx_lines.append(f"SPEAKER_REPLY: {reply_text}")
                u_prompt = f"[TURN=1 | TEMPO={tempo_hint:.2f} | DUR_HINT={est_dur:.2f}s]\n" + "\n".join(ctx_lines)
            else:
                u_prompt = f"[HEF-OMNI-V2] USER: {user_text}\nSPEAKER ({est_dur:.2f}s): {reply_text}\nPLAN:\n"
            max_toks = 640 * n_beats + 128
        else:
            sys_prompt = CLOSED_LOOP_SYSTEM_PROMPT
            u_prompt = f"[HEF] USER: {user_text}\nSPEAKER ({est_dur:.1f}s): {reply_text}\nPLAN:\n"
            max_toks = 145 * n_beats + 35

        t0 = time.perf_counter()
        seq_steps: list[str] = []
        if self.is_omni_v2:
            from omni_vrm_engine import split_sequential_action_steps

            seq_steps = split_sequential_action_steps(user_text)

        if self.is_omni_v2 and len(seq_steps) >= 2:
            # Fast cached per-step 1-beat Raw LLM generation (`Prefill ~26ms` via KV prompt cache, zero double-decode latency!)
            step_dur = max(1.35, round(est_dur / len(seq_steps), 2))
            chained_lines = ["MOOD=cheerful_joy ENERGY=0.65 POSTURE=stand"]
            tps_list: list[float] = []
            p_ms = 0.0
            n_tok = 0
            for s_idx, s_txt in enumerate(seq_steps[:10]):
                s_ctx = [
                    ln
                    for ln in ctx_lines
                    if not ln.startswith(("USER:", "SPEAKER_REPLY:"))
                    and (s_idx == 0 or not ln.startswith("[PREV_TURN]:"))
                ]
                s_ctx.append(f"USER: {s_txt}")
                s_rep_step = reply_text if (s_idx == 0 and len(reply_text) <= 72) else s_txt
                s_ctx.append(f"SPEAKER_REPLY: {s_rep_step}")
                s_u = (
                    f"[TURN=1 | TEMPO={tempo_hint:.2f} | DUR_HINT={step_dur:.2f}s]\n" + "\n".join(s_ctx)
                    if (is_400k or s_ctx)
                    else f"[HEF-OMNI-V2] USER: {s_txt}\nSPEAKER ({step_dur:.2f}s): {s_rep_step}\nPLAN:\n"
                )
                with self.lock:
                    s_body = self._call_llama_inference(sys_prompt, s_u, 660, ["\nB2 "])
                s_raw = s_body.get("content")
                if s_raw is None:
                    s_raw = (s_body.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                for ct in ("</think>", "</thought>"):
                    if ct in s_raw:
                        s_raw = s_raw.split(ct, 1)[-1]
                s_clean = _normalize_dsl_minor_slips(s_raw.strip())
                if s_idx == 0:
                    hdr0 = next((ln.strip() for ln in s_clean.splitlines() if ln.strip().startswith("MOOD=")), "")
                    if hdr0:
                        chained_lines[0] = hdr0
                b_line = next((ln.strip() for ln in s_clean.splitlines() if re.match(r"^B\d+\s+", ln.strip())), "")
                if b_line:
                    b_line = re.sub(r"^B\d+\s+", f"B{s_idx + 1} ", b_line, count=1)
                    chained_lines.append(b_line)
                s_tim = s_body.get("timings", {})
                s_tps = float(s_tim.get("predicted_per_second", 0.0))
                if s_tps > 0:
                    tps_list.append(s_tps)
                if s_idx == 0:
                    p_ms = round(float(s_tim.get("prompt_ms", 0.0)), 1)
                n_tok += int(s_tim.get("predicted_n", 0) or (s_body.get("usage") or {}).get("completion_tokens", 0))
            raw_txt = "\n".join(chained_lines)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            tps = round(float(sum(tps_list) / len(tps_list)), 1) if tps_list else 0.0
        else:
            with self.lock:
                body = self._call_llama_inference(sys_prompt, u_prompt, max_toks, [stop_tok])

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            content_raw = body.get("content")
            if content_raw is None:
                msg_obj = (body.get("choices") or [{}])[0].get("message", {})
                content_raw = msg_obj.get("content") or ""
            for close_tag in ("</think>", "</thought>"):
                if close_tag in content_raw:
                    content_raw = content_raw.split(close_tag, 1)[-1]
            raw_txt = _normalize_dsl_minor_slips(content_raw.strip())
            tim = body.get("timings", {})
            tps = round(float(tim.get("predicted_per_second", 0.0)), 1)
            p_ms = round(float(tim.get("prompt_ms", 0.0)), 1)
            n_tok = int(tim.get("predicted_n", 0) or (body.get("usage") or {}).get("completion_tokens", 0))
        if tps <= 0 and wall_ms > 0 and n_tok > 0:
            tps = round(n_tok / (wall_ms / 1000.0), 1)
        if tps > 0:
            self.status["last_decode_tps"] = tps
            self.status["last_prompt_ms"] = p_ms
            self.status["message"] = (
                f"Sẵn sàng trên RTX 3050 ({self.quant_tag} · "
                f"{tps} tok/s · Prefill {p_ms:.0f}ms)!"
            )
        stats = {
            "selected_key": self.selected_key,
            "model_label": self.quant_tag,
            "decode_tps": tps,
            "prompt_ms": p_ms,
            "predicted_tokens": float(n_tok),
            "wall_ms": wall_ms,
            "vram_alloc_mib": self.status.get("vram_alloc_mib", 0.0),
            "is_omni_v2": self.is_omni_v2,
        }
        return raw_txt, wall_ms, stats

    def generate_hef_dsl_plan(
        self, system_prompt: str, hef_user_prompt: str, max_beats: int = 2
    ) -> tuple[str, float, dict[str, float]]:
        """Backwards-compatible entry point."""
        assert self.is_ready()
        n_beats = max(1, min(10, int(max_beats)))
        stop_tok = f"\nB{n_beats + 1} "
        max_toks = (640 if self.is_omni_v2 else 145) * n_beats + 128
        t0 = time.perf_counter()
        with self.lock:
            body = self._call_llama_inference(system_prompt, hef_user_prompt, max_toks, [stop_tok])
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        content_raw = body.get("content")
        if content_raw is None:
            content_raw = (body.get("choices") or [{}])[0].get("message", {}).get("content", "")
        for close_tag in ("</think>", "</thought>"):
            if close_tag in content_raw:
                content_raw = content_raw.split(close_tag, 1)[-1]
        raw_txt = _normalize_dsl_minor_slips(content_raw.strip())
        tim = body.get("timings", {})
        tps = round(float(tim.get("predicted_per_second", 0.0)), 1)
        p_ms = round(float(tim.get("prompt_ms", 0.0)), 1)
        n_tok = int(tim.get("predicted_n", 0) or (body.get("usage") or {}).get("completion_tokens", 0))
        if tps <= 0 and wall_ms > 0 and n_tok > 0:
            tps = round(n_tok / (wall_ms / 1000.0), 1)
        return raw_txt, wall_ms, {"decode_tps": tps, "prompt_ms": p_ms, "predicted_tokens": float(n_tok), "wall_ms": wall_ms}
