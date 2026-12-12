"""Strata / PolyStrata text-encoder & Option-A embedded-projection adapter for ComfyUI-DualHeadDragon.

Supports three engines without touching the existing dh_llama / dh_backend.py codepath:
  - polystrata_gemma4 : $POLYSTRATA_DIR/tools/dh_hidden_dump/poly_te_dump.sh  (Gemma 4 26B / MedGemma 2 26B)
  - polystrata_qwen4  : $POLYSTRATA_Q4_DIR/tools/dh_hidden_dump/poly_te_dump_q4.sh  (Qwen 4 / Qwen 35B A3B)
  - strata_nvfp4      : $STRATA_TE_DIR/tools/te_dump/te_dump.py  (Strata Qwen 3.8 Next NVFP4)
Every external path comes from an environment variable (see env.example.sh, docs/MEDGEMMA2.md); a missing one
raises an error naming the variable. There are no machine-specific defaults.

Projection loader supports:
  - Option A single-file merged DiT .safetensors containing `dualhead_proj.W_out` (+ optional `dualhead_proj.W_in`)
  - Standalone .safetensors or .pt projection files (`W_out`, optional `W_in`)

Because each engine runs in an isolated subprocess, 100% of TE VRAM is released upon exit,
making 16 GB GPUs (RTX 5070 Ti / 4070 Ti Super / 4060 Ti 16G) hand off cleanly to 8-step DiT.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

# engine -> (env var holding the engine's checkout, script path inside it). Resolved at call time (engine_script()).
ENGINES = {
    "polystrata_gemma4": ("POLYSTRATA_DIR", "tools/dh_hidden_dump/poly_te_dump.sh"),
    "polystrata_qwen4": ("POLYSTRATA_Q4_DIR", "tools/dh_hidden_dump/poly_te_dump_q4.sh"),
    "strata_nvfp4": ("STRATA_TE_DIR", "tools/te_dump/te_dump.py"),
}


class SetupError(RuntimeError):
    """A required setting (environment variable or node input) is missing or points at nothing."""


# Written by tools/poly_serve/install_polystrata.sh; used only for these names, only when they are not set in the environment.
_INSTALL_ENV_FILE = Path(__file__).parent / "tools" / "poly_serve" / "polystrata.env.sh"
_INSTALL_ENV_VARS = ("POLYSTRATA_DIR", "POLY_TOK", "POLY_TOK_LIB", "POLY_HD_SERVE")


def _install_env() -> dict:
    try:
        text = _INSTALL_ENV_FILE.read_text(encoding="utf-8")
    except OSError:
        return {}
    out = {}
    for m in re.finditer(r"^export ([A-Z_]+)=(.*)$", text, re.M):
        if m.group(1) in _INSTALL_ENV_VARS:
            out[m.group(1)] = "".join(shlex.split(m.group(2))).strip()
    return out


def _env(name: str) -> str:
    return os.environ.get(name, "").strip() or (_install_env().get(name, "") if name in _INSTALL_ENV_VARS else "")


def _require_env(name: str, what: str) -> str:
    v = _env(name)
    if not v:
        raise SetupError(f"{name} is not set: {what} (see env.example.sh / docs/MEDGEMMA2.md)")
    return v


def engine_script(engine: str) -> str:
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine: {engine}. Choose from {list(ENGINES)}")
    var, rel = ENGINES[engine]
    root = _require_env(var, f"directory of the checkout that provides {rel} for engine {engine}")
    script = os.path.join(os.path.expanduser(root), rel)
    if not os.path.isfile(script):
        raise FileNotFoundError(f"Engine script not found: {script} (check {var})")
    return script


def rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:  # project's m8_common.rms uses EPS = 1e-5
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)


def _qmask_from_text_and_pieces(prompt: str, pieces: list[bytes]) -> list[bool]:
    """Boolean mask marking tokens whose character span falls inside double quotes."""
    # Reconstruct char offsets for pieces inside prompt
    in_q = []
    cur_q = False
    for p in pieces:
        s = p.decode("utf-8", errors="ignore")
        if '"' in s:
            # Toggle quote state; quote token itself + interior marked True
            cnt = s.count('"')
            in_q.append(True)
            if cnt % 2 == 1:
                cur_q = not cur_q
        else:
            in_q.append(cur_q)
    return in_q


_PROJ_CACHE: dict = {}


def load_projection(path: str) -> dict[str, torch.Tensor]:
    """Cached by (path, mtime): the .pt is ~110 MB and was re-read on every encode."""
    key = (path, os.path.getmtime(path))
    if key not in _PROJ_CACHE:
        _PROJ_CACHE.clear()
        _PROJ_CACHE[key] = _load_projection(path)
    return _PROJ_CACHE[key]


def _load_projection(path: str) -> dict[str, torch.Tensor]:
    """Load W_out (and optional W_in) from Option-A merged DiT .safetensors or standalone .pt/.safetensors."""
    out: dict[str, torch.Tensor] = {}
    if path.endswith(".safetensors"):
        with safe_open(path, framework="pt", device="cpu") as f:
            ks = set(f.keys())
            for prefix in ("dualhead_proj.", ""):
                if f"{prefix}W_out" in ks:
                    out["W_out"] = f.get_tensor(f"{prefix}W_out").float()
                if f"{prefix}W_in" in ks:
                    out["W_in"] = f.get_tensor(f"{prefix}W_in").float()
                if "W_out" in out:
                    break
    else:
        sd = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict):
            for k in ("W_out", "W_in"):
                if k in sd and isinstance(sd[k], torch.Tensor):
                    out[k] = sd[k].float()
    if "W_out" not in out:
        raise KeyError(f"No W_out / dualhead_proj.W_out found in {path}")
    return out


def _gemma4_chat_wrap(prompt: str) -> str:
    # Gemma 4 / MedGemma 2 GGUF chat_template rendered with add_generation_prompt=True, enable_thinking=False
    # (what the training features used: restart_20261201/code/gemma_extract_safe.py templ()). The Gemma 3 form
    # (<start_of_turn>...) gives different tokens and a different token count.
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def _qwen_chat_wrap(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _parse_phd1(path: str):
    """Parse PolyStrata format 1 output (Gemma 4 / MedGemma 2)."""
    with open(path, "rb") as f:
        d, ne = struct.unpack("<II", f.read(8))
        ils = list(struct.unpack(f"<{ne}i", f.read(4 * ne))) if ne else []
        n = struct.unpack("<I", f.read(4))[0]
        ids = list(struct.unpack(f"<{n}i", f.read(4 * n)))
        pcs = []
        for _ in range(n):
            L = struct.unpack("<I", f.read(4))[0]
            pcs.append(f.read(L))
        h = torch.from_numpy(np.frombuffer(f.read(4 * n * d), dtype=np.float32).reshape(n, d).copy())
        layers = {
            il: torch.from_numpy(np.frombuffer(f.read(4 * n * d), dtype=np.float32).reshape(n, d).copy())
            for il in ils
        }
    return ids, pcs, h, layers


def _parse_phd2(path: str):
    """Parse PolyStrata format 2 ('PHD2', Qwen 4 / Qwen 35B multi-stream residual)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"PHD2":
            # Fallback to format 1
            f.seek(0)
            return _parse_phd1(path)
        d, s_streams, ne = struct.unpack("<III", f.read(12))
        ils = list(struct.unpack(f"<{ne}i", f.read(4 * ne))) if ne else []
        n = struct.unpack("<I", f.read(4))[0]
        ids = list(struct.unpack(f"<{n}i", f.read(4 * n)))
        pcs = []
        for _ in range(n):
            L = struct.unpack("<I", f.read(4))[0]
            pcs.append(f.read(L))
        # Read h (n, d) or (n, S, d) -> mean across streams if multi-stream
        raw_h = np.frombuffer(f.read(4 * n * d), dtype=np.float32).reshape(n, d).copy()
        h = torch.from_numpy(raw_h)
        layers = {}
        for il in ils:
            arr = np.frombuffer(f.read(4 * n * s_streams * d), dtype=np.float32).reshape(n, s_streams, d).copy()
            layers[il] = torch.from_numpy(arr.mean(axis=1))
    return ids, pcs, h, layers


class PolyServer:
    """Resident PolyStrata text encoder: one `poly_hidden_dump_serve` process (upstream poly_hidden_dump + --serve,
    tools/poly_serve/) keeps the GGUF and its expert cache on the GPU between prompts, so the DiT and the 26B text
    model stay loaded together (no reload per image). Same pattern as dh_backend.DualHeadBackend + get_backend():
    one cached instance per configuration, ensure() (re)starts it, release() gives the VRAM back.
    Bit-identical to the one-shot path for the same pins (experts, layers, max_context, frozen cache, kv fp16)."""

    def __init__(self, gguf, layers, gpu_experts, max_context, vram_reserve_mib=0):
        self.gguf, self.layers, self.gpu_experts = gguf, tuple(layers), int(gpu_experts)
        self.max_context, self.vram_reserve_mib = int(max_context), int(vram_reserve_mib)
        self.proc = None
        self.tmp = tempfile.mkdtemp(prefix="dh_polyserve_")
        self.load_s = None
        self.started_now = False

    @property
    def loaded(self):
        return self.proc is not None and self.proc.poll() is None

    def _tokenize(self, wrapped: str, fi: str, ft: str):
        with open(fi, "wb") as f:
            b = wrapped.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        env = dict(os.environ)
        tok_lib = _env("POLY_TOK_LIB")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in (tok_lib, env.get("LD_LIBRARY_PATH", "")) if p)
        try:
            subprocess.run([poly_tok_binary(), self.gguf, fi, ft], check=True, env=env, stdout=subprocess.DEVNULL)
        except subprocess.CalledProcessError as e:
            hint = "" if tok_lib else " (POLY_TOK_LIB is not set: if poly_tok cannot find libllama/libggml/CUDA libs, set it to those lib dirs)"
            raise RuntimeError(f"poly_tok failed (code {e.returncode}){hint}; see ComfyUI's stderr") from e

    def ensure(self, first_in: str, first_out: str):
        """Start the server; its first request is (first_in, first_out). Returns True if it was started now."""
        if self.loaded:
            return False
        import time
        exe = poly_serve_binary()
        cmd = [exe, self.gguf, first_in, first_out, "--layers", ",".join(map(str, self.layers)),
               "--max-context", str(self.max_context), "--serve"]
        if self.vram_reserve_mib:
            cmd += ["--vram-reserve-mib", str(self.vram_reserve_mib)]
        env = dict(os.environ, STRATA_GPU_EXPERTS=str(self.gpu_experts))
        t0 = time.time()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True, bufsize=1)
        self._wait_ok()
        self.load_s = time.time() - t0
        return True

    def _wait_ok(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                code = self.proc.wait()
                self.proc = None
                raise RuntimeError(f"poly_hidden_dump_serve exited (code {code}); see ComfyUI's stderr")
            if line.strip() == "OK":
                return

    def run(self, wrapped: str):
        fi, ft, fo = (os.path.join(self.tmp, x) for x in ("in.bin", "tok.bin", "out.bin"))
        self._tokenize(wrapped, fi, ft)
        if os.path.exists(fo):
            os.remove(fo)
        self.started_now = self.ensure(ft, fo)
        if not self.started_now:
            self.proc.stdin.write(f"{ft}\t{fo}\n")
            self.proc.stdin.flush()
            self._wait_ok()
        return _parse_phd1(fo)

    def release(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
            self.proc = None


def poly_tok_binary() -> str:
    """POLY_TOK, else poly_tok beside the PolyStrata wrapper ($POLYSTRATA_DIR/tools/dh_hidden_dump/poly_tok)."""
    p = _env("POLY_TOK")
    if not p and _env("POLYSTRATA_DIR"):
        p = os.path.join(os.path.expanduser(_env("POLYSTRATA_DIR")), "tools", "dh_hidden_dump", "poly_tok")
    if not p:
        raise SetupError("POLY_TOK is not set: path of the poly_tok tokenizer binary (or set POLYSTRATA_DIR and build "
                         "tools/dh_hidden_dump/poly_tok there) (see env.example.sh / docs/MEDGEMMA2.md)")
    p = os.path.expanduser(p)
    if not (os.path.isfile(p) and os.access(p, os.X_OK)):
        raise FileNotFoundError(f"poly_tok not found or not executable: {p} (check POLY_TOK / POLYSTRATA_DIR)")
    return p


_SERVERS: dict = {}


def poly_serve_binary() -> str:
    """POLY_HD_SERVE, else the binary built into this node's tools/poly_serve/ by build_poly_serve.sh."""
    p = os.path.expanduser(_env("POLY_HD_SERVE")) or str(Path(__file__).parent / "tools" / "poly_serve" / "poly_hidden_dump_serve")
    if os.path.isfile(p) and os.access(p, os.X_OK):
        return p
    raise FileNotFoundError(f"poly_hidden_dump_serve not found: {p}. Build it with tools/poly_serve/build_poly_serve.sh "
                            "(or set POLY_HD_SERVE), or use mode=oneshot")


def get_poly_server(gguf, layers, gpu_experts, max_context, vram_reserve_mib=0) -> PolyServer:
    key = (gguf, tuple(layers), int(gpu_experts), int(max_context), int(vram_reserve_mib))
    s = _SERVERS.get(key)
    if s is None:
        for k in list(_SERVERS):  # one resident 26B at a time on a 16 GB card
            _SERVERS.pop(k).release()
        s = _SERVERS[key] = PolyServer(gguf, layers, gpu_experts, max_context, vram_reserve_mib)
    return s


def last_server():
    return next(iter(_SERVERS.values()), None)


def release_all():
    for k in list(_SERVERS):
        _SERVERS.pop(k).release()


def gemma4_gguf(model_path: str) -> str:
    """The GGUF for polystrata_gemma4: the node's model_path (already resolved), else POLY_GGUF. No built-in default."""
    p = (model_path or "").strip() or os.path.expanduser(_env("POLY_GGUF"))
    if not p:
        raise SetupError("No text model GGUF: fill the node's model_path input (absolute path or a file name in "
                         "models/text_encoders) or set POLY_GGUF")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"Text model GGUF not found: {p} (check model_path / POLY_GGUF)")
    return p


def extract_hidden(
    engine: str,
    prompt: str,
    model_path: str,
    layers: tuple[int, ...] = (2, 23),
    gpu_experts: int = 2400,
    max_context: int = 1024,
    strata_config: str = "",
    resident: bool = False,
    vram_reserve_mib: int = 0,
):
    """Run selected Strata/PolyStrata engine and return (pieces, h, layers_dict).
    resident=True (polystrata_gemma4 only): keep the engine loaded between calls (PolyServer); else a one-shot subprocess."""
    if resident and engine == "polystrata_gemma4":
        gguf = gemma4_gguf(model_path)
        srv = get_poly_server(gguf, layers, gpu_experts, max_context, vram_reserve_mib)
        _, pcs, h, lay = srv.run(_gemma4_chat_wrap(prompt))
        return pcs, h, lay
    script = engine_script(engine)
    gguf = gemma4_gguf(model_path) if engine == "polystrata_gemma4" else model_path
    py = _require_env("POLY_PY", "Python interpreter that runs the strata_nvfp4 te_dump.py") if engine == "strata_nvfp4" else ""

    tmp = tempfile.mkdtemp(prefix="dh_strata_")
    try:
        env = dict(os.environ, STRATA_GPU_EXPERTS=str(gpu_experts))
        if engine == "polystrata_gemma4":
            env.update({k: v for k, v in _install_env().items() if not env.get(k, "").strip()})  # wrapper reads POLY_TOK*
            env["POLY_GGUF"] = gguf  # the PolyStrata wrapper requires POLY_GGUF; always pass the resolved file
            wrapped = _gemma4_chat_wrap(prompt)
            fi, fo = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.bin")
            with open(fi, "wb") as f:
                b = wrapped.encode("utf-8")
                f.write(struct.pack("<I", len(b)))
                f.write(b)
            cmd = ["bash", script, fi, fo, "--layers", ",".join(map(str, layers)), "--max-context", str(max_context)]
            if vram_reserve_mib:
                cmd += ["--vram-reserve-mib", str(vram_reserve_mib)]
            subprocess.run(cmd, check=True, env=env)
            _, pcs, h, lay = _parse_phd1(fo)
            return pcs, h, lay

        elif engine == "polystrata_qwen4":
            if model_path:
                env["QWEN4_GGUF"] = model_path
            wrapped = _qwen_chat_wrap(prompt)
            fi, fo = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.bin")
            with open(fi, "wb") as f:
                b = wrapped.encode("utf-8")
                f.write(struct.pack("<I", len(b)))
                f.write(b)
            cmd = ["bash", script, fi, fo, "--layers", ",".join(map(str, layers)), "--max-context", str(max_context), "--mix"]
            subprocess.run(cmd, check=True, env=env)
            _, pcs, h, lay = _parse_phd2(fo)
            return pcs, h, lay

        elif engine == "strata_nvfp4":
            fi = os.path.join(tmp, "in.jsonl")
            out_dir = os.path.join(tmp, "out")
            with open(fi, "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "p0", "text": prompt}, ensure_ascii=False) + "\n")
            cmd = [
                py,
                script, "--in", fi, "--out", out_dir, "--template", "chat_nothink",
                "--layers", ",".join(map(str, layers)), "--form", "mean",
            ]
            if strata_config:
                cmd += ["--config", strata_config]
            subprocess.run(cmd, check=True, env=env)
            sf = os.path.join(out_dir, "hid", "0.safetensors")
            with safe_open(sf, framework="pt", device="cpu") as f:
                h = f.get_tensor("hidden").float()
                lay = {il: f.get_tensor(f"layer.{il}").float() for il in layers if f"layer.{il}" in f.keys()}
            return [b""] * len(h), h, lay
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def project_to_dit(
    prompt: str,
    pieces: list[bytes],
    h: torch.Tensor,
    layers: dict[int, torch.Tensor],
    proj_path: str,
) -> torch.Tensor:
    """Project extracted hidden states to DiT conditioning [1, N, D_dit] using Option-A or standalone projection."""
    proj = load_projection(proj_path)
    W_out = proj["W_out"]
    W_in = proj.get("W_in")

    h_n = rms_norm(h.float())
    ones = torch.ones(len(h_n), 1, dtype=torch.float32)

    # Auto-assemble feature concat matching W_out input dim
    in_dim = W_out.shape[0]
    if 23 in layers and h_n.shape[1] * 2 + 1 == in_dim:
        l23_n = rms_norm(layers[23].float())
        e = torch.cat([h_n, l23_n, ones], dim=1) @ W_out
        if W_in is not None and 2 in layers and '"' in prompt:
            qm = torch.tensor(_qmask_from_text_and_pieces(prompt, pieces), dtype=torch.bool)
            if len(qm) == len(e) and qm.any():
                l2_n = rms_norm(layers[2].float())
                if l2_n.shape[1] + h_n.shape[1] + l23_n.shape[1] + 1 == W_in.shape[0]:
                    e[qm] = torch.cat([l2_n, h_n, l23_n, ones], dim=1)[qm] @ W_in
    elif h_n.shape[1] + 1 == in_dim:
        e = torch.cat([h_n, ones], dim=1) @ W_out
    elif h_n.shape[1] == in_dim:
        e = h_n @ W_out
    else:
        # Concat all available layers sorted by index + h + ones
        parts = [h_n] + [rms_norm(layers[k].float()) for k in sorted(layers)] + [ones]
        cat = torch.cat(parts, dim=1)
        if cat.shape[1] != in_dim:
            raise ValueError(f"Feature dim {cat.shape[1]} != W_out.shape[0] {in_dim} (layers={sorted(layers)})")
        e = cat @ W_out
    return e.unsqueeze(0)
