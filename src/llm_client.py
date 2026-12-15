"""Cliente hibrido: Gemini 3.x (google-genai + Anti-Thought) e SLM local (Qwen2.5-1.5B GGUF)."""

from __future__ import annotations

import atexit
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download


def load_gemini_api_key(repo_root: Path) -> str:
    """Carrega GEMINI_API_KEY de .env, variaveis de ambiente ou key.env sem logar segredos."""
    for fname in (".env", "key.env"):
        fpath = repo_root / fname
        if fpath.exists():
            load_dotenv(fpath, override=False)

    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(var, "").strip().strip('"').strip("'")
        if val and val not in {"sua_chave_aqui", "your_key_here", "YOUR_API_KEY"}:
            return val

    key_env = repo_root / "key.env"
    if key_env.exists():
        for raw in key_env.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                _, v = line.split("=", 1)
                v = v.strip().strip('"').strip("'")
                if v:
                    return v
            return line.strip('"').strip("'")
    return ""


def extract_json_payload(raw_text: str) -> tuple[bool, dict[str, Any] | None]:
    """Extrai e valida objeto JSON mesmo se envolto em cercas Markdown."""
    if not raw_text:
        return False, None
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return True, obj
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return True, obj
        except json.JSONDecodeError:
            return False, None
    return False, None


class GeminiCloudClient:
    """Cliente Gemini 3.x com cascata de fallback, descoberta dinamica e filtro Anti-Thought."""

    def __init__(self, cfg: dict[str, Any], repo_root: Path, cascade_key: str = "cloud_llm") -> None:
        from google import genai
        from google.genai import types

        self._types = types
        api_key = load_gemini_api_key(repo_root)
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY nao encontrada em .env, key.env ou ambiente.")
        self.client = genai.Client(api_key=api_key)
        block = cfg["generation"][cascade_key]
        self.model_cascade: list[str] = list(block["model_cascade"])
        self.filter_thought = bool(block.get("filter_thought_parts", True))
        self.enable_dynamic = bool(block.get("enable_dynamic_discovery", True))
        self.default_max_output_tokens = int(block.get("max_output_tokens", 2048))
        self.thinking_budget = block.get("thinking_budget", 0)
        self.active_model: str | None = None

    def _discover_models(self) -> list[str]:
        found: list[str] = []
        try:
            for m in self.client.models.list():
                name = str(getattr(m, "name", "")).replace("models/", "")
                if any(k in name.lower() for k in ("gemini-3", "gemini-2.5", "gemini-flash", "gemma")):
                    if "embedding" not in name.lower() and "tts" not in name.lower():
                        found.append(name)
        except Exception:
            return []
        return found[:6]

    def _extract_text_anti_thought(self, response: Any) -> str:
        parts_out: list[str] = []
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            for p in parts:
                if self.filter_thought and getattr(p, "thought", False):
                    continue
                t = getattr(p, "text", None)
                if t:
                    parts_out.append(str(t))
        if parts_out:
            return "\n".join(parts_out).strip()
        return str(getattr(response, "text", "") or "").strip()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_output_tokens: int = 512,
        json_mode: bool = True,
    ) -> dict[str, Any]:
        candidates = ([self.active_model] if self.active_model else []) + [
            m for m in self.model_cascade if m != self.active_model
        ]
        last_err = ""

        for attempt_round in range(2):
            for model_name in candidates:
                for retry in range(2):
                    t0 = time.perf_counter()
                    try:
                        effective_max_tokens = max(int(max_output_tokens), self.default_max_output_tokens)
                        cfg_kwargs: dict[str, Any] = {
                            "system_instruction": system_prompt,
                            "temperature": float(temperature),
                            "max_output_tokens": effective_max_tokens,
                        }
                        if json_mode and "gemma" not in model_name.lower():
                            cfg_kwargs["response_mime_type"] = "application/json"
                        use_thinking_config = (
                            self.thinking_budget is not None
                            and "gemma" not in model_name.lower()
                            and hasattr(self._types, "ThinkingConfig")
                        )
                        if use_thinking_config:
                            cfg_kwargs["thinking_config"] = self._types.ThinkingConfig(
                                thinking_budget=int(self.thinking_budget)
                            )

                        try:
                            resp = self.client.models.generate_content(
                                model=model_name,
                                contents=user_prompt,
                                config=self._types.GenerateContentConfig(**cfg_kwargs),
                            )
                        except Exception as inner_exc:
                            msg = str(inner_exc).lower()
                            if use_thinking_config and ("thinking" in msg or "budget" in msg):
                                cfg_kwargs.pop("thinking_config", None)
                                resp = self.client.models.generate_content(
                                    model=model_name,
                                    contents=user_prompt,
                                    config=self._types.GenerateContentConfig(**cfg_kwargs),
                                )
                            else:
                                raise
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        text = self._extract_text_anti_thought(resp)
                        usage = getattr(resp, "usage_metadata", None)
                        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                        self.active_model = model_name
                        return {
                            "text": text,
                            "latency_ms": round(latency_ms, 2),
                            "input_tokens": in_tok,
                            "output_tokens": out_tok,
                            "model_used": model_name,
                            "error": "",
                        }
                    except Exception as exc:
                        last_err = f"{model_name}: {type(exc).__name__}: {exc}"
                        msg = str(exc).lower()
                        if "429" in msg or "quota" in msg or "rate" in msg:
                            time.sleep(2.5 * (retry + 1))
                            continue
                        break

            if attempt_round == 0 and self.enable_dynamic:
                discovered = [m for m in self._discover_models() if m not in candidates]
                if not discovered:
                    break
                candidates = discovered
            else:
                break

        return {
            "text": "",
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "model_used": "failed",
            "error": last_err[:300],
        }


class LocalSLMClient:
    """SLM local Qwen2.5-1.5B-Instruct (GGUF Q4_K_M) via llama-server.exe (AVX1-safe)."""

    def __init__(self, cfg: dict[str, Any], repo_root: Path) -> None:
        slm_cfg = cfg["generation"]["local_slm"]
        cache_dir = repo_root / "models_cache" / "slm_gguf"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = slm_cfg["gguf_filename"]

        local_gguf = cache_dir / self.model_name
        if local_gguf.exists():
            model_path = str(local_gguf)
        else:
            model_path = hf_hub_download(
                repo_id=slm_cfg["hf_repo"],
                filename=self.model_name,
                local_dir=str(cache_dir),
            )

        bin_dir = repo_root / "models_cache" / "llama_cpp_bin"
        server_candidates = list(bin_dir.rglob("llama-server.exe"))
        if not server_candidates:
            raise FileNotFoundError(f"llama-server.exe nao encontrado em {bin_dir}")
        server_exe = server_candidates[0]

        self.port = int(slm_cfg.get("server_port", 8089))
        self.base_url = f"http://127.0.0.1:{self.port}"
        cmd = [
            str(server_exe),
            "-m",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-c",
            str(int(slm_cfg.get("n_ctx", 2048))),
            "-t",
            str(int(slm_cfg.get("n_threads", 4))),
        ]
        t0 = time.perf_counter()
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        atexit.register(self.close)
        self._wait_ready(timeout_sec=120)
        self.load_time_sec = round(time.perf_counter() - t0, 2)

    def _wait_ready(self, timeout_sec: int = 120) -> None:
        deadline = time.perf_counter() + timeout_sec
        health_url = f"{self.base_url}/health"
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"llama-server.exe encerrou prematuramente (code={self._proc.returncode})")
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.5)
        self.close()
        raise TimeoutError(f"llama-server.exe nao ficou pronto em {timeout_sec}s.")

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_output_tokens: int = 320,
        json_mode: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_output_tokens),
            "seed": 42,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            text = str(body["choices"][0]["message"]["content"]).strip()
            usage = body.get("usage", {})
            return {
                "text": text,
                "latency_ms": round(latency_ms, 2),
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
                "model_used": self.model_name,
                "error": "",
            }
        except Exception as exc:
            return {
                "text": "",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "input_tokens": 0,
                "output_tokens": 0,
                "model_used": self.model_name,
                "error": f"{type(exc).__name__}: {exc}"[:300],
            }
