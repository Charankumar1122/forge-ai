"""LLM access layer.

Everything in ForgeAI talks to a *small open model* through this module.

Backends (chosen with env vars or arguments):
  * local GGUF via llama-cpp-python   -> FORGEAI_AGENT_MODEL=/path/model.gguf
  * any OpenAI-compatible server      -> FORGEAI_AGENT_MODEL=openai:http://localhost:11434/v1|qwen2.5:1.5b
    (Ollama, vLLM, llama.cpp server, Groq, ... all speak this protocol)

Two roles exist on purpose:
  * "worker" model  - generates the agent's answers, requirements, eval questions
  * "judge"  model  - a *different model family* used only for judging
                      (defence against self-preference bias).

Every call is
  * budget-accounted (tokens + wall-clock) through `Budget`
  * appended to a JSONL trace (prompt, schema, output, tokens, seconds)
  * cached on disk keyed by the full request, so an interrupted run resumes
    where it stopped and re-running a finished stage is free & deterministic.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

DEFAULT_WORKER = os.environ.get("FORGEAI_AGENT_MODEL", "models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
DEFAULT_JUDGE = os.environ.get("FORGEAI_JUDGE_MODEL", "models/llama-3.2-3b-instruct-q4_k_m.gguf")
CACHE_DIR = Path(os.environ.get("FORGEAI_CACHE", ".forgeai_cache"))


class BudgetExceeded(Exception):
    pass


@dataclass
class Budget:
    """Token / wall-clock budget for one factory run (stretch goal: budget enforcement)."""
    max_tokens: Optional[int] = None      # prompt+completion tokens across all calls
    max_seconds: Optional[float] = None   # wall-clock for the whole run
    tokens_used: int = 0
    calls: int = 0
    cache_hits: int = 0
    started: float = field(default_factory=time.time)
    llm_seconds: float = 0.0

    def charge(self, tokens: int, seconds: float) -> None:
        self.tokens_used += tokens
        self.calls += 1
        self.llm_seconds += seconds

    def elapsed(self) -> float:
        return time.time() - self.started

    def exhausted(self) -> Optional[str]:
        if self.max_tokens is not None and self.tokens_used >= self.max_tokens:
            return f"token budget exhausted ({self.tokens_used}/{self.max_tokens})"
        if self.max_seconds is not None and self.elapsed() >= self.max_seconds:
            return f"time budget exhausted ({self.elapsed():.0f}s/{self.max_seconds:.0f}s)"
        return None

    def snapshot(self) -> dict:
        return {"tokens_used": self.tokens_used, "llm_calls": self.calls,
                "cache_hits": self.cache_hits, "llm_seconds": round(self.llm_seconds, 1),
                "elapsed_seconds": round(self.elapsed(), 1)}


class Trace:
    """Append-only JSONL log of every LLM call made during a run."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.stage = "init"

    def set_stage(self, stage: str) -> None:
        self.stage = stage

    def write(self, rec: dict) -> None:
        if not self.path:
            return
        rec = {"stage": self.stage, **rec}
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


_local_models: dict[str, Any] = {}
_model_lock = threading.Lock()


def _load_local(path: str, n_ctx: int):
    with _model_lock:
        if path not in _local_models:
            from llama_cpp import Llama  # imported lazily so the package imports without it
            _local_models[path] = Llama(
                model_path=path, n_ctx=n_ctx, n_threads=int(os.environ.get("FORGEAI_THREADS", os.cpu_count() or 2)),
                n_batch=512, verbose=False, seed=7,
            )
        return _local_models[path]


class LLM:
    def __init__(self, spec: str, role: str = "worker", budget: Optional[Budget] = None,
                 trace: Optional[Trace] = None, n_ctx: int = 4096, use_cache: bool = True):
        self.spec = spec
        self.role = role
        self.budget = budget or Budget()
        self.trace = trace or Trace()
        self.n_ctx = n_ctx
        self.use_cache = use_cache

    @property
    def model_name(self) -> str:
        return Path(self.spec.split("|")[-1]).name if "|" in self.spec else Path(self.spec).name

    # ------------------------------------------------------------------ public
    def chat(self, system: str, user: str, *, schema: Optional[dict] = None, max_tokens: int = 300,
             temperature: float = 0.0, purpose: str = "") -> Any:
        """Return parsed JSON when `schema` is given (grammar-constrained), else raw text."""
        why = self.budget.exhausted()
        if why:
            raise BudgetExceeded(why)

        key = hashlib.sha256(json.dumps([self.model_name, system, user, schema, max_tokens, temperature],
                                        sort_keys=True).encode()).hexdigest()
        cpath = CACHE_DIR / f"{key}.json"
        if self.use_cache and cpath.exists():
            rec = json.loads(cpath.read_text())
            self.budget.cache_hits += 1
            self.budget.charge(rec["tokens"], rec["seconds"])   # replay keeps the ORIGINAL model-time
            self.trace.write({"role": self.role, "model": self.model_name, "purpose": purpose, "cached": True,
                              "system": system, "user": user, "schema": bool(schema), "output": rec["output"],
                              "tokens": rec["tokens"], "seconds": rec["seconds"]})
            return self._parse(rec["output"], schema)

        t0 = time.time()
        if self.spec.startswith("openai:"):
            text, toks = self._call_openai(system, user, schema, max_tokens, temperature)
        else:
            text, toks = self._call_local(system, user, schema, max_tokens, temperature)
        dt = time.time() - t0
        self.budget.charge(toks, dt)
        self.trace.write({"role": self.role, "model": self.model_name, "purpose": purpose, "cached": False,
                          "system": system, "user": user, "schema": bool(schema), "output": text,
                          "tokens": toks, "seconds": round(dt, 2)})
        if self.use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps({"output": text, "tokens": toks, "seconds": round(dt, 2)}))
        return self._parse(text, schema)

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _parse(text: str, schema: Optional[dict]) -> Any:
        if schema is None:
            return text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # grammar-constrained output can still be cut off by max_tokens; salvage what we can
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                try:
                    return json.loads(text[start:end + 1])
                except json.JSONDecodeError:
                    pass
            return {"_parse_error": True, "_raw": text}

    def _call_local(self, system, user, schema, max_tokens, temperature):
        llm = _load_local(self.spec, self.n_ctx)
        kwargs: dict[str, Any] = {}
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object", "schema": schema}
        with _model_lock:  # llama.cpp contexts are not thread-safe
            out = llm.create_chat_completion(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=max_tokens, temperature=temperature, **kwargs)
        usage = out.get("usage", {})
        return out["choices"][0]["message"]["content"] or "", usage.get("total_tokens", 0)

    def _call_openai(self, system, user, schema, max_tokens, temperature):
        import requests
        base, model = self.spec[len("openai:"):].split("|", 1)
        payload: dict[str, Any] = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
                                   "messages": [{"role": "system", "content": system},
                                                {"role": "user", "content": user}]}
        if schema is not None:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "out", "schema": schema, "strict": False}}
        headers = {"Authorization": f"Bearer {os.environ.get('FORGEAI_API_KEY', 'none')}"}
        r = requests.post(base.rstrip("/") + "/chat/completions", json=payload, headers=headers, timeout=300)
        r.raise_for_status()
        j = r.json()
        return j["choices"][0]["message"]["content"] or "", j.get("usage", {}).get("total_tokens", 0)


def make_llms(budget: Optional[Budget] = None, trace: Optional[Trace] = None,
              worker: Optional[str] = None, judge: Optional[str] = None) -> tuple[LLM, LLM]:
    budget = budget or Budget()
    trace = trace or Trace()
    return (LLM(worker or DEFAULT_WORKER, "worker", budget, trace),
            LLM(judge or DEFAULT_JUDGE, "judge", budget, trace))
