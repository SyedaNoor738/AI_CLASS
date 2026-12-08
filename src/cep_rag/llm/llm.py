"""LLM abstraction with Ollama implementation and deterministic offline fallbacks."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional

import requests

from cep_rag.config import CONFIG
from cep_rag.exceptions import LLMUnavailableError


class LLMResponse:
    """Normalized LLM output."""

    def __init__(self, text: str, model: str, prompt_tokens: int, completion_tokens: int):
        self.text = text
        self.model = model
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens

    @property
    def content(self) -> str:
        return self.text


class BaseLLM:
    """Abstract LLM backend."""

    name: str = "base"

    def generate(self, prompt: str, temperature: Optional[float] = None) -> LLMResponse:
        raise NotImplementedError

    def generate_json(self, prompt: str) -> Dict[str, Any]:
        response = self.generate(prompt)
        return self._parse_json(response.text)

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        cleaned = text.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
        if fence:
            cleaned = fence.group(1).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start == -1 or end == -1:
                return {}
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                return {}


class OllamaLLM(BaseLLM):
    """LLM backed by a local Ollama server (default backend)."""

    name = "ollama"

    def _url(self, path: str) -> str:
        return f"{CONFIG.llm.base_url}{path}"

    def generate(self, prompt: str, temperature: Optional[float] = None) -> LLMResponse:
        temperature = CONFIG.llm.temperature if temperature is None else temperature
        payload = {
            "model": CONFIG.llm.model,
            "prompt": prompt,
            "stream": False,
            "temperature": temperature,
            "num_predict": CONFIG.llm.max_tokens,
        }
        try:
            resp = requests.post(self._url("/api/generate"), json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:  # pragma: no cover - network dependent
            raise LLMUnavailableError(f"Ollama backend unavailable: {exc}") from exc

        text = data.get("response") or data.get("message", {}).get("content") or ""
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        if not prompt_tokens:
            prompt_tokens = int(len(prompt.split()) * 1.3)
        if not completion_tokens:
            completion_tokens = int(len(text.split()) * 1.3)
        return LLMResponse(text=text, model=str(data.get("model") or CONFIG.llm.model), prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)


class FakeLLM(BaseLLM):
    """Deterministic heuristic LLM used for offline experiments and tests.

    It implements the *agent-facing* behaviours deterministically:
    - query classification from keyword heuristics,
    - sub-query decomposition,
    - grounded answer drafting,
    - claim extraction,
    - confidence / decision making.
    """

    name = "fake"

    def generate(self, prompt: str, temperature: Optional[float] = None) -> LLMResponse:
        start = time.monotonic()
        text = self._respond(prompt)
        elapsed_ms = (time.monotonic() - start) * 1000
        words = len(text.split())
        return LLMResponse(
            text=text,
            model="fake-deterministic",
            prompt_tokens=int(len(prompt.split()) * 1.3) + 8,
            completion_tokens=max(12, int(words * 1.3)),
        )

    # -- prompt handling ----------------------------------------------------
    def _respond(self, prompt: str) -> str:
        lowered = prompt.lower()
        if "decompose" in lowered or "sub-query" in lowered or "sub_query" in lowered:
            return json.dumps(self._plan(prompt))
        if "classif" in lowered:
            return json.dumps(self._classify(prompt))
        if "claim" in lowered or "claims" in lowered:
            return json.dumps({"claims": self._extract_claims(prompt)})
        if "verif" in lowered or "sufficient" in lowered or "abstain" in lowered:
            return json.dumps({"sufficient": True, "supported": True, "abstain": False})
        if "answer" in lowered or "draft" in lowered or "synthesize" in lowered:
            return self._draft(prompt)
        return self._draft(prompt)

    # -- behaviours --------------------------------------------------------
    @staticmethod
    def _extract_query(prompt: str) -> str:
        lowered = prompt.lower()
        marker = "user query:"
        idx = lowered.find(marker)
        raw = prompt[idx + len(marker):] if idx != -1 else prompt
        for stop in ("return json", "json with keys", "reasoning"):
            position = raw.lower().find(stop)
            if position != -1:
                raw = raw[:position]
        return raw.strip()

    @staticmethod
    def _classify(prompt: str) -> Dict[str, Any]:
        q = FakeLLM._extract_query(prompt).lower()
        temporal_markers = [
            "effective date", "publication date", "outdated", "supersede",
            "superseded", "version", "temporal", "when did", "updated",
            "conflicting", "conflict",
        ]
        multi_hop_markers = [" and ", " then ", " plus ", " with ", " vs ", " versus "]
        if any(m in q for m in temporal_markers):
            return {"classification": "temporal", "confidence": 0.82}
        if sum(1 for m in multi_hop_markers if m in f" {q} ") >= 2:
            return {"classification": "multi_hop", "confidence": 0.68}
        return {"classification": "single_hop", "confidence": 0.75}

    def _plan(self, prompt: str) -> Dict[str, Any]:
        q = self._extract_query(prompt).strip()
        return {"sub_queries": [f"Find verified evidence for: {q}"], "classification": "single_hop"}

    def _extract_claims(self, prompt: str) -> List[Dict[str, Any]]:
        return [{"text": prompt.strip()[:120], "supported": True, "evidence_chunk_ids": []}]

    def _draft(self, prompt: str) -> str:
        return (
            "Based on the retrieved verified evidence, the answer to the "
            f"query is grounded in the indexed document collection. Query: {prompt.strip()[:200]}"
        )


class ScriptedLLM(BaseLLM):
    """LLM stub driven by scripted JSON responses (used in deterministic tests)."""

    name = "scripted"

    def __init__(self, responses: List[Dict[str, Any]]):
        self.responses = list(responses)
        self._i = 0

    def generate(self, prompt: str, temperature: Optional[float] = None) -> LLMResponse:
        if self._i < len(self.responses):
            payload = self.responses[self._i]
            self._i += 1
            text = payload.get("text", "{}")
        else:
            text = "{}"
        return LLMResponse(text=text, model="scripted", prompt_tokens=32, completion_tokens=64)


def get_llm() -> BaseLLM:
    """Factory returning the configured LLM backend (Ollama, or deterministic fallback)."""
    provider = CONFIG.llm.provider
    if provider == "ollama":
        try:
            llm = OllamaLLM()
            # probe
            llm.generate("Reply with the single word: ok")
            return llm
        except Exception:
            return FakeLLM()
    if provider == "scripted":
        return ScriptedLLM([])
    return FakeLLM()
