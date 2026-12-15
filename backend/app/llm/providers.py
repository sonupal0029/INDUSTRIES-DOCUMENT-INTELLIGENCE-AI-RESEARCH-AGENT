"""LLM providers: OpenAI, Groq (OpenAI-compatible), Gemini and Ollama.

The network call is isolated in a small `HttpPoster` so the request/response handling can be
tested without internet, and so API keys never appear in error messages or logs.
Keys come from settings (.env) only.
"""
from __future__ import annotations

import abc
import json
import re
from typing import AsyncIterator, Protocol

from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.errors import ProviderError

Message = dict  # {"role": "system" | "user" | "assistant", "content": str}

DEFAULT_URLS = {
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "ollama": "http://localhost:11434",
}


class HttpPoster(Protocol):
    async def post_json(self, url: str, headers: dict, body: dict, timeout: float) -> tuple[int, dict]: ...

    def stream_lines(self, url: str, headers: dict, body: dict, timeout: float) -> AsyncIterator[str]: ...


class HttpxPoster:
    """Default poster built on httpx (pip install httpx)."""

    @staticmethod
    def _httpx():
        try:
            import httpx
        except ImportError as exc:
            raise ProviderError("httpx is not installed. Run: pip install httpx") from exc
        return httpx

    async def post_json(self, url, headers, body, timeout):
        httpx = self._httpx()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.post(url, headers=headers, json=body)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not reach the LLM provider: {type(exc).__name__}") from exc
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, {"error": r.text[:300]}

    async def stream_lines(self, url, headers, body, timeout):
        httpx = self._httpx()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", url, headers=headers, json=body) as r:
                    if r.status_code >= 400:
                        raise ProviderError(f"LLM provider returned HTTP {r.status_code}")
                    async for line in r.aiter_lines():
                        yield line
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not reach the LLM provider: {type(exc).__name__}") from exc


def _error_text(payload: dict) -> str:
    err = payload.get("error", payload)
    return str(err.get("message", err) if isinstance(err, dict) else err)[:300]


class LLMProvider(abc.ABC):
    name: str
    model: str

    def __init__(self, poster: HttpPoster | None, timeout: float):
        self.poster, self.timeout = poster or HttpxPoster(), timeout
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    @abc.abstractmethod
    async def complete(self, messages: list[Message], temperature: float = 0.0, json_mode: bool = False) -> str: ...

    async def stream(self, messages: list[Message], temperature: float = 0.0) -> AsyncIterator[str]:
        yield await self.complete(messages, temperature)      # providers without streaming return one piece

    async def complete_structured(self, messages: list[Message], schema: type[BaseModel], retries: int = 2) -> BaseModel:
        """Ask for JSON and validate it with Pydantic; on failure show the model its error and retry."""
        msgs = list(messages) + [{"role": "user", "content": "Reply with JSON only, matching this schema:\n"
                                  + json.dumps(schema.model_json_schema())}]
        last = ""
        for _ in range(retries + 1):
            raw = await self.complete(msgs, json_mode=True)
            try:
                m = re.search(r"\{.*\}", raw, re.DOTALL)
                return schema.model_validate_json(m.group(0) if m else raw)
            except (ValidationError, ValueError) as exc:
                last = str(exc)[:400]
                msgs += [{"role": "assistant", "content": raw}, {"role": "user", "content": f"Invalid ({last}). Return corrected JSON only."}]
        raise ProviderError(f"The model did not return valid structured output: {last}")

    def _track(self, prompt: int = 0, completion: int = 0) -> None:
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += prompt or 0
        self.usage["completion_tokens"] += completion or 0


class OpenAICompatProvider(LLMProvider):
    """OpenAI, Groq, and any server that speaks the OpenAI chat-completions API."""

    def __init__(self, name: str, model: str, base_url: str, api_key: str, poster=None, timeout: float = 60.0):
        super().__init__(poster, timeout)
        self.name, self.model, self.base_url, self._api_key = name, model, base_url.rstrip("/"), api_key

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}

    def _body(self, messages, temperature, json_mode, stream=False) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": temperature}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if stream:
            body["stream"] = True
        return body

    async def complete(self, messages, temperature=0.0, json_mode=False):
        status, data = await self.poster.post_json(f"{self.base_url}/chat/completions", self._headers(),
                                                   self._body(messages, temperature, json_mode), self.timeout)
        if status >= 400:
            raise ProviderError(f"{self.name} returned HTTP {status}: {_error_text(data)}")
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name} returned an unexpected response") from exc
        u = data.get("usage", {})
        self._track(u.get("prompt_tokens"), u.get("completion_tokens"))
        return text

    async def stream(self, messages, temperature=0.0):
        async for line in self.poster.stream_lines(f"{self.base_url}/chat/completions", self._headers(),
                                                   self._body(messages, temperature, False, True), self.timeout):
            piece = parse_openai_stream_line(line)
            if piece:
                yield piece
        self._track()


def parse_openai_stream_line(line: str) -> str | None:
    line = line.strip()
    if not line.startswith("data:") or line == "data: [DONE]":
        return None
    try:
        return json.loads(line[5:])["choices"][0].get("delta", {}).get("content") or None
    except (ValueError, KeyError, IndexError):
        return None


class GeminiProvider(LLMProvider):
    def __init__(self, model: str, api_key: str, base_url: str | None = None, poster=None, timeout: float = 60.0):
        super().__init__(poster, timeout)
        self.name, self.model, self._api_key = "gemini", model, api_key
        self.base_url = (base_url or DEFAULT_URLS["gemini"]).rstrip("/")

    async def complete(self, messages, temperature=0.0, json_mode=False):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages if m["role"] != "system"]
        body: dict = {"contents": contents, "generationConfig": {"temperature": temperature}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        status, data = await self.poster.post_json(f"{self.base_url}/models/{self.model}:generateContent",
                                                   {"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
                                                   body, self.timeout)
        if status >= 400:
            raise ProviderError(f"gemini returned HTTP {status}: {_error_text(data)}")
        try:
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("gemini returned no answer (the request may have been blocked)") from exc
        u = data.get("usageMetadata", {})
        self._track(u.get("promptTokenCount"), u.get("candidatesTokenCount"))
        return text


class OllamaProvider(LLMProvider):
    def __init__(self, model: str, base_url: str | None = None, poster=None, timeout: float = 120.0):
        super().__init__(poster, timeout)
        self.name, self.model = "ollama", model
        self.base_url = (base_url or DEFAULT_URLS["ollama"]).rstrip("/")

    async def complete(self, messages, temperature=0.0, json_mode=False):
        body = {"model": self.model, "messages": messages, "stream": False, "options": {"temperature": temperature}}
        if json_mode:
            body["format"] = "json"
        status, data = await self.poster.post_json(f"{self.base_url}/api/chat", {"Content-Type": "application/json"},
                                                   body, self.timeout)
        if status >= 400:
            raise ProviderError(f"ollama returned HTTP {status}: {_error_text(data)}")
        try:
            text = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise ProviderError("ollama returned an unexpected response") from exc
        self._track(data.get("prompt_eval_count"), data.get("eval_count"))
        return text

    async def stream(self, messages, temperature=0.0):
        body = {"model": self.model, "messages": messages, "stream": True, "options": {"temperature": temperature}}
        async for line in self.poster.stream_lines(f"{self.base_url}/api/chat", {"Content-Type": "application/json"},
                                                   body, self.timeout):
            try:
                piece = json.loads(line).get("message", {}).get("content")
            except ValueError:
                continue
            if piece:
                yield piece
        self._track()


def build_llm(s: Settings, poster: HttpPoster | None = None) -> LLMProvider | None:
    """The configured provider, or None when LLM_PROVIDER=none."""
    p = s.llm_provider
    if p == "none":
        return None
    if not s.llm_model:
        raise ProviderError("LLM_MODEL must be set when LLM_PROVIDER is not 'none'.")
    if p != "ollama" and not s.llm_api_key:
        raise ProviderError(f"LLM_API_KEY is required for provider '{p}'. Put it in .env (never in code).")
    base = s.llm_base_url or DEFAULT_URLS[p]
    if p in {"openai", "groq"}:
        return OpenAICompatProvider(p, s.llm_model, base, s.llm_api_key, poster, s.llm_timeout_s)
    if p == "gemini":
        return GeminiProvider(s.llm_model, s.llm_api_key, s.llm_base_url, poster, s.llm_timeout_s)
    return OllamaProvider(s.llm_model, s.llm_base_url, poster, s.llm_timeout_s)
