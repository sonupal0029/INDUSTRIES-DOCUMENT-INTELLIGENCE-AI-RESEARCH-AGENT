import pytest
from pydantic import BaseModel

from app.core.config import Settings
from app.core.errors import ProviderError
from app.llm.providers import (GeminiProvider, OllamaProvider, OpenAICompatProvider, build_llm, parse_openai_stream_line)
from tests.conftest import run

MSGS = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "again"}]
KEY = "sk-SECRET-123"


class FakePoster:
    def __init__(self, status=200, data=None, lines=()):
        self.status, self.data, self.lines, self.calls = status, data or {}, lines, []

    async def post_json(self, url, headers, body, timeout):
        self.calls.append((url, headers, body))
        return self.status, self.data

    async def stream_lines(self, url, headers, body, timeout):
        self.calls.append((url, headers, body))
        for line in self.lines:
            yield line


def openai(poster, name="openai"):
    return OpenAICompatProvider(name, "gpt-x", "https://api.example.com/v1/", KEY, poster)


def test_openai_request_and_response_and_usage():
    p = FakePoster(data={"choices": [{"message": {"content": "hello there"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 3}})
    llm = openai(p)
    assert run(llm.complete(MSGS, temperature=0.2, json_mode=True)) == "hello there"
    url, headers, body = p.calls[0]
    assert url == "https://api.example.com/v1/chat/completions" and headers["Authorization"] == f"Bearer {KEY}"
    assert body["model"] == "gpt-x" and body["messages"] == MSGS and body["temperature"] == 0.2
    assert body["response_format"] == {"type": "json_object"}
    assert llm.usage == {"calls": 1, "prompt_tokens": 10, "completion_tokens": 3}


def test_http_error_message_never_contains_the_api_key():
    llm = openai(FakePoster(status=401, data={"error": {"message": "Incorrect API key provided"}}))
    with pytest.raises(ProviderError) as e:
        run(llm.complete(MSGS))
    assert "401" in e.value.message and KEY not in e.value.message


def test_unexpected_response_shape_is_a_clean_error():
    with pytest.raises(ProviderError, match="unexpected"):
        run(openai(FakePoster(data={"weird": 1})).complete(MSGS))


def test_openai_stream_parsing():
    lines = ['data: {"choices":[{"delta":{"role":"assistant"}}]}', 'data: {"choices":[{"delta":{"content":"Hel"}}]}', "",
             'data: {"choices":[{"delta":{"content":"lo"}}]}', "data: [DONE]"]
    p = FakePoster(lines=lines)

    async def collect():
        return [x async for x in openai(p).stream(MSGS)]

    assert run(collect()) == ["Hel", "lo"] and p.calls[0][2]["stream"] is True
    assert parse_openai_stream_line("garbage") is None and parse_openai_stream_line("data: {bad") is None


def test_gemini_request_shape():
    p = FakePoster(data={"candidates": [{"content": {"parts": [{"text": "he"}, {"text": "llo"}]}}],
                         "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 2}})
    llm = GeminiProvider("gemini-x", KEY, poster=p)
    assert run(llm.complete(MSGS, json_mode=True)) == "hello"
    url, headers, body = p.calls[0]
    assert url.endswith("/models/gemini-x:generateContent") and headers["x-goog-api-key"] == KEY and KEY not in url
    assert body["systemInstruction"]["parts"][0]["text"] == "be brief"
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["generationConfig"]["responseMimeType"] == "application/json" and llm.usage["prompt_tokens"] == 7


def test_gemini_blocked_response_is_a_clean_error():
    with pytest.raises(ProviderError, match="no answer"):
        run(GeminiProvider("g", KEY, poster=FakePoster(data={"promptFeedback": {"blockReason": "SAFETY"}})).complete(MSGS))


def test_ollama_request_and_stream():
    p = FakePoster(data={"message": {"content": "ok"}, "prompt_eval_count": 5, "eval_count": 1}, lines=['{"message":{"content":"a"}}', '{"message":{"content":"b"}}', "not json"])
    llm = OllamaProvider("llama-x", poster=p)
    assert run(llm.complete(MSGS, json_mode=True)) == "ok"
    url, headers, body = p.calls[0]
    assert url == "http://localhost:11434/api/chat" and body["stream"] is False and body["format"] == "json" and "Authorization" not in headers

    async def collect():
        return [x async for x in llm.stream(MSGS)]

    assert run(collect()) == ["a", "b"]


def test_build_llm_validation_and_types():
    assert build_llm(Settings()) is None
    with pytest.raises(ProviderError, match="LLM_MODEL"):
        build_llm(Settings(llm_provider="openai"))
    with pytest.raises(ProviderError, match="LLM_API_KEY"):
        build_llm(Settings(llm_provider="groq", llm_model="m"))
    assert isinstance(build_llm(Settings(llm_provider="openai", llm_model="m", llm_api_key="k")), OpenAICompatProvider)
    groq = build_llm(Settings(llm_provider="groq", llm_model="m", llm_api_key="k"))
    assert groq.base_url == "https://api.groq.com/openai/v1" and groq.name == "groq"
    assert isinstance(build_llm(Settings(llm_provider="gemini", llm_model="m", llm_api_key="k")), GeminiProvider)
    assert isinstance(build_llm(Settings(llm_provider="ollama", llm_model="m")), OllamaProvider)   # no key needed


class Person(BaseModel):
    name: str
    age: int


class ScriptedLLM(OpenAICompatProvider):
    def __init__(self, *replies):
        super().__init__("fake", "m", "http://x", "k", FakePoster())
        self.replies = list(replies)

    async def complete(self, messages, temperature=0.0, json_mode=False):
        return self.replies.pop(0)


def test_structured_output_validates_and_retries():
    ok = run(ScriptedLLM('Sure! {"name": "Asha", "age": 30}').complete_structured(MSGS, Person))
    assert ok == Person(name="Asha", age=30)
    retried = run(ScriptedLLM('{"name": "Asha"}', '{"name": "Asha", "age": "x"}', '{"name": "Asha", "age": 31}').complete_structured(MSGS, Person))
    assert retried.age == 31
    with pytest.raises(ProviderError, match="valid structured output"):
        run(ScriptedLLM("nope", "nope", "nope").complete_structured(MSGS, Person))
