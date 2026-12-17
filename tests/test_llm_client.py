"""Tests for monkey_core.llm_client.OllamaClient: payload shape, role routing, and error paths."""

from __future__ import annotations

import json

import aiohttp
import pytest
from aioresponses import aioresponses
from pydantic import BaseModel, ValidationError

from monkey_core.llm_client import OllamaClient
from monkey_core.ports import LLMProvider
from monkey_core.provenance import LLMCallEvent, ProvenanceRecorder, recording

CHAT_URL = "http://ollama.local:11434/api/chat"


class _SampleOut(BaseModel):
    label: str
    score: float


async def test_ollama_client_structured_payload_and_role_routing() -> None:
    """Verify POST /api/chat sends format JSON schema, options.num_ctx, stream=False, and routes roles accurately."""
    assert isinstance(OllamaClient(), LLMProvider)

    with aioresponses() as mocked:
        mocked.post(
            CHAT_URL,
            status=200,
            payload={"message": {"role": "assistant", "content": json.dumps({"label": "first", "score": 0.9})}},
        )
        mocked.post(
            CHAT_URL,
            status=200,
            payload={"message": {"role": "assistant", "content": json.dumps({"label": "second", "score": 0.5})}},
        )
        async with OllamaClient(
            base_url="http://ollama.local:11434",
            synthesis_model="gemma4:31b",
            fast_chunk_model="mistral",
            num_ctx=16384,
        ) as client:
            first = await client.generate_structured("prompt one", _SampleOut, role="structure")
            second = await client.generate_structured("prompt two", _SampleOut, role="synthesis")

    assert first == _SampleOut(label="first", score=0.9)
    assert second == _SampleOut(label="second", score=0.5)

    routes = [
        (method, url)
        for (method, url) in mocked.requests
        if method == "POST" and str(url) == CHAT_URL
    ]
    assert len(routes) == 1
    calls = mocked.requests[routes[0]]
    assert len(calls) == 2

    first_body = calls[0].kwargs["json"]
    second_body = calls[1].kwargs["json"]
    for body in (first_body, second_body):
        assert body["stream"] is False
        assert body["options"]["num_ctx"] == 16384
        assert "properties" in body["format"]
    assert first_body["model"] == "mistral"
    assert second_body["model"] == "gemma4:31b"


async def test_ollama_client_http_500_raises_client_response_error() -> None:
    """Verify HTTP 500 from Ollama raises aiohttp.ClientResponseError."""
    with aioresponses() as mocked:
        mocked.post(CHAT_URL, status=500, body="internal server error")
        async with OllamaClient(base_url="http://ollama.local:11434") as client:
            with pytest.raises(aiohttp.ClientResponseError):
                await client.generate_structured("prompt", _SampleOut, role="synthesis")


async def test_ollama_client_malformed_json_raises_validation_error() -> None:
    """Verify invalid assistant JSON raises pydantic.ValidationError."""
    with aioresponses() as mocked:
        mocked.post(
            CHAT_URL,
            status=200,
            payload={"message": {"role": "assistant", "content": "not-valid-json{"}},
        )
        async with OllamaClient(base_url="http://ollama.local:11434") as client:
            with pytest.raises(ValidationError):
                await client.generate_structured("prompt", _SampleOut, role="synthesis")


OK_BODY = {"message": {"role": "assistant", "content": "hello"}}


def _calls(mocked: aioresponses) -> int:
    """Return how many requests the mock received."""
    return sum(len(group) for group in mocked.requests.values())


def test_default_timeout_is_300_seconds() -> None:
    assert OllamaClient().request_timeout_s == 300.0
    assert OllamaClient().max_retries == 2


async def test_retries_502_503_504_then_succeeds() -> None:
    """Verify 502/503/504 are retried and the final 200 response is returned."""
    with aioresponses() as mocked:
        mocked.post(CHAT_URL, status=502)
        mocked.post(CHAT_URL, status=503)
        mocked.post(CHAT_URL, status=200, payload=OK_BODY)
        async with OllamaClient(base_url="http://ollama.local:11434", retry_backoff_s=0.0) as client:
            result = await client.generate_text("prompt")
        assert result == "hello"
        assert _calls(mocked) == 3


async def test_retries_connection_error_then_succeeds() -> None:
    """Verify a connection error is retried and the following 200 response is returned."""
    with aioresponses() as mocked:
        mocked.post(CHAT_URL, exception=aiohttp.ClientConnectionError("refused"))
        mocked.post(CHAT_URL, status=200, payload=OK_BODY)
        async with OllamaClient(base_url="http://ollama.local:11434", retry_backoff_s=0.0) as client:
            result = await client.generate_text("prompt")
        assert result == "hello"
        assert _calls(mocked) == 2


async def test_gives_up_after_the_retry_limit() -> None:
    """Verify that after max_retries+1 failing 504s the last error is raised, no more."""
    with aioresponses() as mocked:
        mocked.post(CHAT_URL, status=504)
        mocked.post(CHAT_URL, status=504)
        mocked.post(CHAT_URL, status=504)
        async with OllamaClient(base_url="http://ollama.local:11434", retry_backoff_s=0.0) as client:
            with pytest.raises(aiohttp.ClientResponseError):
                await client.generate_text("prompt")
        assert _calls(mocked) == 3


@pytest.mark.parametrize(
    ("exc", "exc_type"),
    [
        (TimeoutError(), TimeoutError),
        (aiohttp.ServerTimeoutError("read"), aiohttp.ServerTimeoutError),
    ],
    ids=["timeout", "server_timeout"],
)
async def test_never_retries_a_timeout(exc: Exception, exc_type: type[BaseException]) -> None:
    """Verify that a timeout is never retried: the exception propagates after one request."""
    with aioresponses() as mocked:
        mocked.post(CHAT_URL, exception=exc)
        mocked.post(CHAT_URL, status=200, payload=OK_BODY)
        async with OllamaClient(base_url="http://ollama.local:11434", retry_backoff_s=0.0) as client:
            with pytest.raises(exc_type):
                await client.generate_text("prompt")
        assert _calls(mocked) == 1


async def test_never_retries_http_500() -> None:
    """Verify that HTTP 500 is never retried: the ClientResponseError propagates after one request."""
    with aioresponses() as mocked:
        mocked.post(CHAT_URL, status=500)
        mocked.post(CHAT_URL, status=200, payload=OK_BODY)
        async with OllamaClient(base_url="http://ollama.local:11434", retry_backoff_s=0.0) as client:
            with pytest.raises(aiohttp.ClientResponseError):
                await client.generate_text("prompt")
        assert _calls(mocked) == 1


async def test_completed_calls_are_recorded_with_retries_and_tokens() -> None:
    """With a current recorder, one event per completed request records prompt, tokens and retries."""
    recorder = ProvenanceRecorder()
    with aioresponses() as mocked:
        mocked.post(CHAT_URL, exception=aiohttp.ClientConnectionError("refused"))
        mocked.post(CHAT_URL, status=503)
        mocked.post(
            CHAT_URL,
            status=200,
            payload={
                "message": {"content": "hello"},
                "prompt_eval_count": 11,
                "eval_count": 3,
                "done_reason": "stop",
            },
        )
        async with OllamaClient(
            base_url="http://ollama.local:11434",
            num_ctx=2048,
            retry_backoff_s=0.0,
        ) as client:
            with recording(recorder):
                await client.generate_text("the prompt", system_prompt="sys", role="synthesis")

    assert len(recorder.events) == 1
    event = recorder.events[0]
    assert isinstance(event, LLMCallEvent)
    assert (event.model, event.role) == ("gemma4:31b-it-qat", "synthesis")
    assert (event.system_prompt, event.prompt, event.response) == ("sys", "the prompt", "hello")
    assert event.structured is False
    assert event.options == {"num_ctx": 2048, "temperature": 0.2}
    assert (event.prompt_tokens, event.output_tokens, event.done_reason) == (11, 3, "stop")
    assert event.attempts == 3
    assert event.retry_reasons == ["ClientConnectionError", "HTTP 503"]
    assert event.duration_s >= 0
    assert event.input_cut_off is False
    assert event.output_cut_off is False


async def test_cut_off_input_and_output_are_flagged() -> None:
    """A prompt over the context window and a 'length' stop are both flagged."""
    recorder = ProvenanceRecorder()
    with aioresponses() as mocked:
        mocked.post(
            CHAT_URL,
            status=200,
            payload={"message": {"content": "partial"}, "prompt_eval_count": 64, "done_reason": "length"},
        )
        mocked.post(CHAT_URL, status=200, payload=OK_BODY)
        async with OllamaClient(base_url="http://ollama.local:11434", num_ctx=64, retry_backoff_s=0.0) as client:
            with recording(recorder):
                await client.generate_text("x" * 400)
            await client.generate_text("not recorded")

    assert len(recorder.events) == 1
    event = recorder.events[0]
    assert event.input_cut_off is True
    assert event.output_cut_off is True


async def test_model_digests_lists_names_with_and_without_latest() -> None:
    """model_digests maps each model to its digest; 'x:latest' is also reachable as 'x'."""
    with aioresponses() as mocked:
        mocked.get(
            "http://ollama.local:11434/api/tags",
            status=200,
            payload={
                "models": [
                    {"name": "gemma4:31b", "digest": "d1"},
                    {"name": "mistral:latest", "digest": "d2"},
                    {"name": "broken"},
                ]
            },
        )
        async with OllamaClient(base_url="http://ollama.local:11434") as client:
            digests = await client.model_digests()

    assert digests == {"gemma4:31b": "d1", "mistral:latest": "d2", "mistral": "d2"}


async def test_server_version_never_fails_a_report() -> None:
    url = "http://ollama.local:11434/api/version"
    with aioresponses() as mocked:
        mocked.get(url, status=200, payload={"version": "0.40.22"})
        mocked.get(url, status=404)
        async with OllamaClient(base_url="http://ollama.local:11434") as client:
            assert [await client.server_version(), await client.server_version()] == ["0.40.22", "unknown"]
