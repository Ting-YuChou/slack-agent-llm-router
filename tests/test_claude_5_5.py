"""Claude 5.5 on the chat router: request shape, response parsing and config."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import yaml

from src.llm_router_part2_inference import AnthropicProvider, remember_routing_features
from src.utils.schema import (
    ModelConfig,
    QueryRequest,
    QueryType,
    RoutingDecision,
    RoutingDecisionFeatures,
    UserTier,
)

ROOT = Path(__file__).resolve().parents[1]
SONNET = "claude-sonnet-5-5"
FALLBACK_BETA = {"anthropic-beta": "server-side-fallback-2026-07-01"}


def _request() -> QueryRequest:
    return QueryRequest(
        query="Prove that the sum of two even numbers is even",
        user_id="user-123",
        user_tier=UserTier.PREMIUM,
        max_tokens=256,
        temperature=0.3,
    )


def _model(name: str, **overrides) -> ModelConfig:
    return ModelConfig(
        name=name,
        provider="anthropic",
        max_tokens=1000000,
        cost_per_token=0.0,
        priority=2,
        capabilities=["general", "reasoning"],
        **overrides,
    )


def _complex(request: QueryRequest) -> QueryRequest:
    remember_routing_features(
        request,
        RoutingDecision(
            selected_model=SONNET,
            query_type=QueryType.REASONING,
            routing_reason="test",
            token_count=10,
            estimated_cost=0.0,
            routing_time_ms=1,
            confidence=0.9,
            features=RoutingDecisionFeatures(),
        ),
    )
    return request


def _response(*blocks) -> SimpleNamespace:
    return SimpleNamespace(
        content=list(blocks),
        usage=SimpleNamespace(input_tokens=9, output_tokens=21),
        stop_reason="end_turn",
    )


async def _call(model_name, request, model_configs=None, response=None):
    with patch(
        "src.llm_router_part2_inference.anthropic.AsyncAnthropic"
    ) as mock_anthropic:
        client = AsyncMock()
        client.messages.create.return_value = response or _response(
            SimpleNamespace(type="text", text="answer")
        )
        mock_anthropic.return_value = client
        provider = AnthropicProvider({"api_key": "test-key"}, model_configs)
        await provider.initialize()
        result = await provider.generate_response(request, model_name)
    return client.messages.create.await_args.kwargs, result


@pytest.mark.asyncio
async def test_sonnet_5_5_sends_effort_and_fallback_but_no_temperature():
    configs = {SONNET: _model(SONNET, reasoning_effort="low")}

    kwargs, _ = await _call(SONNET, _request(), configs)

    # Claude 5.5 models reject a non-default temperature with a 400.
    assert "temperature" not in kwargs
    assert kwargs["max_tokens"] == 256
    assert kwargs["extra_body"] == {
        "output_config": {"effort": "low"},
        "fallbacks": "default",
    }
    assert kwargs["extra_headers"] == FALLBACK_BETA


@pytest.mark.asyncio
async def test_complex_reasoning_raises_the_effort_and_reserves_thinking_room():
    configs = {
        SONNET: _model(
            SONNET,
            reasoning_effort="low",
            reasoning_effort_high="medium",
            reasoning_output_headroom_tokens=4096,
        )
    }

    kwargs, _ = await _call(SONNET, _complex(_request()), configs)

    assert kwargs["extra_body"]["output_config"] == {"effort": "medium"}
    # Thinking counts against max_tokens, so the answer keeps its own budget.
    assert kwargs["max_tokens"] == 256 + 4096


@pytest.mark.asyncio
async def test_an_effort_the_messages_api_does_not_take_is_not_sent():
    configs = {SONNET: _model(SONNET, reasoning_effort="minimal")}

    kwargs, _ = await _call(SONNET, _request(), configs)

    assert "output_config" not in kwargs["extra_body"]
    assert kwargs["max_tokens"] == 256


@pytest.mark.asyncio
async def test_temperature_follows_config_when_set():
    configs = {SONNET: _model(SONNET, supports_temperature=False)}
    kwargs, _ = await _call(SONNET, _request(), configs)
    assert "temperature" not in kwargs

    older = "claude-haiku-4-5"
    kwargs, _ = await _call(older, _request(), {older: _model(older)})
    assert kwargs["temperature"] == 0.3


@pytest.mark.asyncio
async def test_older_claude_requests_are_unchanged():
    kwargs, _ = await _call("claude-haiku-4-5", _request())

    assert kwargs["temperature"] == 0.3
    assert "extra_body" not in kwargs
    assert "extra_headers" not in kwargs


@pytest.mark.asyncio
async def test_only_text_blocks_reach_the_answer():
    response = _response(
        SimpleNamespace(type="thinking", thinking="", signature="sig"),
        {
            "type": "fallback",
            "from": {"model": SONNET},
            "to": {"model": "claude-sonnet-5"},
        },
        SimpleNamespace(type="text", text="the answer"),
    )

    _, result = await _call(SONNET, _request(), response=response)

    assert result.response_text == "the answer"


@pytest.mark.parametrize("filename", ["config.yaml", "config.compose.yaml"])
def test_checked_in_configs_use_claude_5_5(filename):
    text = (ROOT / "config" / filename).read_text(encoding="utf-8")
    assert "claude-sonnet-4" not in text
    assert "claude-opus-4" not in text

    router = yaml.safe_load(text)["router"]
    sonnet = router["models"][SONNET]
    assert sonnet["provider"] == "anthropic"
    assert sonnet["supports_temperature"] is False
    assert sonnet["reasoning_effort"] == "low"
    # https://platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-03.
    assert sonnet["pricing"] == {
        "input": 2.0,
        "cached_input": 0.10,
        "output": 10.0,
        "cache_write_5m": 2.5,
        "cache_write_1h": 4.0,
    }
    assert sonnet["max_output_tokens"] == 128000
