"""Unit tests for Phase 2 prompt_processor using mocked LLM clients and responses."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Type

import pytest
import requests
from pydantic import BaseModel

# Ensure `backend` is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.prompt.llm_client import (
    BaseLLMClient,
    GeminiLLMClient,
    LLMConfig,
    OpenAICompatibleLLMClient,
    _parse_json_dict,
    create_llm_client,
)
from backend.prompt.prompt_processor import process_prompt, process_prompt_model
from backend.prompt.schemas import (
    InputValidationError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMResponseValidationError,
    MissingAPIKeyError,
    ProcessedPromptResult,
)


class MockLLMClient(BaseLLMClient):
    """Deterministic mock LLM client returning pre-configured payloads or exceptions."""

    def __init__(self, payload: Any = None, error: Exception | None = None) -> None:
        self.payload = payload
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def extract_scene_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> Dict[str, Any]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response_schema": response_schema,
            }
        )
        if self.error is not None:
            raise self.error
        return self.payload


def _sample_forest_river_payload() -> Dict[str, Any]:
    return {
        "scene": "outdoor",
        "environment": "forest near a river",
        "total_duration": 9.0,
        "events": [
            {
                "event_id": 1,
                "sound": "footsteps",
                "object": "running shoes",
                "material": "rubber",
                "surface": "forest ground with leaves and soil",
                "action": "running",
                "characteristics": ["fast", "rhythmic", "crunchy"],
                "start_time": 0.0,
                "end_time": 3.5,
                "timestamp_source": "estimated",
                "description": "Fast footsteps running over dry leaves and forest soil",
                "generation_prompt": "Close-up recording of fast running footsteps on forest soil and dry leaves in an outdoor woodland",
            },
            {
                "event_id": 2,
                "sound": "footsteps",
                "object": "running shoes",
                "material": "rubber",
                "surface": "forest ground near riverbank",
                "action": "slowing and stopping",
                "characteristics": ["decelerating", "soft", "brief"],
                "start_time": 3.5,
                "end_time": 4.8,
                "timestamp_source": "estimated",
                "description": "Footsteps slowing to a stop near the riverbank",
                "generation_prompt": "Person slowing down and stopping footsteps on dirt and pebbles near a river",
            },
            {
                "event_id": 3,
                "sound": "water splash",
                "object": "person",
                "material": None,
                "surface": "river water",
                "action": "jumping into water",
                "characteristics": ["loud", "sudden", "heavy"],
                "start_time": 5.0,
                "end_time": 6.4,
                "timestamp_source": "estimated",
                "description": "Heavy splash as the person jumps into the river",
                "generation_prompt": "Loud heavy water splash of a person jumping into a natural river outdoors",
            },
            {
                "event_id": 4,
                "sound": "water movement",
                "object": "river water",
                "material": "water",
                "surface": "river",
                "action": "sloshing and rippling",
                "characteristics": ["turbulent", "fading", "wet"],
                "start_time": 6.2,
                "end_time": 9.0,
                "timestamp_source": "estimated",
                "description": "Turbulent water movement and ripples settling after impact",
                "generation_prompt": "Natural river water sloshing and rippling after a heavy splash, gradually calming",
            },
        ],
    }


def test_process_prompt_valid_sequential_extraction() -> None:
    mock_client = MockLLMClient(payload=_sample_forest_river_payload())
    result = process_prompt(
        "A person runs through a forest, stops near a river and jumps into the water.",
        llm_client=mock_client,
    )

    assert len(mock_client.calls) == 1
    assert result["scene"] == "outdoor"
    assert result["environment"] == "forest near a river"
    assert result["total_duration"] == 9.0
    assert result["duration_source"] == "estimated"
    assert len(result["events"]) == 4
    assert result["events"][2]["material"] is None
    assert result["events"][0]["timestamp_source"] == "estimated"
    # Verify JSON serializability
    serialized = json.dumps(result)
    assert "water splash" in serialized


def test_process_prompt_with_user_provided_total_duration() -> None:
    payload = {
        "scene": "outdoor",
        "environment": "metal-roofed shelter in heavy storm",
        "total_duration": 8.0,
        "events": [
            {
                "event_id": 1,
                "sound": "heavy rain",
                "object": "raindrops",
                "material": "water",
                "surface": "metal roof",
                "action": "pouring continuously",
                "characteristics": ["heavy", "continuous", "metallic", "pattering"],
                "start_time": 0.0,
                "end_time": 8.0,
                "timestamp_source": "estimated",
                "description": "Heavy rain continuously hitting a corrugated metal roof",
                "generation_prompt": "Continuous heavy rain falling and pattering loudly on a corrugated metal roof",
            },
            {
                "event_id": 2,
                "sound": "thunder",
                "object": "thundercloud",
                "material": None,
                "surface": None,
                "action": "rumbling in the distance",
                "characteristics": ["low-frequency", "distant", "rumbling"],
                "start_time": 2.5,
                "end_time": 6.5,
                "timestamp_source": "estimated",
                "description": "Distant low-frequency thunder rumble overlapping the rain",
                "generation_prompt": "Distant low-frequency thunder rumbling softly in an outdoor storm",
            },
        ],
    }
    model_result = process_prompt_model(
        "Heavy rain falls on a metal roof while thunder rumbles in the distance.",
        total_duration=8.0,
        llm_client=MockLLMClient(payload=payload),
    )

    assert isinstance(model_result, ProcessedPromptResult)
    assert model_result.duration_source == "user_provided"
    assert model_result.total_duration == 8.0
    assert model_result.events[1].start_time < model_result.events[0].end_time
    assert model_result.to_scene_info().environment == "metal-roofed shelter in heavy storm"


@pytest.mark.parametrize("bad_description", ["", "   ", "ab"])
def test_invalid_user_description_raises(bad_description: str) -> None:
    with pytest.raises(InputValidationError):
        process_prompt(bad_description, llm_client=MockLLMClient(payload={}))


@pytest.mark.parametrize("bad_duration", [0, -3.5, float("nan"), float("inf"), True])
def test_invalid_total_duration_raises(bad_duration: Any) -> None:
    with pytest.raises(InputValidationError):
        process_prompt("A dog barking.", total_duration=bad_duration, llm_client=MockLLMClient(payload={}))


def test_missing_events_raises_validation_error() -> None:
    payload = {
        "scene": "indoor",
        "environment": "quiet room",
        "total_duration": 5.0,
        "events": [],
    }
    with pytest.raises(LLMResponseValidationError):
        process_prompt("A quiet room.", llm_client=MockLLMClient(payload=payload))


def test_negative_or_inverted_timestamps_rejected() -> None:
    negative_payload = _sample_forest_river_payload()
    negative_payload["events"][0]["start_time"] = -0.5
    with pytest.raises(LLMResponseValidationError):
        process_prompt("Test", llm_client=MockLLMClient(payload=negative_payload))

    inverted_payload = _sample_forest_river_payload()
    inverted_payload["events"][0]["start_time"] = 4.0
    inverted_payload["events"][0]["end_time"] = 3.0
    with pytest.raises(LLMResponseValidationError):
        process_prompt("Test", llm_client=MockLLMClient(payload=inverted_payload))


def test_event_exceeding_total_duration_rejected() -> None:
    payload = _sample_forest_river_payload()
    with pytest.raises(LLMResponseValidationError):
        process_prompt(
            "A person runs through a forest, stops near a river and jumps into the water.",
            total_duration=5.0,
            llm_client=MockLLMClient(payload=payload),
        )


def test_out_of_order_events_rejected() -> None:
    payload = _sample_forest_river_payload()
    payload["events"][1]["start_time"] = 6.0
    payload["events"][1]["end_time"] = 7.0
    # Event 3 starts at 5.0, before event 2's start_time 6.0
    with pytest.raises(LLMResponseValidationError):
        process_prompt("Test sequence", llm_client=MockLLMClient(payload=payload))


def test_malformed_json_rejected() -> None:
    with pytest.raises(LLMResponseValidationError):
        _parse_json_dict("{not valid json")
    with pytest.raises(LLMResponseValidationError):
        _parse_json_dict("")
    assert _parse_json_dict("```json\n{\"scene\": \"indoor\"}\n```") == {"scene": "indoor"}


def test_missing_api_keys_raise_explicit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("backend.prompt.llm_client.load_environment_variables", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError):
        GeminiLLMClient(config=LLMConfig(provider="gemini"))

    with pytest.raises(MissingAPIKeyError):
        OpenAICompatibleLLMClient(config=LLMConfig(provider="openai"))


def test_rate_limit_and_connection_errors_handled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("backend.prompt.llm_client.load_environment_variables", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key")
    client = OpenAICompatibleLLMClient(
        config=LLMConfig(provider="openai", max_retries=1, retry_base_delay_s=0.0)
    )

    class RateLimitResp:
        status_code = 429

    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: RateLimitResp())
    with pytest.raises(LLMRateLimitError):
        process_prompt("A glass breaking on a hard floor.", llm_client=client)

    def raise_conn_error(*args, **kwargs):
        raise requests.ConnectionError("Network unreachable")

    monkeypatch.setattr(requests, "post", raise_conn_error)
    with pytest.raises(LLMConnectionError):
        process_prompt("A glass breaking on a hard floor.", llm_client=client)


def test_unsupported_provider_raises() -> None:
    with pytest.raises(ValueError):
        create_llm_client(LLMConfig(provider="unknown_provider"))
