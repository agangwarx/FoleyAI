"""Main Phase 2 NLU entry point converting scene descriptions into validated Foley JSON."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from pydantic import ValidationError

from .llm_client import BaseLLMClient, LLMConfig, create_llm_client
from .prompt_templates import SYSTEM_PROMPT, build_user_prompt
from .schemas import (
    InputValidationError,
    LLMExtractionSchema,
    LLMResponseValidationError,
    ProcessedPromptResult,
)


def _validate_inputs(user_description: str, total_duration: Optional[float]) -> tuple[str, Optional[float]]:
    """Validate user description text and optional requested scene duration."""
    if not isinstance(user_description, str) or not user_description.strip():
        raise InputValidationError("user_description must be a non-empty natural-language string.")

    clean_description = user_description.strip()
    if len(clean_description) < 3:
        raise InputValidationError("user_description is too short to describe a sound scene.")

    validated_duration: Optional[float] = None
    if total_duration is not None:
        if isinstance(total_duration, bool) or not isinstance(total_duration, (int, float)):
            raise InputValidationError("total_duration must be a positive number of seconds.")
        duration_float = float(total_duration)
        if not math.isfinite(duration_float) or duration_float <= 0.0:
            raise InputValidationError("total_duration must be a finite number greater than 0.")
        validated_duration = round(duration_float, 3)

    return clean_description, validated_duration


def process_prompt_model(
    user_description: str,
    total_duration: Optional[float] = None,
    *,
    llm_client: Optional[BaseLLMClient] = None,
    config: Optional[LLMConfig] = None,
) -> ProcessedPromptResult:
    """Process a user scene description and return a validated ProcessedPromptResult model."""
    clean_description, requested_duration = _validate_inputs(user_description, total_duration)

    client = llm_client if llm_client is not None else create_llm_client(config)
    user_prompt = build_user_prompt(clean_description, total_duration=requested_duration)

    raw_payload = client.extract_scene_json(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_schema=LLMExtractionSchema,
    )
    if not isinstance(raw_payload, dict):
        raise LLMResponseValidationError(
            f"Expected JSON dictionary from LLM client, got {type(raw_payload).__name__}."
        )

    normalized_payload = dict(raw_payload)
    if requested_duration is not None:
        normalized_payload["total_duration"] = requested_duration
        normalized_payload["duration_source"] = "user_provided"
    else:
        normalized_payload["duration_source"] = "estimated"

    try:
        return ProcessedPromptResult.model_validate(normalized_payload)
    except ValidationError as exc:
        raise LLMResponseValidationError(
            f"LLM output failed structured schema validation: {exc}"
        ) from exc


def process_prompt(
    user_description: str,
    total_duration: Optional[float] = None,
    *,
    llm_client: Optional[BaseLLMClient] = None,
    config: Optional[LLMConfig] = None,
) -> Dict[str, Any]:
    """Convert a natural-language scene description into validated structured Foley JSON.

    Args:
        user_description: Natural-language description of the acoustic scene and actions.
        total_duration: Optional explicit scene duration in seconds. When omitted, the LLM
            estimates a realistic duration and marks `duration_source` as `"estimated"`.
        llm_client: Optional injected LLM client (useful for custom providers or unit tests).
        config: Optional `LLMConfig` overriding environment-based provider/model settings.

    Returns:
        A validated JSON-serializable dictionary matching `ProcessedPromptResult`.
    """
    validated = process_prompt_model(
        user_description=user_description,
        total_duration=total_duration,
        llm_client=llm_client,
        config=config,
    )
    return validated.model_dump()
