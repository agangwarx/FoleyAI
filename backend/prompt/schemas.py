"""Pydantic schemas and domain exceptions for Phase 2 Foley NLU extraction."""

from __future__ import annotations

import math
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

TimestampSource = Literal["estimated", "user_provided"]


class PromptProcessingError(Exception):
    """Base exception for FoleyAI prompt processing failures."""


class InputValidationError(PromptProcessingError, ValueError):
    """Raised when user input or requested total_duration is invalid."""


class MissingAPIKeyError(PromptProcessingError):
    """Raised when required LLM API credentials are missing."""


class LLMConnectionError(PromptProcessingError):
    """Raised when the LLM API cannot be reached or fails unexpectedly."""


class LLMRateLimitError(PromptProcessingError):
    """Raised when the LLM API rejects requests due to rate/quota limits."""


class LLMResponseValidationError(PromptProcessingError):
    """Raised when LLM output is malformed, incomplete, or fails Pydantic validation."""


def _clean_required_str(value: str, field_name: str) -> str:
    """Strip and validate a required non-empty text field."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"'{field_name}' must be a non-empty string.")
    return cleaned


def _clean_optional_str(value: Optional[str]) -> Optional[str]:
    """Normalize blank optional strings to None."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


class TimestampRange(BaseModel):
    """Validated non-negative time interval for a sound event."""

    start_time: float = Field(..., ge=0.0, description="Event start time in seconds (>= 0).")
    end_time: float = Field(..., gt=0.0, description="Event end time in seconds (> start_time).")
    source: TimestampSource = Field(
        default="estimated",
        description="Whether the timestamps were explicitly provided by the user or estimated.",
    )

    @model_validator(mode="after")
    def validate_interval(self) -> "TimestampRange":
        if not (math.isfinite(self.start_time) and math.isfinite(self.end_time)):
            raise ValueError("Timestamps must be finite numbers.")
        if self.end_time <= self.start_time:
            raise ValueError(
                f"Invalid timestamp interval: end_time ({self.end_time}) must be "
                f"strictly greater than start_time ({self.start_time})."
            )
        return self

    @property
    def duration(self) -> float:
        """Duration of the interval in seconds."""
        return round(self.end_time - self.start_time, 3)


class EventCharacteristics(BaseModel):
    """Normalized list of acoustic and temporal sound descriptors."""

    descriptors: List[str] = Field(
        ...,
        min_length=1,
        description="Acoustic/temporal characteristics such as soft, slow, sharp, echoing.",
    )

    @field_validator("descriptors")
    @classmethod
    def normalize_descriptors(cls, values: List[str]) -> List[str]:
        cleaned: List[str] = []
        seen = set()
        for item in values:
            token = item.strip()
            if token and token.lower() not in seen:
                cleaned.append(token)
                seen.add(token.lower())
        if not cleaned:
            raise ValueError("characteristics must contain at least one non-empty descriptor.")
        return cleaned


class SceneInfo(BaseModel):
    """Overall acoustic scene and duration metadata."""

    scene: str = Field(..., min_length=1, description="High-level scene category, e.g. indoor, outdoor.")
    environment: str = Field(
        ...,
        min_length=1,
        description="Specific physical environment, e.g. wooden room, forest near a river.",
    )
    total_duration: float = Field(..., gt=0.0, description="Total scene duration in seconds.")
    duration_source: TimestampSource = Field(
        default="estimated",
        description="Indicates whether total_duration was user-provided or model-estimated.",
    )


class SoundEvent(BaseModel):
    """Validated representation of a single decomposed Foley sound event."""

    event_id: int = Field(..., ge=1, description="1-based sequential event identifier.")
    sound: str = Field(..., min_length=1, description="Primary sound type (e.g. footsteps, bark, splash).")
    object: Optional[str] = Field(
        default=None,
        description="Object or source producing the sound, if identifiable.",
    )
    material: Optional[str] = Field(
        default=None,
        description="Material of the sound-producing object, if identifiable.",
    )
    surface: Optional[str] = Field(
        default=None,
        description="Surface or medium involved in the interaction, if applicable.",
    )
    action: Optional[str] = Field(
        default=None,
        description="Physical action producing the sound (e.g. slow walking, breaking).",
    )
    characteristics: List[str] = Field(
        ...,
        min_length=1,
        description="Acoustic and temporal descriptors (e.g. ['soft', 'slow', 'repeated']).",
    )
    start_time: float = Field(..., ge=0.0, description="Approximate start timestamp in seconds.")
    end_time: float = Field(..., gt=0.0, description="Approximate end timestamp in seconds.")
    timestamp_source: TimestampSource = Field(
        default="estimated",
        description="Whether this event's timestamps were estimated or user_provided.",
    )
    description: str = Field(..., min_length=1, description="Concise factual description of the event.")
    generation_prompt: str = Field(
        ...,
        min_length=5,
        description="Refined single-event prompt optimized for AudioLDM 2 generation.",
    )

    @field_validator("sound", "description", "generation_prompt")
    @classmethod
    def validate_required_strings(cls, value: str, info) -> str:
        return _clean_required_str(value, info.field_name)

    @field_validator("object", "material", "surface", "action")
    @classmethod
    def normalize_nullable_strings(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_str(value)

    @field_validator("characteristics")
    @classmethod
    def validate_characteristics(cls, value: List[str]) -> List[str]:
        return EventCharacteristics(descriptors=value).descriptors

    @model_validator(mode="after")
    def validate_timestamps(self) -> "SoundEvent":
        TimestampRange(
            start_time=self.start_time,
            end_time=self.end_time,
            source=self.timestamp_source,
        )
        self.start_time = round(float(self.start_time), 3)
        self.end_time = round(float(self.end_time), 3)
        return self

    @property
    def timestamp_range(self) -> TimestampRange:
        """Return a TimestampRange model view of this event's timing."""
        return TimestampRange(
            start_time=self.start_time,
            end_time=self.end_time,
            source=self.timestamp_source,
        )


class ProcessedPromptResult(BaseModel):
    """Complete validated Phase 2 NLU output consumed by Phase 1 audio generation."""

    scene: str = Field(..., min_length=1, description="Broad scene setting (e.g. indoor, outdoor).")
    environment: str = Field(..., min_length=1, description="Specific acoustic environment.")
    total_duration: float = Field(..., gt=0.0, description="Total scene duration in seconds.")
    duration_source: TimestampSource = Field(
        default="estimated",
        description="Whether total_duration was provided by the user or estimated by the LLM.",
    )
    events: List[SoundEvent] = Field(
        ...,
        min_length=1,
        description="Ordered list of decomposed sound events within the scene.",
    )

    @field_validator("scene", "environment")
    @classmethod
    def validate_scene_fields(cls, value: str, info) -> str:
        return _clean_required_str(value, info.field_name)

    @model_validator(mode="after")
    def validate_scene_and_timeline(self) -> "ProcessedPromptResult":
        if not math.isfinite(self.total_duration) or self.total_duration <= 0:
            raise ValueError("total_duration must be a finite positive number.")
        self.total_duration = round(float(self.total_duration), 3)

        prev_start = -1.0
        for expected_id, event in enumerate(self.events, start=1):
            if event.event_id != expected_id:
                raise ValueError(
                    f"Event IDs must be sequential starting at 1; expected {expected_id}, "
                    f"got {event.event_id}."
                )
            if event.end_time > self.total_duration + 1e-6:
                raise ValueError(
                    f"Event {event.event_id} ('{event.sound}') end_time ({event.end_time}s) "
                    f"exceeds total_duration ({self.total_duration}s)."
                )
            if event.end_time > self.total_duration:
                event.end_time = self.total_duration
            if event.start_time < prev_start:
                raise ValueError(
                    f"Event {event.event_id} ('{event.sound}') starts at {event.start_time}s, "
                    f"before previous event start {prev_start}s; preserve sequential order."
                )
            prev_start = event.start_time

        return self

    def to_scene_info(self) -> SceneInfo:
        """Return the SceneInfo view of this response."""
        return SceneInfo(
            scene=self.scene,
            environment=self.environment,
            total_duration=self.total_duration,
            duration_source=self.duration_source,
        )


# --- Provider-friendly structured output schemas (kept flat for broad LLM compatibility) ---


class LLMSoundEventSchema(BaseModel):
    """Structured schema passed to the LLM provider for a single sound event."""

    event_id: int = Field(description="1-based sequential event index.")
    sound: str = Field(description="Core sound category, e.g. footsteps, dog bark, water splash.")
    object: Optional[str] = Field(
        default=None,
        description="Physical object/agent making the sound, or null if unknown.",
    )
    material: Optional[str] = Field(
        default=None,
        description="Material of the object, e.g. leather, glass, metal, or null.",
    )
    surface: Optional[str] = Field(
        default=None,
        description="Contact surface or medium, e.g. wooden floor, metal roof, water, or null.",
    )
    action: Optional[str] = Field(
        default=None,
        description="Physical action happening, e.g. slow walking, shattering, barking.",
    )
    characteristics: List[str] = Field(
        description="2 to 5 concise acoustic/temporal adjectives, e.g. ['soft', 'slow', 'repeated']."
    )
    start_time: float = Field(description="Approximate start timestamp in seconds (>= 0).")
    end_time: float = Field(description="Approximate end timestamp in seconds (> start_time).")
    timestamp_source: Literal["estimated", "user_provided"] = Field(
        description="'user_provided' only if the user explicitly stated timestamps for this event, else 'estimated'."
    )
    description: str = Field(description="Brief factual summary of the sound event.")
    generation_prompt: str = Field(
        description="Concise, isolated AudioLDM 2 prompt preserving material, surface, action, and acoustics."
    )


class LLMExtractionSchema(BaseModel):
    """Top-level structured output schema requested from the LLM."""

    scene: str = Field(description="High-level scene type such as indoor, outdoor, or semi-outdoor.")
    environment: str = Field(description="Specific physical environment described by the user.")
    total_duration: float = Field(
        description="Total scene duration in seconds (must equal requested duration if provided)."
    )
    events: List[LLMSoundEventSchema] = Field(
        description="Ordered sequence of every distinct sound event implied by the user description."
    )
