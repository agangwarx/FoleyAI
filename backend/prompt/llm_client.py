"""Configurable LLM client abstraction with dotenv key management and retries."""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Type

import requests
from dotenv import load_dotenv
from pydantic import BaseModel

from .schemas import (
    LLMConnectionError,
    LLMRateLimitError,
    LLMResponseValidationError,
    MissingAPIKeyError,
)


def load_environment_variables() -> None:
    """Load .env files from backend/ and project root without overriding real env vars."""
    backend_dir = Path(__file__).resolve().parents[1]
    project_root = backend_dir.parent
    for env_path in (backend_dir / ".env", project_root / ".env"):
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)


@dataclass(frozen=True)
class LLMConfig:
    """Runtime configuration for selecting and tuning the NLU LLM provider."""

    provider: str = "gemini"
    model: Optional[str] = None
    temperature: float = 0.2
    max_retries: int = 2
    retry_base_delay_s: float = 1.5
    timeout_s: float = 45.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Build configuration from environment variables with safe defaults."""
        load_environment_variables()
        provider = os.getenv("FOLEYAI_LLM_PROVIDER", "gemini").strip().lower() or "gemini"
        model = os.getenv("FOLEYAI_LLM_MODEL", "").strip() or None
        temperature = float(os.getenv("FOLEYAI_LLM_TEMPERATURE", "0.2"))
        max_retries = int(os.getenv("FOLEYAI_LLM_MAX_RETRIES", "2"))
        timeout_s = float(os.getenv("FOLEYAI_LLM_TIMEOUT_S", "45.0"))
        return cls(
            provider=provider,
            model=model,
            temperature=temperature,
            max_retries=max_retries,
            timeout_s=timeout_s,
        )


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences around a JSON payload."""
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _parse_json_dict(raw_text: Optional[str]) -> Dict[str, Any]:
    """Parse raw LLM text into a JSON object, raising LLMResponseValidationError on failure."""
    if not raw_text or not raw_text.strip():
        raise LLMResponseValidationError("LLM returned an empty response.")
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMResponseValidationError(f"LLM returned malformed JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMResponseValidationError(
            f"Expected top-level JSON object from LLM, got {type(parsed).__name__}."
        )
    return parsed


class BaseLLMClient(ABC):
    """Abstract interface for structured JSON scene extraction clients."""

    @abstractmethod
    def extract_scene_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> Dict[str, Any]:
        """Send prompts to the LLM and return a parsed JSON dictionary."""


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini client using the official google-genai SDK with structured output."""

    DEFAULT_MODEL = "gemini-2.5-flash"

    def __init__(self, config: Optional[LLMConfig] = None, api_key: Optional[str] = None) -> None:
        load_environment_variables()
        self.config = config or LLMConfig.from_env()
        resolved_key = (
            api_key
            or os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        )
        if not resolved_key or resolved_key.startswith("your_"):
            raise MissingAPIKeyError(
                "Missing Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your "
                "environment or backend/.env file (see backend/.env.example)."
            )
        self._api_key = resolved_key
        self.model = self.config.model or self.DEFAULT_MODEL

    def extract_scene_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> Dict[str, Any]:
        try:
            from google import genai
            from google.genai import errors as genai_errors
            from google.genai import types
        except ImportError as exc:
            raise LLMConnectionError(
                "google-genai package is not installed. Run: pip install -r backend/requirements.txt"
            ) from exc

        client = genai.Client(api_key=self._api_key)
        gen_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.config.temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        last_error: Optional[Exception] = None
        for attempt in range(self.config.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=gen_config,
                )
                if getattr(response, "parsed", None) is not None and isinstance(
                    response.parsed, BaseModel
                ):
                    return response.parsed.model_dump()
                return _parse_json_dict(getattr(response, "text", None))

            except LLMResponseValidationError:
                raise
            except genai_errors.APIError as exc:
                last_error = exc
                status_code = getattr(exc, "code", None)
                message = str(exc)
                if status_code in (401, 403):
                    raise MissingAPIKeyError(
                        f"Gemini API authentication/authorization failed (status {status_code}): {message}"
                    ) from exc
                if status_code == 429 or "RESOURCE_EXHAUSTED" in message.upper():
                    if attempt < self.config.max_retries:
                        time.sleep(self.config.retry_base_delay_s * (2**attempt))
                        continue
                    raise LLMRateLimitError(f"Gemini API rate limit exceeded: {message}") from exc
                if status_code is not None and status_code >= 500 and attempt < self.config.max_retries:
                    time.sleep(self.config.retry_base_delay_s * (2**attempt))
                    continue
                raise LLMConnectionError(f"Gemini API error: {message}") from exc
            except (ConnectionError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    time.sleep(self.config.retry_base_delay_s * (2**attempt))
                    continue
                raise LLMConnectionError(f"Failed to connect to Gemini API: {exc}") from exc
            except Exception as exc:
                raise LLMConnectionError(f"Unexpected Gemini client error: {exc}") from exc

        raise LLMConnectionError(f"Gemini request failed after retries: {last_error}")


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Configurable OpenAI-compatible Chat Completions JSON client via HTTPS."""

    DEFAULT_MODEL = "gpt-4o-mini"
    DEFAULT_BASE_URL = "https://api.openai.com/v1"

    def __init__(self, config: Optional[LLMConfig] = None, api_key: Optional[str] = None) -> None:
        load_environment_variables()
        self.config = config or LLMConfig.from_env()
        resolved_key = api_key or os.getenv("OPENAI_API_KEY", "").strip()
        if not resolved_key or resolved_key.startswith("your_"):
            raise MissingAPIKeyError(
                "Missing OpenAI API key. Set OPENAI_API_KEY in your environment or backend/.env."
            )
        self._api_key = resolved_key
        self.model = self.config.model or self.DEFAULT_MODEL
        self.base_url = os.getenv("OPENAI_BASE_URL", self.DEFAULT_BASE_URL).rstrip("/")

    def extract_scene_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> Dict[str, Any]:
        schema_hint = json.dumps(response_schema.model_json_schema(), indent=2)
        payload = {
            "model": self.model,
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": f"{system_prompt}\n\nJSON Schema:\n{schema_hint}"},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.base_url}/chat/completions"

        last_error: Optional[Exception] = None
        for attempt in range(self.config.max_retries + 1):
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.config.timeout_s,
                )
                if resp.status_code in (401, 403):
                    raise MissingAPIKeyError(
                        f"OpenAI-compatible API authentication failed (status {resp.status_code})."
                    )
                if resp.status_code == 429:
                    if attempt < self.config.max_retries:
                        time.sleep(self.config.retry_base_delay_s * (2**attempt))
                        continue
                    raise LLMRateLimitError("OpenAI-compatible API rate limit exceeded (HTTP 429).")
                if resp.status_code >= 500:
                    if attempt < self.config.max_retries:
                        time.sleep(self.config.retry_base_delay_s * (2**attempt))
                        continue
                    raise LLMConnectionError(f"Upstream LLM server error (HTTP {resp.status_code}).")
                resp.raise_for_status()

                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                return _parse_json_dict(content)

            except (MissingAPIKeyError, LLMRateLimitError, LLMResponseValidationError):
                raise
            except (requests.RequestException, KeyError, IndexError, TypeError) as exc:
                last_error = exc
                if isinstance(exc, requests.RequestException) and attempt < self.config.max_retries:
                    time.sleep(self.config.retry_base_delay_s * (2**attempt))
                    continue
                if isinstance(exc, (KeyError, IndexError, TypeError)):
                    raise LLMResponseValidationError(
                        f"Unexpected response structure from OpenAI-compatible API: {exc}"
                    ) from exc
                raise LLMConnectionError(f"OpenAI-compatible API connection failed: {exc}") from exc

        raise LLMConnectionError(f"LLM request failed after retries: {last_error}")


def create_llm_client(config: Optional[LLMConfig] = None) -> BaseLLMClient:
    """Instantiate the configured LLM provider client."""
    active_config = config or LLMConfig.from_env()
    provider = active_config.provider.strip().lower()
    if provider == "gemini":
        return GeminiLLMClient(config=active_config)
    if provider == "openai":
        return OpenAICompatibleLLMClient(config=active_config)
    raise ValueError(
        f"Unsupported LLM provider '{active_config.provider}'. Supported providers: 'gemini', 'openai'."
    )
