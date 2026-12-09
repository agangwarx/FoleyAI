"""Configurable LLM client abstraction with Groq as the official Phase 2 provider."""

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

    provider: str = "groq"
    model: Optional[str] = None
    temperature: float = 0.2
    max_retries: int = 2
    retry_base_delay_s: float = 1.5
    timeout_s: float = 45.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Build configuration from environment variables with safe defaults."""
        load_environment_variables()
        provider = os.getenv("FOLEYAI_LLM_PROVIDER", "groq").strip().lower() or "groq"
        model = (
            os.getenv("FOLEYAI_LLM_MODEL", "").strip()
            or os.getenv("GROQ_MODEL", "").strip()
            or None
        )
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
    if not isinstance(raw_text, str) or not raw_text.strip():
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


def _sanitize_api_key(raw_key: Optional[str]) -> str:
    """Trim whitespace and accidental surrounding quotes (e.g. from Colab %env)."""
    if not raw_key:
        return ""
    return raw_key.strip().strip('"').strip("'").strip()


def _read_colab_secret(secret_name: str) -> str:
    """Read a secret from Google Colab Secrets if running inside Colab."""
    try:
        from google.colab import userdata  # type: ignore

        return _sanitize_api_key(userdata.get(secret_name))
    except Exception:
        return ""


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


class GroqLLMClient(BaseLLMClient):
    """Official Phase 2 LLM client using the Groq Python SDK directly."""

    DEFAULT_MODEL = "llama-3.3-70b-versatile"

    def __init__(self, config: Optional[LLMConfig] = None, api_key: Optional[str] = None) -> None:
        load_environment_variables()
        self.config = config or LLMConfig.from_env()
        resolved_key = (
            _sanitize_api_key(api_key)
            or _sanitize_api_key(os.getenv("GROQ_API_KEY"))
            or _read_colab_secret("GROQ_API_KEY")
        )
        if not resolved_key or resolved_key.startswith("your_"):
            raise MissingAPIKeyError(
                "Missing Groq API key. Set GROQ_API_KEY in your environment, "
                "Google Colab Secrets, or backend/.env file (see backend/.env.example)."
            )
        self._api_key = resolved_key
        self.model = self.config.model or self.DEFAULT_MODEL

    @staticmethod
    def _extract_content_from_response(response: Any) -> str:
        """Validate Groq chat completion structure and return the message content string."""
        if response is None:
            raise LLMResponseValidationError("Groq API returned a null response object.")
        choices = getattr(response, "choices", None)
        if not choices or not isinstance(choices, (list, tuple)):
            raise LLMResponseValidationError("Groq API response contained no completion choices.")

        first_choice = choices[0]
        finish_reason = getattr(first_choice, "finish_reason", None)
        if finish_reason == "length":
            raise LLMResponseValidationError(
                "Groq response was truncated before completing JSON output (finish_reason='length')."
            )

        message = getattr(first_choice, "message", None)
        if message is None:
            raise LLMResponseValidationError("Groq completion choice did not include a message object.")

        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseValidationError("Groq completion message contained empty content.")
        return content

    def extract_scene_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[BaseModel],
    ) -> Dict[str, Any]:
        try:
            from groq import (
                APIConnectionError,
                APIError,
                APIStatusError,
                APITimeoutError,
                AuthenticationError,
                BadRequestError,
                Groq,
                RateLimitError,
            )
        except ImportError as exc:
            raise LLMConnectionError(
                "groq package is not installed. Run: pip install -r backend/requirements.txt"
            ) from exc

        client = Groq(
            api_key=self._api_key,
            timeout=self.config.timeout_s,
            max_retries=0,
        )
        schema_hint = json.dumps(response_schema.model_json_schema(), indent=2)
        messages = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "Return a single valid JSON object matching this JSON Schema:\n"
                    f"{schema_hint}"
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        last_error: Optional[Exception] = None
        for attempt in range(self.config.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.config.temperature,
                    response_format={"type": "json_object"},
                )
                content = self._extract_content_from_response(response)
                return _parse_json_dict(content)

            except LLMResponseValidationError:
                raise
            except AuthenticationError as exc:
                raise MissingAPIKeyError(
                    f"Groq API authentication failed: {exc}. Verify GROQ_API_KEY is valid."
                ) from exc
            except RateLimitError as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    time.sleep(self.config.retry_base_delay_s * (2**attempt))
                    continue
                raise LLMRateLimitError(f"Groq API rate limit exceeded: {exc}") from exc
            except BadRequestError as exc:
                raise LLMConnectionError(
                    f"Groq API rejected request (check model '{self.model}' or parameters): {exc}"
                ) from exc
            except APIStatusError as exc:
                last_error = exc
                status_code = getattr(exc, "status_code", None)
                if status_code in (401, 403):
                    raise MissingAPIKeyError(
                        f"Groq API authorization failed (status {status_code}): {exc}"
                    ) from exc
                if status_code == 429:
                    if attempt < self.config.max_retries:
                        time.sleep(self.config.retry_base_delay_s * (2**attempt))
                        continue
                    raise LLMRateLimitError(f"Groq API rate limit exceeded: {exc}") from exc
                if status_code is not None and status_code >= 500 and attempt < self.config.max_retries:
                    time.sleep(self.config.retry_base_delay_s * (2**attempt))
                    continue
                raise LLMConnectionError(f"Groq API status error ({status_code}): {exc}") from exc
            except (APIConnectionError, APITimeoutError, ConnectionError, TimeoutError, OSError) as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    time.sleep(self.config.retry_base_delay_s * (2**attempt))
                    continue
                raise LLMConnectionError(f"Failed to connect to Groq API: {exc}") from exc
            except APIError as exc:
                raise LLMConnectionError(f"Groq API error: {exc}") from exc
            except Exception as exc:
                raise LLMConnectionError(f"Unexpected Groq client error: {exc}") from exc

        raise LLMConnectionError(f"Groq request failed after retries: {last_error}")


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Configurable OpenAI-compatible Chat Completions JSON client via HTTPS."""

    DEFAULT_MODEL = "gpt-4o-mini"
    DEFAULT_BASE_URL = "https://api.openai.com/v1"

    def __init__(self, config: Optional[LLMConfig] = None, api_key: Optional[str] = None) -> None:
        load_environment_variables()
        self.config = config or LLMConfig.from_env()
        resolved_key = (
            _sanitize_api_key(api_key)
            or _sanitize_api_key(os.getenv("OPENAI_API_KEY"))
            or _read_colab_secret("OPENAI_API_KEY")
        )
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
                choices = data.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise LLMResponseValidationError("LLM API returned no completion choices.")
                content = choices[0]["message"]["content"]
                return _parse_json_dict(content)

            except (MissingAPIKeyError, LLMRateLimitError, LLMResponseValidationError):
                raise
            except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
                last_error = exc
                if isinstance(exc, requests.RequestException) and attempt < self.config.max_retries:
                    time.sleep(self.config.retry_base_delay_s * (2**attempt))
                    continue
                if isinstance(exc, (KeyError, IndexError, TypeError, ValueError)):
                    raise LLMResponseValidationError(
                        f"Unexpected response structure from OpenAI-compatible API: {exc}"
                    ) from exc
                raise LLMConnectionError(f"OpenAI-compatible API connection failed: {exc}") from exc

        raise LLMConnectionError(f"LLM request failed after retries: {last_error}")


def create_llm_client(config: Optional[LLMConfig] = None) -> BaseLLMClient:
    """Instantiate the configured LLM provider client."""
    active_config = config or LLMConfig.from_env()
    provider = active_config.provider.strip().lower()
    if provider == "groq":
        return GroqLLMClient(config=active_config)
    if provider == "openai":
        return OpenAICompatibleLLMClient(config=active_config)
    raise ValueError(
        f"Unsupported LLM provider '{active_config.provider}'. Supported providers: 'groq', 'openai'."
    )
