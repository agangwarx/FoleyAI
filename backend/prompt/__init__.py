"""Natural Language Understanding (Phase 2) package for FoleyAI."""

from .llm_client import (
    BaseLLMClient,
    GroqLLMClient,
    LLMConfig,
    OpenAICompatibleLLMClient,
    create_llm_client,
)
from .prompt_processor import process_prompt, process_prompt_model
from .schemas import (
    EventCharacteristics,
    InputValidationError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMResponseValidationError,
    MissingAPIKeyError,
    ProcessedPromptResult,
    PromptProcessingError,
    SceneInfo,
    SoundEvent,
    TimestampRange,
)

__all__ = [
    "BaseLLMClient",
    "EventCharacteristics",
    "GroqLLMClient",
    "InputValidationError",
    "LLMConfig",
    "LLMConnectionError",
    "LLMRateLimitError",
    "LLMResponseValidationError",
    "MissingAPIKeyError",
    "OpenAICompatibleLLMClient",
    "ProcessedPromptResult",
    "PromptProcessingError",
    "SceneInfo",
    "SoundEvent",
    "TimestampRange",
    "create_llm_client",
    "process_prompt",
    "process_prompt_model",
]
