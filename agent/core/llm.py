from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from dotenv import load_dotenv
import litellm

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT_SECONDS = 30.0
PROJECT_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


class LLMConfigError(ValueError):
    """Raised when LLM environment or parameter configuration is invalid."""


class LLMCallError(RuntimeError):
    """Raised when an LLM API request fails or returns an invalid response."""


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for LiteLLM completion requests."""

    model: str = DEFAULT_MODEL
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = None
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int | None = None
    timeout: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise LLMConfigError("LLM model must be a non-empty string.")
        if (
            not isinstance(self.temperature, (int, float))
            or isinstance(self.temperature, bool)
            or not math.isfinite(self.temperature)
            or not 0.0 <= float(self.temperature) <= 2.0
        ):
            raise LLMConfigError(
                "LLM temperature must be a finite number between 0.0 and 2.0."
            )
        if self.max_tokens is not None and (
            not isinstance(self.max_tokens, int)
            or isinstance(self.max_tokens, bool)
            or self.max_tokens <= 0
        ):
            raise LLMConfigError("LLM max_tokens must be a positive integer.")
        if (
            not isinstance(self.timeout, (int, float))
            or isinstance(self.timeout, bool)
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise LLMConfigError("LLM timeout must be a positive finite number.")


@dataclass(frozen=True)
class NormalizedToolCall:
    """Normalized representation of an LLM tool call."""

    id: str | None
    name: Any
    arguments: Any
    call_type: str = "function"


@dataclass(frozen=True)
class LLMResponse:
    """Normalized representation of a LiteLLM completion response."""

    content: str | None
    tool_calls: tuple[NormalizedToolCall, ...]
    role: str = "assistant"
    model: str | None = None
    usage: dict[str, Any] | None = None
    raw_response: Any = None


def _parse_optional_float(raw: str | None, var_name: str, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise LLMConfigError(f"Invalid {var_name} value '{raw}': expected float.") from exc


def _parse_optional_int(raw: str | None, var_name: str) -> int | None:
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise LLMConfigError(f"Invalid {var_name} value '{raw}': expected integer.") from exc


def _clean_optional_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def load_llm_config(
    *,
    model: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: float | None = None,
    load_env: bool = True,
    dotenv_path: str | os.PathLike[str] | None = None,
) -> LLMConfig:
    """Load LLM configuration from environment variables with optional explicit overrides."""
    if load_env:
        env_file = Path(dotenv_path) if dotenv_path is not None else PROJECT_ENV_PATH
        load_dotenv(dotenv_path=env_file, override=False)

    generic_key = _clean_optional_str(os.getenv("LLM_API_KEY"))
    groq_key = _clean_optional_str(os.getenv("GROQ_API_KEY"))
    openai_key = _clean_optional_str(os.getenv("OPENAI_API_KEY"))

    env_model = _clean_optional_str(os.getenv("LLM_MODEL")) or _clean_optional_str(
        os.getenv("LITELLM_MODEL")
    )
    if model is not None:
        resolved_model = model
    elif env_model is not None:
        resolved_model = env_model
    elif groq_key is not None and openai_key is None and generic_key is None:
        raise LLMConfigError(
            "LLM_MODEL must be configured when GROQ_API_KEY is set "
            "(refusing to fall back to 'gpt-4o-mini')."
        )
    else:
        resolved_model = DEFAULT_MODEL

    if api_key is not None:
        resolved_api_key = api_key
    elif generic_key is not None:
        resolved_api_key = generic_key
    elif resolved_model.strip().lower().startswith("groq/"):
        resolved_api_key = groq_key
    else:
        resolved_api_key = openai_key
    resolved_api_base = (
        api_base
        if api_base is not None
        else (
            _clean_optional_str(os.getenv("LLM_API_BASE"))
            or _clean_optional_str(os.getenv("LITELLM_API_BASE"))
        )
    )
    resolved_temperature = (
        temperature
        if temperature is not None
        else _parse_optional_float(
            os.getenv("LLM_TEMPERATURE"), "LLM_TEMPERATURE", DEFAULT_TEMPERATURE
        )
    )
    resolved_max_tokens = (
        max_tokens
        if max_tokens is not None
        else _parse_optional_int(os.getenv("LLM_MAX_TOKENS"), "LLM_MAX_TOKENS")
    )
    resolved_timeout = (
        timeout
        if timeout is not None
        else _parse_optional_float(
            os.getenv("LLM_TIMEOUT"), "LLM_TIMEOUT", DEFAULT_TIMEOUT_SECONDS
        )
    )

    return LLMConfig(
        model=resolved_model,
        api_key=resolved_api_key,
        api_base=resolved_api_base,
        temperature=resolved_temperature,
        max_tokens=resolved_max_tokens,
        timeout=resolved_timeout,
    )


def _read_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute or mapping key safely from either objects or dicts."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _normalize_tool_call(raw_call: Any) -> NormalizedToolCall:
    call_id = _read_attr_or_key(raw_call, "id")
    call_type = _read_attr_or_key(raw_call, "type", "function") or "function"
    function_obj = _read_attr_or_key(raw_call, "function")
    if function_obj is None:
        raise LLMCallError("Tool call is missing a 'function' payload.")

    name = _read_attr_or_key(function_obj, "name")
    arguments = _read_attr_or_key(function_obj, "arguments")
    return NormalizedToolCall(
        id=str(call_id) if call_id is not None else None,
        name=name,
        arguments=arguments,
        call_type=str(call_type),
    )


def normalize_completion_response(response: Any) -> LLMResponse:
    """Validate and normalize a LiteLLM completion response."""
    if response is None:
        raise LLMCallError("LLM returned an empty (None) response.")

    choices = _read_attr_or_key(response, "choices")
    if not choices or not isinstance(choices, Sequence):
        raise LLMCallError("LLM response contained no choices.")

    first_choice = choices[0]
    message = _read_attr_or_key(first_choice, "message")
    if message is None:
        raise LLMCallError("LLM response choice contained no message.")

    content = _read_attr_or_key(message, "content")
    if content is not None and not isinstance(content, str):
        raise LLMCallError("LLM message content must be a string or None.")

    role = _read_attr_or_key(message, "role", "assistant") or "assistant"
    raw_tool_calls = _read_attr_or_key(message, "tool_calls") or []
    if not isinstance(raw_tool_calls, Sequence) or isinstance(
        raw_tool_calls, (str, bytes)
    ):
        raise LLMCallError("LLM message 'tool_calls' must be a sequence.")

    tool_calls = tuple(_normalize_tool_call(tc) for tc in raw_tool_calls)

    raw_usage = _read_attr_or_key(response, "usage")
    usage: dict[str, Any] | None = None
    if isinstance(raw_usage, Mapping):
        usage = dict(raw_usage)
    elif hasattr(raw_usage, "model_dump"):
        usage = raw_usage.model_dump()

    model_name = _read_attr_or_key(response, "model")
    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        role=str(role),
        model=str(model_name) if model_name is not None else None,
        usage=usage,
        raw_response=response,
    )


def call_llm(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    tool_choice: str | Mapping[str, Any] = "auto",
    config: LLMConfig | None = None,
    completion_fn: Callable[..., Any] | None = None,
) -> LLMResponse:
    """Execute a LiteLLM chat completion call with optional function-calling tools."""
    resolved_config = config if config is not None else load_llm_config()
    request_fn = completion_fn if completion_fn is not None else litellm.completion

    kwargs: dict[str, Any] = {
        "model": resolved_config.model,
        "messages": list(messages),
        "temperature": resolved_config.temperature,
        "timeout": resolved_config.timeout,
    }
    if tools:
        kwargs["tools"] = list(tools)
        kwargs["tool_choice"] = tool_choice
    if resolved_config.api_key is not None:
        kwargs["api_key"] = resolved_config.api_key
    if resolved_config.api_base is not None:
        kwargs["api_base"] = resolved_config.api_base
    if resolved_config.max_tokens is not None:
        kwargs["max_tokens"] = resolved_config.max_tokens

    try:
        raw_response = request_fn(**kwargs)
    except LLMCallError:
        raise
    except Exception as exc:
        raise LLMCallError(f"LLM API call failed: {exc}") from exc

    return normalize_completion_response(raw_response)
