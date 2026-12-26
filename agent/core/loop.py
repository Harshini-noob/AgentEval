from dataclasses import dataclass
import inspect
import json
import os
from typing import Any, Callable, Mapping, Sequence

from agent.core.llm import (
    LLMCallError,
    LLMConfig,
    LLMConfigError,
    NormalizedToolCall,
    call_llm,
    load_llm_config,
)
from agent.tools import (
    calculate_refund,
    check_return_eligibility,
    create_return,
    get_customer,
    get_order,
    get_payment,
)

DEFAULT_MAX_STEPS = 8

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, policy-compliant customer-support agent. "
    "Use the provided database tools to look up customers, orders, payments, "
    "check return eligibility (30-day return window), calculate refunds, and "
    "create return requests. Never fabricate database facts or refund amounts, "
    "and always report policy or validation errors clearly based on tool outputs."
)


@dataclass(frozen=True)
class ToolDefinition:
    """Definition pairing a tool callable with its OpenAI/LiteLLM JSON schema."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert this definition to an OpenAI/LiteLLM tool schema dict."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


TOOL_DEFINITIONS: tuple[ToolDefinition, ...] = (
    ToolDefinition(
        name="get_customer",
        description="Retrieve customer profile details by customer ID.",
        parameters={
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Unique customer identifier (e.g., 'CUST001').",
                }
            },
            "required": ["customer_id"],
            "additionalProperties": False,
        },
        handler=get_customer,
    ),
    ToolDefinition(
        name="get_order",
        description="Retrieve order details including status, total amount in paise, and delivery date.",
        parameters={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Unique order identifier (e.g., 'ORD1001').",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
        handler=get_order,
    ),
    ToolDefinition(
        name="get_payment",
        description="Retrieve payment details and remaining refundable amount for an order.",
        parameters={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Unique order identifier (e.g., 'ORD1001').",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
        handler=get_payment,
    ),
    ToolDefinition(
        name="check_return_eligibility",
        description=(
            "Check whether an order is eligible for return under the 30-day return "
            "policy, payment balance, and existing return rules."
        ),
        parameters={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Unique order identifier (e.g., 'ORD1001').",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
        handler=check_return_eligibility,
    ),
    ToolDefinition(
        name="calculate_refund",
        description=(
            "Validate order and payment records and calculate the eligible refund "
            "amount in paise without exceeding the remaining refundable balance."
        ),
        parameters={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Unique order identifier (e.g., 'ORD1001').",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
        handler=calculate_refund,
    ),
    ToolDefinition(
        name="create_return",
        description="Create a return request for an eligible order with a customer-supplied reason.",
        parameters={
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Unique order identifier (e.g., 'ORD1001').",
                },
                "reason": {
                    "type": "string",
                    "description": "Reason for returning the order.",
                },
            },
            "required": ["order_id", "reason"],
            "additionalProperties": False,
        },
        handler=create_return,
    ),
)

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    tool.name: tool.handler for tool in TOOL_DEFINITIONS
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    tool.to_openai_schema() for tool in TOOL_DEFINITIONS
]


def resolve_max_steps(max_steps: int | None = None) -> int:
    """Resolve and validate the maximum number of agent loop steps."""
    if max_steps is None:
        raw_env = os.getenv("AGENT_MAX_STEPS")
        if raw_env is None or not raw_env.strip():
            return DEFAULT_MAX_STEPS
        try:
            resolved = int(raw_env.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid AGENT_MAX_STEPS value '{raw_env}': expected integer."
            ) from exc
    else:
        resolved = max_steps

    if not isinstance(resolved, int) or isinstance(resolved, bool) or resolved <= 0:
        raise ValueError("max_steps must be a positive integer.")
    return resolved


def _parse_tool_arguments(
    tool_name: str,
    raw_arguments: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse raw LLM tool arguments into a dictionary."""
    if raw_arguments is None:
        return {}, None
    if isinstance(raw_arguments, Mapping):
        return dict(raw_arguments), None
    if not isinstance(raw_arguments, str):
        return None, (
            f"Invalid arguments for tool '{tool_name}': "
            "expected JSON object string or mapping."
        )

    stripped = raw_arguments.strip()
    if not stripped:
        return {}, None

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, f"Malformed JSON arguments for tool '{tool_name}': {exc.msg}."

    if not isinstance(parsed, dict):
        return None, (
            f"Invalid arguments for tool '{tool_name}': expected a JSON object."
        )
    return parsed, None


def _validate_call_parameters(
    tool_name: str,
    handler: Callable[..., Any],
    arguments: dict[str, Any],
) -> str | None:
    """Validate parsed arguments against the target tool signature."""
    sig = inspect.signature(handler)
    required_params = [
        param_name
        for param_name, param in sig.parameters.items()
        if param.default is inspect.Parameter.empty
        and param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]
    accepts_var_kw = any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )
    allowed_params = set(sig.parameters)

    missing = [name for name in required_params if name not in arguments]
    if missing:
        return (
            f"Missing required argument(s) for tool '{tool_name}': "
            f"{', '.join(missing)}."
        )

    if not accepts_var_kw:
        unexpected = sorted(key for key in arguments if key not in allowed_params)
        if unexpected:
            return (
                f"Unexpected argument(s) for tool '{tool_name}': "
                f"{', '.join(unexpected)}."
            )
    return None


def dispatch_tool_call(
    tool_name: Any,
    raw_arguments: Any = None,
    *,
    registry: Mapping[str, Callable[..., dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Validate and execute a single tool call via the central dispatcher.

    Returns a tuple of (tool_result_dict, parsed_arguments_or_none).
    """
    active_registry = registry if registry is not None else TOOL_REGISTRY

    if not isinstance(tool_name, str) or not tool_name.strip():
        msg = "Invalid tool name: tool name must be a non-empty string."
        return {"success": False, "message": msg, "error": msg}, None

    normalized_name = tool_name.strip()
    handler = active_registry.get(normalized_name)
    if handler is None:
        available = ", ".join(sorted(active_registry))
        msg = f"Unknown tool '{normalized_name}'. Available tools: {available}."
        return {"success": False, "message": msg, "error": msg}, None

    parsed_args, parse_err = _parse_tool_arguments(normalized_name, raw_arguments)
    if parse_err is not None or parsed_args is None:
        msg = parse_err or f"Malformed arguments for tool '{normalized_name}'."
        return {"success": False, "message": msg, "error": msg}, None

    param_err = _validate_call_parameters(normalized_name, handler, parsed_args)
    if param_err is not None:
        return {"success": False, "message": param_err, "error": param_err}, parsed_args

    try:
        result = handler(**parsed_args)
    except Exception as exc:
        msg = f"Tool '{normalized_name}' execution failed: {exc}"
        return {"success": False, "message": msg, "error": msg}, parsed_args

    if not isinstance(result, dict):
        return {
            "success": True,
            "message": f"Tool '{normalized_name}' executed.",
            "error": None,
            "result": result,
        }, parsed_args

    return result, parsed_args


def _serialize_arguments_for_history(raw_arguments: Any) -> str:
    if raw_arguments is None:
        return "{}"
    if isinstance(raw_arguments, str):
        return raw_arguments
    try:
        return json.dumps(raw_arguments)
    except TypeError:
        return str(raw_arguments)


def _format_assistant_tool_calls(
    step: int,
    tool_calls: Sequence[NormalizedToolCall],
) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls, start=1):
        call_id = tc.id or f"call_{step}_{idx}"
        name = tc.name if isinstance(tc.name, str) else str(tc.name or "")
        formatted.append(
            {
                "id": call_id,
                "type": tc.call_type or "function",
                "function": {
                    "name": name,
                    "arguments": _serialize_arguments_for_history(tc.arguments),
                },
            }
        )
    return formatted


def _initialize_messages(
    user_message: str,
    *,
    history: Sequence[Mapping[str, Any]] | None,
    system_prompt: str,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if history:
        copied_history = [dict(msg) for msg in history]
        has_system = any(msg.get("role") == "system" for msg in copied_history)
        if not has_system:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(copied_history)
    else:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({"role": "user", "content": user_message})
    return messages


def _build_run_result(
    *,
    success: bool,
    status: str,
    final_answer: str | None,
    error: str | None,
    steps_taken: int,
    max_steps: int,
    messages: list[dict[str, Any]],
    trace: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "success": success,
        "status": status,
        "final_answer": final_answer,
        "error": error,
        "steps_taken": steps_taken,
        "max_steps": max_steps,
        "messages": messages,
        "trace": trace,
    }


def run_agent(
    user_message: str,
    *,
    history: Sequence[Mapping[str, Any]] | None = None,
    max_steps: int | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    llm_config: LLMConfig | None = None,
    completion_fn: Callable[..., Any] | None = None,
    tool_registry: Mapping[str, Callable[..., dict[str, Any]]] | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the LiteLLM function-calling customer-support agent loop."""
    initial_messages = [dict(m) for m in history] if history else []

    if not isinstance(user_message, str) or not user_message.strip():
        return _build_run_result(
            success=False,
            status="error",
            final_answer=None,
            error="Invalid user_message: must be a non-empty string.",
            steps_taken=0,
            max_steps=max_steps if isinstance(max_steps, int) else DEFAULT_MAX_STEPS,
            messages=initial_messages,
            trace=[],
        )

    try:
        effective_max_steps = resolve_max_steps(max_steps)
        resolved_config = (
            llm_config if llm_config is not None else load_llm_config()
        )
    except (ValueError, LLMConfigError) as exc:
        return _build_run_result(
            success=False,
            status="error",
            final_answer=None,
            error=str(exc),
            steps_taken=0,
            max_steps=max_steps if isinstance(max_steps, int) else DEFAULT_MAX_STEPS,
            messages=initial_messages,
            trace=[],
        )

    messages = _initialize_messages(
        user_message.strip(),
        history=history,
        system_prompt=system_prompt,
    )
    active_tools = list(tools) if tools is not None else TOOL_SCHEMAS
    trace: list[dict[str, Any]] = []

    for step in range(1, effective_max_steps + 1):
        try:
            response = call_llm(
                messages,
                tools=active_tools,
                config=resolved_config,
                completion_fn=completion_fn,
            )
        except LLMCallError as exc:
            error_msg = str(exc)
            trace.append(
                {
                    "step": step,
                    "type": "api_error",
                    "error": error_msg,
                }
            )
            return _build_run_result(
                success=False,
                status="error",
                final_answer=None,
                error=error_msg,
                steps_taken=step,
                max_steps=effective_max_steps,
                messages=messages,
                trace=trace,
            )

        if response.tool_calls:
            formatted_calls = _format_assistant_tool_calls(step, response.tool_calls)
            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": formatted_calls,
                }
            )

            step_tool_records: list[dict[str, Any]] = []
            for raw_tc, formatted_tc in zip(response.tool_calls, formatted_calls):
                call_id = formatted_tc["id"]
                tool_name = raw_tc.name
                tool_result, parsed_args = dispatch_tool_call(
                    tool_name,
                    raw_tc.arguments,
                    registry=tool_registry,
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": formatted_tc["function"]["name"],
                        "content": json.dumps(tool_result, default=str),
                    }
                )
                step_tool_records.append(
                    {
                        "tool_call_id": call_id,
                        "tool_name": tool_name,
                        "raw_arguments": raw_tc.arguments,
                        "parsed_arguments": parsed_args,
                        "result": tool_result,
                        "success": bool(tool_result.get("success", False)),
                    }
                )

            trace.append(
                {
                    "step": step,
                    "type": "tool_calls",
                    "assistant_content": response.content,
                    "model": response.model,
                    "usage": response.usage,
                    "tool_calls": step_tool_records,
                }
            )
            continue

        final_text = response.content.strip() if response.content is not None else ""
        if not final_text:
            error_msg = "LLM returned an empty response with no content or tool calls."
            trace.append(
                {
                    "step": step,
                    "type": "api_error",
                    "error": error_msg,
                }
            )
            return _build_run_result(
                success=False,
                status="error",
                final_answer=None,
                error=error_msg,
                steps_taken=step,
                max_steps=effective_max_steps,
                messages=messages,
                trace=trace,
            )

        messages.append(
            {
                "role": "assistant",
                "content": response.content,
            }
        )
        trace.append(
            {
                "step": step,
                "type": "final_answer",
                "assistant_content": response.content,
                "model": response.model,
                "usage": response.usage,
                "tool_calls": [],
            }
        )
        return _build_run_result(
            success=True,
            status="completed",
            final_answer=response.content,
            error=None,
            steps_taken=step,
            max_steps=effective_max_steps,
            messages=messages,
            trace=trace,
        )

    max_step_error = (
        f"Agent reached maximum step limit ({effective_max_steps}) "
        "without producing a final answer."
    )
    return _build_run_result(
        success=False,
        status="max_steps_exceeded",
        final_answer=None,
        error=max_step_error,
        steps_taken=effective_max_steps,
        max_steps=effective_max_steps,
        messages=messages,
        trace=trace,
    )
