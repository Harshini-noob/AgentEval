import argparse
import json
import sys
from typing import Any, Sequence

import litellm

from agent.core.llm import LLMConfigError, load_llm_config
from agent.core.loop import run_agent

# Keep CLI output clean when LiteLLM reports provider errors.
litellm.suppress_debug_info = True

_AUTH_ERROR_MARKERS = (
    "missing credentials",
    "api_key",
    "api key",
    "authentication",
    "openai_api_key",
    "gemini_api_key",
    "anthropic_api_key",
    "unauthorized",
    "401",
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the customer-support agent."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.run_agent",
        description="Run the customer-support agent on a terminal query.",
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Customer-support query text (wrap in quotes or pass multiple words).",
    )
    parser.add_argument(
        "-q",
        "--query",
        dest="query_flag",
        default=None,
        help="Customer-support query text (alternative to positional argument).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum number of agent steps (default: AGENT_MAX_STEPS or 8).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LiteLLM model identifier (overrides LLM_MODEL).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the raw JSON result instead of formatted output.",
    )
    return parser


def _resolve_query(args: argparse.Namespace) -> tuple[str | None, str | None]:
    """Resolve the query from positional args, --query, piped stdin, or interactive prompt."""
    positional = " ".join(args.query).strip() if args.query else ""
    flagged = args.query_flag.strip() if isinstance(args.query_flag, str) else ""

    if positional and args.query_flag is not None:
        return None, "Provide the query either positionally or with --query, not both."

    if positional:
        return positional, None
    if args.query_flag is not None:
        if not flagged:
            return None, "Customer query cannot be empty."
        return flagged, None

    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if not piped:
            return None, "No customer query provided on standard input."
        return piped, None

    try:
        entered = input("Customer query: ").strip()
    except (EOFError, KeyboardInterrupt):
        return None, "Input cancelled before a query was entered."

    if not entered:
        return None, "Customer query cannot be empty."
    return entered, None


def _looks_like_missing_api_config(error_message: str) -> bool:
    lowered = error_message.lower()
    return any(marker in lowered for marker in _AUTH_ERROR_MARKERS)


def _missing_keys_hint(model_name: str | None) -> str | None:
    try:
        cfg = load_llm_config(model=model_name)
    except LLMConfigError:
        return None
    if cfg.api_key:
        return None
    try:
        validation = litellm.validate_environment(model=cfg.model)
    except Exception:
        return None
    missing = validation.get("missing_keys") or []
    if missing:
        return (
            f"Missing API configuration for model '{cfg.model}': "
            f"set {', '.join(missing)} (or LLM_API_KEY) in your environment or .env file "
            "(see .env.example)."
        )
    return (
        f"Missing or invalid API credentials for model '{cfg.model}'. "
        "Set your provider API key (or LLM_API_KEY) in your environment or .env file "
        "(see .env.example)."
    )


def _format_arguments(raw_arguments: Any, parsed_arguments: Any) -> str:
    if parsed_arguments is not None:
        return json.dumps(parsed_arguments, default=str)
    if raw_arguments is None:
        return "{}"
    if isinstance(raw_arguments, str):
        return raw_arguments
    return json.dumps(raw_arguments, default=str)


def format_agent_output(
    result: dict[str, Any],
    *,
    model_name: str | None = None,
) -> str:
    """Format execution steps, tool calls/results, final answer, and errors."""
    lines: list[str] = []
    steps_taken = result.get("steps_taken", 0)
    max_steps = result.get("max_steps", 8)
    trace = result.get("trace") or []

    lines.append(f"=== Execution Steps ({steps_taken}/{max_steps}) ===")
    if not trace:
        lines.append("No execution steps recorded.")
    else:
        for entry in trace:
            step_num = entry.get("step", "?")
            entry_type = entry.get("type", "unknown")
            if entry_type == "tool_calls":
                lines.append(f"Step {step_num}: Tool Calls")
                for tc in entry.get("tool_calls", []):
                    tool_name = tc.get("tool_name")
                    status_label = "OK" if tc.get("success") else "FAILED"
                    args_str = _format_arguments(
                        tc.get("raw_arguments"),
                        tc.get("parsed_arguments"),
                    )
                    lines.append(f"  - Tool: {tool_name} [{status_label}]")
                    lines.append(f"    Arguments: {args_str}")
                    result_json = json.dumps(
                        tc.get("result", {}),
                        indent=2,
                        default=str,
                    )
                    indented_result = "\n".join(
                        f"      {line}" for line in result_json.splitlines()
                    )
                    lines.append("    Result:")
                    lines.append(indented_result)
            elif entry_type == "final_answer":
                lines.append(f"Step {step_num}: Final Answer")
            elif entry_type == "api_error":
                lines.append(f"Step {step_num}: API Error")
                lines.append(f"  Error: {entry.get('error')}")
            else:
                lines.append(f"Step {step_num}: {entry_type}")

    lines.append("")
    if result.get("success"):
        lines.append("=== Final Answer ===")
        lines.append(str(result.get("final_answer") or ""))
    else:
        error_msg = str(result.get("error") or "Unknown error.")
        lines.append("=== Error ===")
        lines.append(f"Status: {result.get('status', 'error')}")
        if _looks_like_missing_api_config(error_msg):
            hint = _missing_keys_hint(model_name)
            if hint:
                lines.append(hint)
        lines.append(f"Details: {error_msg}")
        if result.get("final_answer"):
            lines.append("")
            lines.append("=== Partial Answer ===")
            lines.append(str(result["final_answer"]))

    return "\n".join(lines)


def _safe_print(text: str, *, file: Any = None) -> None:
    """Print text safely even when the console encoding lacks full Unicode support."""
    target = sys.stdout if file is None else file
    try:
        print(text, file=target)
    except UnicodeEncodeError:
        encoding = getattr(target, "encoding", None) or "utf-8"
        safe_text = text.encode(encoding, errors="replace").decode(encoding)
        print(safe_text, file=target)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for executing the customer-support agent."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    query, query_err = _resolve_query(args)
    if query_err is not None or query is None:
        _safe_print(f"Error: {query_err}", file=sys.stderr)
        return 1

    llm_config = None
    if args.model is not None:
        try:
            llm_config = load_llm_config(model=args.model)
        except LLMConfigError as exc:
            _safe_print(f"Configuration error: {exc}", file=sys.stderr)
            return 1

    run_kwargs: dict[str, Any] = {}
    if args.max_steps is not None:
        run_kwargs["max_steps"] = args.max_steps
    if llm_config is not None:
        run_kwargs["llm_config"] = llm_config

    result = run_agent(query, **run_kwargs)

    if args.json:
        _safe_print(json.dumps(result, indent=2, default=str))
    else:
        _safe_print(format_agent_output(result, model_name=args.model))

    return 0 if result.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
