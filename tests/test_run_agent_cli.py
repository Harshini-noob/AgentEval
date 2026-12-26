import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from scripts import run_agent as cli


def _mock_llm_response(
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> SimpleNamespace:
    normalized_calls = None
    if tool_calls is not None:
        normalized_calls = [
            SimpleNamespace(
                id=tc.get("id"),
                type="function",
                function=SimpleNamespace(
                    name=tc["name"],
                    arguments=tc.get("arguments"),
                ),
            )
            for tc in tool_calls
        ]
    return SimpleNamespace(
        model="gpt-4o-mini",
        usage={"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant",
                    content=content,
                    tool_calls=normalized_calls,
                )
            )
        ],
    )


def test_cli_displays_steps_tools_results_and_final_answer(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    responses = iter(
        [
            _mock_llm_response(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "check_return_eligibility",
                        "arguments": '{"order_id": "ORD1001"}',
                    },
                    {
                        "id": "call_2",
                        "name": "calculate_refund",
                        "arguments": '{"order_id": "ORD1001"}',
                    },
                ]
            ),
            _mock_llm_response(
                content="Order ORD1001 is eligible for return with a 500000 paise refund."
            ),
        ]
    )
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: next(responses))

    exit_code = cli.main(["Can I return order ORD1001?"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Execution Steps (2/8)" in captured.out
    assert "Step 1: Tool Calls" in captured.out
    assert "check_return_eligibility [OK]" in captured.out
    assert "calculate_refund [OK]" in captured.out
    assert '"eligible": true' in captured.out
    assert '"refund_amount_paise": 500000' in captured.out
    assert "Step 2: Final Answer" in captured.out
    assert "Final Answer" in captured.out
    assert "Order ORD1001 is eligible for return with a 500000 paise refund." in captured.out


def test_cli_supports_query_flag_max_steps_model_and_json(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen_calls: list[dict[str, Any]] = []

    def fake_run_agent(query: str, **kwargs: Any) -> dict[str, Any]:
        seen_calls.append({"query": query, **kwargs})
        return {
            "success": True,
            "status": "completed",
            "final_answer": "All good.",
            "error": None,
            "steps_taken": 1,
            "max_steps": kwargs.get("max_steps", 8),
            "messages": [],
            "trace": [{"step": 1, "type": "final_answer", "tool_calls": []}],
        }

    monkeypatch.setattr(cli, "run_agent", fake_run_agent)

    exit_code = cli.main(
        ["--query", "Check ORD1004", "--max-steps", "4", "--model", "custom-model", "--json"]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert len(seen_calls) == 1
    assert seen_calls[0]["query"] == "Check ORD1004"
    assert seen_calls[0]["max_steps"] == 4
    assert seen_calls[0]["llm_config"].model == "custom-model"

    payload = json.loads(captured.out)
    assert payload["success"] is True
    assert payload["final_answer"] == "All good."


def test_cli_unquoted_multi_word_query(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli,
        "run_agent",
        lambda query, **kwargs: {
            "success": True,
            "status": "completed",
            "final_answer": f"Handled: {query}",
            "error": None,
            "steps_taken": 1,
            "max_steps": 8,
            "messages": [],
            "trace": [{"step": 1, "type": "final_answer", "tool_calls": []}],
        },
    )

    exit_code = cli.main(["Check", "order", "ORD1001"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Handled: Check order ORD1001" in captured.out


def test_cli_reads_piped_stdin_and_interactive_input(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli,
        "run_agent",
        lambda query, **kwargs: {
            "success": True,
            "status": "completed",
            "final_answer": f"Echo: {query}",
            "error": None,
            "steps_taken": 1,
            "max_steps": 8,
            "messages": [],
            "trace": [{"step": 1, "type": "final_answer", "tool_calls": []}],
        },
    )

    fake_stdin = io.StringIO("Status of ORD1003\n")
    monkeypatch.setattr(fake_stdin, "isatty", lambda: False)
    monkeypatch.setattr(cli.sys, "stdin", fake_stdin)

    assert cli.main([]) == 0
    assert "Echo: Status of ORD1003" in capsys.readouterr().out

    tty_stdin = io.StringIO("")
    monkeypatch.setattr(tty_stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.sys, "stdin", tty_stdin)
    monkeypatch.setattr("builtins.input", lambda prompt: "Who is CUST001?")

    assert cli.main([]) == 0
    assert "Echo: Who is CUST001?" in capsys.readouterr().out


def test_cli_rejects_empty_conflicting_and_cancelled_input(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["--query", "   "]) == 1
    assert "cannot be empty" in capsys.readouterr().err.lower()

    assert cli.main(["hello", "--query", "world"]) == 1
    assert "not both" in capsys.readouterr().err.lower()

    tty_stdin = io.StringIO("")
    monkeypatch.setattr(tty_stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.sys, "stdin", tty_stdin)
    monkeypatch.setattr("builtins.input", lambda prompt: (_ for _ in ()).throw(EOFError()))

    assert cli.main([]) == 1
    assert "cancelled" in capsys.readouterr().err.lower()


def test_cli_handles_missing_api_configuration_gracefully(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LITELLM_MODEL", raising=False)

    exit_code = cli.main(["Check order ORD1001"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Missing API configuration" in captured.out
    assert "OPENAI_API_KEY" in captured.out
    assert "Error" in captured.out


def test_cli_handles_invalid_model_and_api_errors_gracefully(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["--model", "   ", "Check ORD1001"]) == 1
    assert "configuration error" in capsys.readouterr().err.lower()

    call_count = 0

    def flaky_completion(**kwargs: Any) -> SimpleNamespace:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _mock_llm_response(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "get_order",
                        "arguments": '{"order_id": "ORD1001"}',
                    }
                ]
            )
        raise TimeoutError("Provider timeout")

    monkeypatch.setattr(litellm, "completion", flaky_completion)

    exit_code = cli.main(["Check order ORD1001"])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Step 1: Tool Calls" in captured.out
    assert "get_order [OK]" in captured.out
    assert "Step 2: API Error" in captured.out
    assert "Provider timeout" in captured.out
    assert "=== Error ===" in captured.out
