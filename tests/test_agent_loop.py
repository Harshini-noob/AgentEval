import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from agent import tools as agent_tools
from agent.core import llm as llm_module
from agent.core.llm import (
    DEFAULT_MODEL,
    LLMCallError,
    LLMConfig,
    LLMConfigError,
    call_llm,
    load_llm_config,
)
from agent.core.loop import (
    DEFAULT_MAX_STEPS,
    TOOL_REGISTRY,
    TOOL_SCHEMAS,
    dispatch_tool_call,
    run_agent,
)


def _mock_llm_response(
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    *,
    model: str = "gpt-4o-mini",
) -> SimpleNamespace:
    """Create a LiteLLM ModelResponse-compatible stub without network calls."""
    normalized_calls = None
    if tool_calls is not None:
        normalized_calls = [
            SimpleNamespace(
                id=tc.get("id"),
                type=tc.get("type", "function"),
                function=SimpleNamespace(
                    name=tc["name"],
                    arguments=tc.get("arguments"),
                ),
            )
            for tc in tool_calls
        ]
    return SimpleNamespace(
        model=model,
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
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


def test_all_six_tools_registered_with_valid_schemas() -> None:
    expected_names = set(agent_tools.__all__)
    assert expected_names == {
        "get_customer",
        "get_order",
        "get_payment",
        "check_return_eligibility",
        "calculate_refund",
        "create_return",
    }
    assert set(TOOL_REGISTRY) == expected_names
    assert len(TOOL_SCHEMAS) == 6

    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        fn_meta = schema["function"]
        name = fn_meta["name"]
        assert fn_meta["description"]
        params = fn_meta["parameters"]
        assert params["type"] == "object"
        assert params["additionalProperties"] is False

        sig_params = list(inspect.signature(TOOL_REGISTRY[name]).parameters)
        assert list(params["properties"]) == sig_params
        assert params["required"] == sig_params


def test_load_llm_config_from_env_and_never_hardcodes_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LITELLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_BASE", raising=False)
    monkeypatch.delenv("LLM_TEMPERATURE", raising=False)
    monkeypatch.delenv("LLM_MAX_TOKENS", raising=False)
    monkeypatch.delenv("LLM_TIMEOUT", raising=False)

    default_cfg = load_llm_config(load_env=False)
    assert default_cfg.model == DEFAULT_MODEL
    assert default_cfg.api_key is None
    assert default_cfg.temperature == 0.0

    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4.1-mini")
    monkeypatch.setenv("LLM_API_KEY", "test-env-key")
    monkeypatch.setenv("LLM_API_BASE", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.2")
    monkeypatch.setenv("LLM_MAX_TOKENS", "512")
    monkeypatch.setenv("LLM_TIMEOUT", "15")

    env_cfg = load_llm_config(load_env=False)
    assert env_cfg.model == "openai/gpt-4.1-mini"
    assert env_cfg.api_key == "test-env-key"
    assert env_cfg.api_base == "https://example.invalid/v1"
    assert env_cfg.temperature == 0.2
    assert env_cfg.max_tokens == 512
    assert env_cfg.timeout == 15.0


@pytest.mark.parametrize(
    ("kwargs",),
    [
        ({"model": "   "},),
        ({"temperature": 2.5},),
        ({"temperature": -0.1},),
        ({"max_tokens": 0},),
        ({"timeout": -5},),
    ],
)
def test_llm_config_validation_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(LLMConfigError):
        LLMConfig(**kwargs)


def test_call_llm_uses_litellm_completion_and_passes_env_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: dict[str, Any] = {}

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        captured_kwargs.update(kwargs)
        return _mock_llm_response(content="Hello!")

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    res = call_llm(
        [{"role": "user", "content": "Hi"}],
        tools=TOOL_SCHEMAS,
        config=load_llm_config(load_env=False),
    )

    assert res.content == "Hello!"
    assert captured_kwargs["model"] == "test-model"
    assert "api_key" not in captured_kwargs
    assert captured_kwargs["tool_choice"] == "auto"
    assert len(captured_kwargs["tools"]) == 6


def test_call_llm_handles_api_errors_and_malformed_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(**kwargs: Any) -> Any:
        raise RuntimeError("Upstream 500")

    monkeypatch.setattr(litellm, "completion", boom)
    with pytest.raises(LLMCallError, match="Upstream 500"):
        call_llm([{"role": "user", "content": "Hi"}], config=LLMConfig())

    monkeypatch.setattr(litellm, "completion", lambda **kwargs: {"choices": []})
    with pytest.raises(LLMCallError, match="no choices"):
        call_llm([{"role": "user", "content": "Hi"}], config=LLMConfig())


def test_central_dispatcher_handles_valid_and_error_cases(isolated_db: Path) -> None:
    res, parsed = dispatch_tool_call("get_customer", '{"customer_id": "CUST001"}')
    assert res["success"] is True
    assert res["customer"]["name"] == "Aarav"
    assert parsed == {"customer_id": "CUST001"}

    unknown_res, parsed_unknown = dispatch_tool_call("drop_tables", "{}")
    assert unknown_res["success"] is False
    assert "unknown tool" in unknown_res["error"].lower()
    assert parsed_unknown is None

    empty_name_res, _ = dispatch_tool_call("", "{}")
    assert empty_name_res["success"] is False
    assert "invalid tool name" in empty_name_res["error"].lower()

    bad_json_res, _ = dispatch_tool_call("get_order", '{"order_id": ')
    assert bad_json_res["success"] is False
    assert "malformed json" in bad_json_res["error"].lower()

    non_obj_res, _ = dispatch_tool_call("get_order", '["ORD1001"]')
    assert non_obj_res["success"] is False
    assert "expected a json object" in non_obj_res["error"].lower()

    missing_arg_res, _ = dispatch_tool_call("create_return", '{"order_id": "ORD1001"}')
    assert missing_arg_res["success"] is False
    assert "missing required argument" in missing_arg_res["error"].lower()

    extra_arg_res, _ = dispatch_tool_call(
        "get_order", '{"order_id": "ORD1001", "unexpected": true}'
    )
    assert extra_arg_res["success"] is False
    assert "unexpected argument" in extra_arg_res["error"].lower()

    def exploding_tool(order_id: str) -> dict[str, Any]:
        raise RuntimeError("Database connection lost")

    tool_err_res, _ = dispatch_tool_call(
        "get_order",
        '{"order_id": "ORD1001"}',
        registry={"get_order": exploding_tool},
    )
    assert tool_err_res["success"] is False
    assert "database connection lost" in tool_err_res["error"].lower()


def test_agent_loop_multi_step_and_parallel_tool_calls_create_return(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_requests: list[list[dict[str, Any]]] = []
    responses = iter(
        [
            # Step 1: parallel lookup of order and payment
            _mock_llm_response(
                content=None,
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "get_order",
                        "arguments": '{"order_id": "ORD1001"}',
                    },
                    {
                        "id": "call_2",
                        "name": "get_payment",
                        "arguments": '{"order_id": "ORD1001"}',
                    },
                ],
            ),
            # Step 2: eligibility + refund calculation
            _mock_llm_response(
                content=None,
                tool_calls=[
                    {
                        "id": "call_3",
                        "name": "check_return_eligibility",
                        "arguments": '{"order_id": "ORD1001"}',
                    },
                    {
                        "id": "call_4",
                        "name": "calculate_refund",
                        "arguments": '{"order_id": "ORD1001"}',
                    },
                ],
            ),
            # Step 3: create return
            _mock_llm_response(
                content=None,
                tool_calls=[
                    {
                        "id": "call_5",
                        "name": "create_return",
                        "arguments": '{"order_id": "ORD1001", "reason": "Damaged box"}',
                    }
                ],
            ),
            # Step 4: final answer
            _mock_llm_response(
                content="Return RET002 has been created for ORD1001 with a 500000 paise refund."
            ),
        ]
    )

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        recorded_requests.append([dict(m) for m in kwargs["messages"]])
        return next(responses)

    monkeypatch.setattr(litellm, "completion", fake_completion)

    result = run_agent(
        "Please return order ORD1001 because of a damaged box.",
        llm_config=LLMConfig(model="gpt-4o-mini"),
    )

    assert result["success"] is True
    assert result["status"] == "completed"
    assert "RET002" in result["final_answer"]
    assert result["steps_taken"] == 4
    assert result["max_steps"] == 8
    assert len(result["trace"]) == 4

    assert result["trace"][0]["type"] == "tool_calls"
    assert [tc["tool_name"] for tc in result["trace"][0]["tool_calls"]] == [
        "get_order",
        "get_payment",
    ]
    assert result["trace"][2]["tool_calls"][0]["result"]["return_record"]["return_id"] == "RET002"
    assert result["trace"][3]["type"] == "final_answer"

    # Verify tool messages were passed back to the LLM for subsequent steps.
    tool_msgs_sent = [m for m in recorded_requests[-1] if m["role"] == "tool"]
    assert len(tool_msgs_sent) == 5
    assert json.loads(tool_msgs_sent[0]["content"])["order"]["order_id"] == "ORD1001"
    assert json.loads(tool_msgs_sent[4]["content"])["return_record"]["return_id"] == "RET002"


def test_agent_loop_recovers_from_invalid_tool_malformed_args_and_tool_failure(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            # Step 1: unknown tool + malformed JSON args
            _mock_llm_response(
                tool_calls=[
                    {"id": "c1", "name": "nonexistent_tool", "arguments": "{}"},
                    {"id": "c2", "name": "get_order", "arguments": '{"order_id": '},
                ]
            ),
            # Step 2: valid tool call on expired order (tool returns success=False)
            _mock_llm_response(
                tool_calls=[
                    {
                        "id": "c3",
                        "name": "create_return",
                        "arguments": '{"order_id": "ORD1002", "reason": "Broken"}',
                    }
                ]
            ),
            # Step 3: LLM explains the policy error
            _mock_llm_response(
                content="Order ORD1002 cannot be returned because the 30-day window has expired."
            ),
        ]
    )

    monkeypatch.setattr(litellm, "completion", lambda **kwargs: next(responses))

    result = run_agent(
        "Return ORD1002 please.",
        llm_config=LLMConfig(model="gpt-4o-mini"),
    )

    assert result["success"] is True
    assert result["status"] == "completed"
    assert result["steps_taken"] == 3
    assert result["trace"][0]["tool_calls"][0]["success"] is False
    assert result["trace"][0]["tool_calls"][1]["success"] is False
    assert result["trace"][1]["tool_calls"][0]["success"] is False
    assert "30-day" in result["final_answer"]


def test_agent_loop_enforces_default_and_custom_max_steps(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_MAX_STEPS == 8

    def infinite_tool_calls(**kwargs: Any) -> SimpleNamespace:
        return _mock_llm_response(
            tool_calls=[
                {
                    "id": "loop_call",
                    "name": "get_order",
                    "arguments": '{"order_id": "ORD1001"}',
                }
            ]
        )

    monkeypatch.setattr(litellm, "completion", infinite_tool_calls)

    # Default max of 8 steps
    default_res = run_agent("Check ORD1001", llm_config=LLMConfig())
    assert default_res["success"] is False
    assert default_res["status"] == "max_steps_exceeded"
    assert default_res["steps_taken"] == 8
    assert default_res["max_steps"] == 8
    assert len(default_res["trace"]) == 8

    # Custom max_steps via env var
    monkeypatch.setenv("AGENT_MAX_STEPS", "3")
    env_res = run_agent("Check ORD1001", llm_config=LLMConfig())
    assert env_res["success"] is False
    assert env_res["status"] == "max_steps_exceeded"
    assert env_res["steps_taken"] == 3
    assert env_res["max_steps"] == 3

    # Explicit max_steps parameter overrides env var
    param_res = run_agent("Check ORD1001", max_steps=2, llm_config=LLMConfig())
    assert param_res["steps_taken"] == 2
    assert param_res["max_steps"] == 2


def test_agent_loop_handles_api_error_mid_conversation(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = 0

    def flaky_completion(**kwargs: Any) -> SimpleNamespace:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _mock_llm_response(
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "get_customer",
                        "arguments": '{"customer_id": "CUST001"}',
                    }
                ]
            )
        raise TimeoutError("Request timed out")

    monkeypatch.setattr(litellm, "completion", flaky_completion)

    result = run_agent("Who is CUST001?", llm_config=LLMConfig())
    assert result["success"] is False
    assert result["status"] == "error"
    assert result["final_answer"] is None
    assert "timed out" in result["error"].lower()
    assert result["steps_taken"] == 2
    assert len(result["trace"]) == 2
    assert result["trace"][0]["type"] == "tool_calls"
    assert result["trace"][1]["type"] == "api_error"


def test_agent_loop_maintains_conversation_history_across_turns(
    isolated_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn_responses = iter(
        [
            # Turn 1: look up customer -> answer
            _mock_llm_response(
                tool_calls=[
                    {
                        "id": "t1_c1",
                        "name": "get_customer",
                        "arguments": '{"customer_id": "CUST001"}',
                    }
                ]
            ),
            _mock_llm_response(content="Hello Aarav! How can I assist you today?"),
            # Turn 2: look up order -> answer
            _mock_llm_response(
                tool_calls=[
                    {
                        "id": "t2_c1",
                        "name": "get_order",
                        "arguments": '{"order_id": "ORD1001"}',
                    }
                ]
            ),
            _mock_llm_response(content="Your order ORD1001 was delivered on 2026-12-10."),
        ]
    )
    seen_turn2_messages: list[dict[str, Any]] = []

    def fake_completion(**kwargs: Any) -> SimpleNamespace:
        if len(kwargs["messages"]) > 4:
            seen_turn2_messages.extend(kwargs["messages"])
        return next(turn_responses)

    monkeypatch.setattr(litellm, "completion", fake_completion)

    turn1 = run_agent("Hi, my customer ID is CUST001.", llm_config=LLMConfig())
    assert turn1["success"] is True
    turn1_msg_count = len(turn1["messages"])

    turn2 = run_agent(
        "What is the status of ORD1001?",
        history=turn1["messages"],
        llm_config=LLMConfig(),
    )
    assert turn2["success"] is True
    assert "2026-12-10" in turn2["final_answer"]
    # Turn 1 list was not mutated in place
    assert len(turn1["messages"]) == turn1_msg_count
    # Turn 2 contains Turn 1 history + Turn 2 user/tool/assistant turns
    assert len(turn2["messages"]) > turn1_msg_count
    assert any(
        m.get("role") == "user" and "CUST001" in (m.get("content") or "")
        for m in seen_turn2_messages
    )


def test_load_llm_config_reads_dotenv_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_MODEL=groq/llama-3.3-70b-versatile\nGROQ_API_KEY=gsk-dotenv-test\nLLM_TEMPERATURE=0.5\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(llm_module, "PROJECT_ENV_PATH", env_file)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LITELLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_TEMPERATURE", raising=False)

    cfg = load_llm_config(load_env=True)
    assert cfg.model == "groq/llama-3.3-70b-versatile"
    assert cfg.api_key == "gsk-dotenv-test"
    assert cfg.temperature == 0.5
    assert "gsk-dotenv-test" not in repr(cfg)


def test_load_llm_config_env_precedence_and_groq_no_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_MODEL=groq/llama-3.1-8b-instant\nGROQ_API_KEY=gsk-from-dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(llm_module, "PROJECT_ENV_PATH", env_file)
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    # Process environment takes precedence over .env
    cfg_env = load_llm_config(load_env=True)
    assert cfg_env.model == "gpt-4o-mini"
    assert cfg_env.api_key == "sk-from-env"

    # Explicit argument takes precedence over environment
    cfg_arg = load_llm_config(model="groq/llama-3.3-70b-versatile", load_env=True)
    assert cfg_arg.model == "groq/llama-3.3-70b-versatile"
    assert cfg_arg.api_key == "gsk-from-dotenv"

    # GROQ_API_KEY without LLM_MODEL must not silently fall back to gpt-4o-mini
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LITELLM_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-only")
    with pytest.raises(LLMConfigError, match="gpt-4o-mini"):
        load_llm_config(load_env=False)


@pytest.mark.parametrize("bad_msg", ["", "   ", None])
def test_agent_loop_rejects_empty_user_message(
    isolated_db: Path,
    bad_msg: Any,
) -> None:
    result = run_agent(bad_msg, llm_config=LLMConfig())
    assert result["success"] is False
    assert result["status"] == "error"
    assert result["steps_taken"] == 0
    assert result["trace"] == []


@pytest.mark.parametrize("bad_steps", [0, -1, True])
def test_agent_loop_rejects_invalid_max_steps(
    isolated_db: Path,
    bad_steps: Any,
) -> None:
    result = run_agent("Check ORD1001", max_steps=bad_steps, llm_config=LLMConfig())
    assert result["success"] is False
    assert result["status"] == "error"
    assert result["steps_taken"] == 0
    assert "max_steps" in result["error"].lower()
