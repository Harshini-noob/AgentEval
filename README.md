# AgentEval — Engineering Reliable AI Agents

**Building, evaluating, and continuously improving AI agents through systematic experimentation.**

## 🎯 Project Goal

The goal of AgentEval is to build an evaluation framework that measures how reliably an AI agent performs tasks, uses tools, follows instructions, and avoids hallucinations.

Rather than judging an agent by whether its responses sound convincing, this project focuses on measurable performance: correctness, consistency, tool-use accuracy, policy compliance, and reliability across repeated executions.

The long-term objective is to create a framework that can identify agent failures, understand why they happen, and improve agent performance through controlled iterations without compromising previously working capabilities.

## 🧠 What I'm Building

A tool-using customer support agent serves as the initial system under evaluation.

The agent interacts with structured customer, order, payment, and return data through tools. It follows deterministic business rules for return eligibility and refund calculations while using an LLM to understand requests, decide which tools to call, and communicate results.

This provides a controlled environment for evaluating real agent behaviour.

## 🗺️ Development Roadmap

| Milestone | Objective |
|---|---|
| M0 | Build a working agent and create 50 evaluation tasks |
| M1 | Implement evaluation runner, trajectory logging, and repeatability measurements |
| M2 | Develop layered evaluation graders |
| M3 | Detect hallucinations and unsupported claims |
| M4 | Validate LLM judges against human-labelled examples |
| M5 | Analyse failures and develop a failure taxonomy |
| M6 | Implement controlled, regression-aware agent improvement |
| M7 | Introduce online evaluations, review queues, and monitoring dashboards |

## ⚙️ Current Tech Stack

- **Language:** Python
- **LLM Integration:** LiteLLM
- **Model Provider:** Groq
- **Model:** GPT-OSS-20B
- **Validation:** Pydantic
- **Database:** SQLite
- **Testing:** Pytest
- **Environment:** Python virtual environment

## 🔬 Engineering Principles

- Deterministic business logic for critical operations.
- LLM-driven reasoning and tool selection.
- Structured tool execution and trajectory tracking.
- Reproducible evaluation datasets.
- Separate development and frozen holdout tasks.
- Regression testing before accepting improvements.
- Evidence-based measurement instead of subjective response quality.

## 📈 Long-Term Vision

Move beyond building agents that simply work toward building agents whose reliability can be measured, explained, tested, and improved.

**The central question behind this project:**

*How do we know an AI agent is actually reliable, and how can we systematically make it better?*

---

**Status:** In Progress — M0: Agent Development and Evaluation Dataset.
