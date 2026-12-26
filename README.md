# AgentEval

Customer-support agent and evaluation project powered by SQLite database tools and LiteLLM function calling.

## Setup

1. Activate the virtual environment and install the package in editable mode:

```powershell
.venv\Scripts\Activate.ps1
pip install -e .
```

2. Configure your LLM provider credentials and settings in `.env` (see `.env.example`):

```env
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.0
LLM_TIMEOUT=30.0
AGENT_MAX_STEPS=8
OPENAI_API_KEY=your-api-key-here
```

3. Initialize/seed and verify the SQLite database:

```powershell
python -m agent.db.seed
python -m scripts.check_db
```

## Running the Customer-Support Agent CLI

Run the agent from the project root with a customer query:

```powershell
python -m scripts.run_agent "Can I return order ORD1001 because it arrived damaged?"
```

Additional CLI options:

```powershell
# Interactive prompt mode
python -m scripts.run_agent

# Override model or step limit
python -m scripts.run_agent --model gpt-4o-mini --max-steps 8 "What is the refund amount for ORD1004?"

# Output raw JSON result and execution trace
python -m scripts.run_agent --json "Check order ORD1002 return eligibility"
```

## Running Tests

```powershell
pytest -v
```
