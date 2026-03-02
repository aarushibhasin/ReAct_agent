# ReAct Demo Agent (Google ADK + Streamlit + DeepEval)

This project is a small end-to-end demo of a **ReAct-style agent** built with the **Google AI Developer Kit (ADK)**. It exposes three tools (web search, calculator, read file), runs a bounded ReAct loop, logs each run as a JSON trace, provides a **Streamlit** chat UI, and includes **evaluation** using DeepEval.

## Features

- **ReAct agent with tools**:
  - `web_search(query: str)` – web search via LangSearch.
  - `calculator(expression: str)` – safe arithmetic evaluator.
  - `read_file(path: str)` – reads files from `data/` (supports PDFs).
- **Bounded ReAct loop**: uses `PlanReActPlanner` with a max step limit; each turn can plan, act (tool), and observe.
- **Tracing**: every run is captured as a JSON trace under `traces/` with steps, tool calls, observations, final answer, and stop reason.
- **Streamlit UI**: simple chat frontend (`app.py`) to interact with the agent.
- **Evaluation**:
  - Scripted evaluation over `evaluation/prompts.json` (`evaluation/run_eval.py`).
  - Summary stats via `evaluation/summarize.py`.
  - DeepEval test (`evaluation/test_deepeval_agent.py`) using `AnswerRelevancyMetric`.

## Project layout

- `agent/`
  - `agent.py` – defines `create_react_agent()` using Google ADK `LlmAgent` + `PlanReActPlanner` + LiteLLM.
  - `trace.py` – builds `RunTrace` objects from ADK events and writes JSON traces.
  - `tools/` – ReAct tools (web search, calculator, read file).
- `app.py` – Streamlit chat UI for interacting with the agent.
- `run_agent.py` – CLI entrypoint to run the agent once and write a trace.
- `data/`
  - `eu_ai_act.pdf` – sample document used by the `read_file` tool and evaluation prompts.
- `traces/` – JSON trace files for past runs (**ignored by git**).
- `evaluation/`
  - `prompts.json` – evaluation prompt set.
  - `run_eval.py` – runs the agent over all prompts and writes traces.
  - `summarize.py` – summarizes eval traces (success rate, avg steps, avg tool calls).
  - `test_deepeval_agent.py` – DeepEval test that checks answer relevancy for each prompt.
- `.env.example` – example environment configuration (copy to `.env` and fill in).
- `.gitignore` – ignores virtualenvs, caches, traces, and secrets like `.env`.

## Setup

1. **Create and activate a virtual environment** (Python 3.11 recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # on macOS / Linux
   # .venv\Scripts\activate   # on Windows
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:

   - Copy `.env.example` to `.env`:

     ```bash
     cp .env.example .env
     ```

   - Fill in:
     - `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `OPENAI_API_VERSION`, `AZURE_MODEL_NAME`, `AZURE_DEPLOYMENT_NAME` – for Azure OpenAI (agent + DeepEval).
     - `LANGSEARCH_API_KEY` – for the `web_search` tool.
     - Optionally `GOOGLE_API_KEY` – if you want to use Gemini via Google ADK instead of Azure.

   **Important:** Do **not** commit your real `.env` file or any API keys. `.env` is already in `.gitignore`. Use `.env.example` for sharing the config shape.

## Running the agent

### Streamlit UI

Start the Streamlit app:

```bash
streamlit run app.py
```

Then open the URL that Streamlit prints (usually `http://localhost:8501`). Each chat query:

- Runs the ReAct agent via `Runner`.
- Builds a `RunTrace` via `build_trace_from_events`.
- Writes a JSON trace under `traces/`.
- Shows only the extracted final answer in the UI.

### CLI one-off run

You can run a single question from the command line:

```bash
python run_agent.py "What is 123 * 456?"
```

This prints the final answer and the path of the written trace, e.g.:

```text
The calculator tool returns the numeric result of the expression...

[trace] traces/<uuid>.json
```

## Evaluation

### 1. Scripted evaluation

Run the agent over the evaluation prompts and write traces:

```bash
python evaluation/run_eval.py
```

Then summarize the results:

```bash
python evaluation/summarize.py
```

This reports:

- Total eval runs.
- Count of traces with `stop_reason="completed"` vs. errors (e.g. `max_steps_reached`).
- Average steps per run.
- Average tool calls per run.

### 2. DeepEval test

This project includes a DeepEval test that measures **answer relevancy** for each prompt using an Azure-backed evaluation model:

```bash
deepeval test run evaluation/test_deepeval_agent.py
```

Make sure your `.env` has the Azure variables DeepEval expects:

- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_MODEL_NAME`
- `AZURE_DEPLOYMENT_NAME`
- `OPENAI_API_VERSION`

The test will:

- Load prompts from `evaluation/prompts.json`.
- Run the ReAct agent once per prompt.
- Score each final answer with `AnswerRelevancyMetric`.
- Fail if any score falls below the configured threshold.

You can inspect previous DeepEval runs with:

```bash
deepeval view
```

to browse test cases, scores, and failure reasons in Confident AI’s UI.

