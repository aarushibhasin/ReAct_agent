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

## What to commit (and what not to)

Recommended to commit:

- All source code: `agent/`, `evaluation/`, `app.py`, `run_agent.py`, tool implementations.
- Configuration and docs: `requirements.txt`, `README.md`, `.env.example`, `.gitignore`.
- Sample data: `data/eu_ai_act.pdf` (if license/size is acceptable for your use case).

Do **not** commit:

- `.env` (contains real API keys).
- Virtual environment: `.venv*/`, `venv/`.
- Local caches: `.pytest_cache/`, `.deepeval/`.
- Run artifacts: `traces/` JSON files.

## GitHub repo description (suggested)

> End-to-end ReAct agent demo using Google ADK, Azure OpenAI, and Streamlit, with JSON tracing and DeepEval-based evaluation (web search, calculator, and file-reading tools).

## ReAct Demo Agent (Google ADK, Python)

This project is a small, demoable **ReAct-pattern AI agent** built with **Google ADK (Python)**.  
It follows a **Reason → Act → Observe → repeat** loop, uses exactly **three tools**, and writes a
structured **JSON trace** for every run.

### Features

- **ReAct loop** using `PlanReActPlanner`:
  - The agent reasons about whether to call tools.
  - It performs tool calls, observes the results, and repeats until it can answer.
  - A simple max-step bound prevents unbounded loops.
- **Exactly three tools**:
  - **Web Search**: `web_search(query: str) -> dict` (DuckDuckGo-based, free, short snippets).
  - **Calculator**: `calculator(expression: str) -> dict` (safe math evaluator).
  - **Read File**: `read_file(path: str) -> dict` (sandboxed to the project `data/` folder).
- **JSON trace per run**:
  - Steps / iterations.
  - Tool calls and their inputs.
  - Tool observations (results).
  - Stop reason (`completed` or `max_steps_reached`).
  - Final answer.
- **Evaluation set (12 prompts)** with scripts to run and summarize.
- **Streamlit UI** with a simple chat box (Claude-style) to interact with the agent.

---

### 1. Setup

#### Python version

- Tested with **Python 3.10+** (ADK requirement).

#### Install dependencies

From the project root:

```bash
pip install -r requirements.txt
```

If you hit SSL / PyPI issues, try in a fresh virtual environment or with your system’s Python.

#### Configure API key

This project uses **Google ADK + Gemini**. You need a Gemini API key from Google AI Studio.

1. Get a key from `https://aistudio.google.com/app/apikey`.
2. Copy `.env.example` to `.env` and fill in your key:

```bash
cp .env.example .env
```

Edit `.env`:

```text
GOOGLE_API_KEY=your_google_api_key_here
```

> **Note on Azure OpenAI:**  
> ADK can also be used with other models (including Azure OpenAI) via LiteLLM, but this demo
> is wired to Gemini by default. You can swap the model in `create_react_agent` and configure
> LiteLLM if you prefer.

---

### 2. Project structure

- `requirements.txt` – Python dependencies.
- `.env.example` – template for `GOOGLE_API_KEY`.
- `agent/`
  - `agent.py` – defines `create_react_agent` with `PlanReActPlanner` and 3 tools.
  - `tools/`
    - `web_search.py` – DuckDuckGo-based web search tool.
    - `calculator.py` – safe calculator tool.
    - `read_file.py` – sandboxed file reader for `data/`.
  - `trace.py` – dataclasses + utilities to build and write JSON traces from ADK events.
- `data/`
  - `notes.txt` – sample data file for the `read_file` tool.
- `traces/` – JSON trace files (created at runtime).
- `run_agent.py` – CLI: run one question, bounded ReAct loop, write a trace.
- `evaluation/`
  - `prompts.json` – 12 evaluation prompts (web_search, calculator, read_file, no_tool).
  - `run_eval.py` – run all prompts and write traces.
  - `summarize.py` – compute success rate, avg steps/tool calls, error count.
- `app.py` – Streamlit chat UI.

---

### 3. Running the agent (CLI)

From the project root:

```bash
python run_agent.py "What is 123 * 456?"
```

The script will:

- Create an ADK `LlmAgent` with:
  - Model: `gemini-2.0-flash` (default, can be overridden with `--model`).
  - Planner: `PlanReActPlanner()` (ReAct-style).
  - Tools: `web_search`, `calculator`, `read_file`.
- Run the agent on your question.
- Build a **bounded ReAct trace** (default `max_steps=10`).
- Write a JSON trace file under `traces/` and print the final answer plus the trace path.

Example:

```bash
python run_agent.py "Read the file data/notes.txt and summarize it."
```

You’ll see:

- The final natural-language answer.
- A line like: `[trace] traces/<run_id>.json`

Each trace contains:

- `run_id`, `query`.
- `steps`: list of step objects with:
  - `tool_calls` (name + args).
  - `tool_observations` (name + result dict).
  - `reasoning` (model text).
- `stop_reason`: `"completed"` or `"max_steps_reached"`.
- `final_answer`, `total_steps`, `total_tool_calls`.

---

### 4. Streamlit UI (chat)

Start the UI:

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

The UI:

- Shows a chat-style interface (similar to Claude’s minimal chat).
- Sends each user message to the same ADK session (so it keeps context).
- Runs the bounded ReAct loop for each message.
- Displays the final answer and the path to the corresponding trace file.

---

### 5. Evaluation: prompts + metrics

#### Run the evaluation set

```bash
python evaluation/run_eval.py
```

This will:

- Load 12 prompts from `evaluation/prompts.json`.
- Run the agent once per prompt (fresh session per prompt).
- Write one trace per run into `traces/`.
- Print a short line per prompt with the trace path and `stop_reason`.

#### Summarize results

```bash
python evaluation/summarize.py
```

This script:

- Loads `evaluation/prompts.json` and all JSON files in `traces/`.
- Filters traces to those whose `query` matches one of the eval prompts.
- Computes:
  - **Success count** (stop_reason == `"completed"`).
  - **Error count** (including `"max_steps_reached"`).
  - **Average steps per run**.
  - **Average tool calls per run**.
- Prints a small report to stdout.

---

### 6. Tools overview

- **Web Search – `agent/tools/web_search.py`**
  - Uses `duckduckgo-search` (no API key).
  - Input: `query: str`.
  - Output: `{"snippets": [{"title", "snippet", "url"}, ...]}` or `{"error": "..."}`.

- **Calculator – `agent/tools/calculator.py`**
  - Uses Python `ast` and a whitelist of operators for safety.
  - Supports numbers and `+ - * / // ** %` with parentheses.
  - Input: `expression: str`.
  - Output: `{"result": number}` or `{"error": "..."}`.

- **Read File – `agent/tools/read_file.py`**
  - Resolves paths under the project `data/` directory only.
  - Rejects any path that escapes that directory.
  - Input: `path: str` (e.g. `"notes.txt"` or `"data/notes.txt"`).
  - Output: `{"content": "...file text..."}` or `{"error": "..."}`.

---

### 7. Short demo examples

You can reproduce a short demo with:

- **Two questions that require tools:**
  1. Calculator:  
     `python run_agent.py "What is (40 + 2) * (17 - 5)?"`
  2. Read file:  
     `python run_agent.py "Read the file data/notes.txt and summarize it."`
- **One question that does not require tools:**
  - `python run_agent.py "Explain in simple terms what the ReAct pattern is."`

After each run, inspect the corresponding JSON trace in `traces/` to see:

- The steps, tool calls, and tool observations.
- The stop reason and final answer.

