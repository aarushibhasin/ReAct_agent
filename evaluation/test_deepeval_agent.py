"""DeepEval tests for the ReAct agent.

This file sets up end-to-end evaluations of the agent's answers using DeepEval.

Usage:
    # 1) Install deps (in your venv):
    #    pip install -r requirements.txt
    #
    # 2) Ensure Azure OpenAI env vars are set in .env:
    #    AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT,
    #    AZURE_MODEL_NAME, AZURE_DEPLOYMENT_NAME, OPENAI_API_VERSION
    #
    # 3) Run tests:
    #    deepeval test run evaluation/test_deepeval_agent.py
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path

from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Ensure project root (where `agent/` lives) is on sys.path when running via deepeval/pytest.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import create_react_agent, build_trace_from_events

from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.models import AzureOpenAIModel


APP_NAME = "agents"
MAX_STEPS = 10
# Max seconds per agent run; prevents hanging on slow or stuck prompts.
AGENT_RUN_TIMEOUT = 120


def _load_prompts() -> list[dict]:
    root = Path(__file__).resolve().parent.parent
    path = root / "evaluation" / "prompts.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _make_agent_runner() -> tuple[Runner, str, InMemorySessionService]:
    load_dotenv()
    # For DeepEval we use the Azure-backed model configured in
    # create_react_agent() (default: azure/gpt-5-nano). This avoids
    # requiring local Vertex credentials for gemini-2.0-flash.
    agent = create_react_agent()
    session_service = InMemorySessionService()
    runner = Runner(agent=agent, app_name=APP_NAME, session_service=session_service)
    user_id = "deepeval-user"
    return runner, user_id, session_service


def _run_agent_once(
    runner: Runner, session_service: InMemorySessionService, user_id: str, prompt: str
) -> str:
    """Run the agent for a single prompt and return the final answer."""
    import asyncio

    session_id = f"deepeval-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    asyncio.run(
        session_service.create_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id
        )
    )

    content = types.Content(role="user", parts=[types.Part(text=prompt)])
    events = runner.run(user_id=user_id, session_id=session_id, new_message=content)
    trace = build_trace_from_events(
        run_id=str(uuid.uuid4()),
        query=prompt,
        events=events,
        max_steps=MAX_STEPS,
    )
    return trace.final_answer


def _run_agent_once_with_timeout(
    runner: Runner,
    session_service: InMemorySessionService,
    user_id: str,
    prompt: str,
    timeout: int = AGENT_RUN_TIMEOUT,
) -> str:
    """Run the agent with a timeout; return empty string on timeout."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            _run_agent_once, runner, session_service, user_id, prompt
        )
        try:
            return future.result(timeout=timeout)
        except FuturesTimeoutError:
            return ""


def _make_answer_relevancy_metric() -> AnswerRelevancyMetric:
    """Create an AnswerRelevancy metric backed by Azure OpenAI.

    This uses the AzureOpenAIModel wrapper from DeepEval. If you have
    AZURE_OPENAI_* env vars set (via .env and load_dotenv), you can
    construct the model with no arguments and let it read from env.

    Some Azure deployments only support the default temperature=1;
    explicitly set temperature=1.0 to avoid 400 errors.
    """
    model = AzureOpenAIModel(temperature=1.0)
    # Default threshold 0.5 – adjust as needed.
    return AnswerRelevancyMetric(model=model, threshold=0.5)


def test_agent_answer_relevancy_on_eval_prompts() -> None:
    """End-to-end evaluation: check that answers are relevant to prompts."""
    prompts = _load_prompts()
    runner, user_id, session_service = _make_agent_runner()
    metric = _make_answer_relevancy_metric()
    n = len(prompts)

    for i, item in enumerate(prompts, start=1):
        prompt = item["prompt"]
        print(f"\n[{i}/{n}] Running agent: {prompt[:60]}{'...' if len(prompt) > 60 else ''}", flush=True)
        answer = _run_agent_once_with_timeout(
            runner, session_service, user_id, prompt, timeout=AGENT_RUN_TIMEOUT
        )
        print(f"    -> answer length: {len(answer or '')} chars", flush=True)

        actual = (answer or "").strip() or "(No answer produced)"
        test_case = LLMTestCase(input=prompt, actual_output=actual)
        assert_test(test_case, [metric])

