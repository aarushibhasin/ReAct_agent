"""Definition of the ReAct-style ADK agent."""
from __future__ import annotations

from typing import List
import os

from google.adk.agents import LlmAgent
from google.adk.planners import PlanReActPlanner
from google.adk.models.lite_llm import LiteLlm
from agent.tools import web_search, calculator, read_file


def create_react_agent(model: str = "azure/gpt-5-nano") -> LlmAgent:
    """Create the ReAct-style LLM agent with three tools.

    The agent follows a Reason → Act → Observe → repeat pattern using
    the PlanReActPlanner, and has exactly three tools available:
    - web_search(query: str) -> dict
    - calculator(expression: str) -> dict
    - read_file(path: str) -> dict  (restricted to the project data/ folder)
    """

    instruction = """
You are a ReAct-style assistant that solves user questions by reasoning step
by step and, when needed, using tools.

Available tools:
- web_search(query: str) -> dict
  Use this to get up-to-date or factual information from the public web.
  It returns short textual snippets about the query.

- calculator(expression: str) -> dict
  Use this for arithmetic with numbers and operators (+, -, *, /, //, **, %).
  Only numeric expressions are allowed.

- read_file(path: str) -> dict
  Use this to read text files from the project data/ folder (for example
  \"notes.txt\" or \"data/notes.txt\").

Behavior:
- First, think about whether you need a tool or can answer directly.
- If you need external information, call ONE tool at a time.
- After each tool call, carefully read its result (observation) and then
  decide what to do next.
- When using web_search, you may call it at most 3 times for a single user
  question. After at most 3 web_search calls, you MUST synthesize an answer
  from the snippets you have (even if imperfect) and stop.
- Do not keep calling web_search if the results look irrelevant or empty;
  instead say that web results were inconclusive and answer as best you can.
- Stop after you have enough information and give a clear final answer
  to the user.
    """

    # Use LiteLLM to talk to Azure OpenAI (deployment: gpt-5-nano by default).
    # Map the DeepEval-style Azure env vars into the names LiteLLM expects
    # so you only have to set them once in `.env`.
    if model.startswith("azure/"):
        azure_openai_key = os.getenv("AZURE_OPENAI_API_KEY")
        azure_openai_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        openai_api_version = os.getenv("OPENAI_API_VERSION")

        if azure_openai_key and not os.getenv("AZURE_API_KEY"):
            os.environ["AZURE_API_KEY"] = azure_openai_key
        if azure_openai_endpoint and not os.getenv("AZURE_API_BASE"):
            os.environ["AZURE_API_BASE"] = azure_openai_endpoint
        if openai_api_version and not os.getenv("AZURE_API_VERSION"):
            os.environ["AZURE_API_VERSION"] = openai_api_version

    lite_model = LiteLlm(model=model)

    agent = LlmAgent(
        model=lite_model,
        name="react_demo_agent",
        description=(
            "ReAct-style agent that can search the web, "
            "evaluate math expressions, and read project files."
        ),
        instruction=instruction,
        tools=[web_search, calculator, read_file],
        planner=PlanReActPlanner(),
    )
    return agent

