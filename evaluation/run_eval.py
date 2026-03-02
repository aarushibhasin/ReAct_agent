"""Run the ReAct agent on the evaluation prompt set and write traces."""
from __future__ import annotations

import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

# Ensure project root (where agent/ lives) is on sys.path when run as a script.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agent import create_react_agent, build_trace_from_events, write_trace


# Align with ADK default app name.
APP_NAME = "agents"
TRACES_DIR = "traces"
# Use Azure so run_eval works with .env (AZURE_OPENAI_*). No Vertex/Google credentials needed.
DEFAULT_MODEL = "azure/gpt-5-nano"
MAX_STEPS = 10


def load_prompts(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    load_dotenv()

    root = Path(__file__).resolve().parent.parent
    prompts_path = root / "evaluation" / "prompts.json"
    prompts = load_prompts(prompts_path)

    agent = create_react_agent(model=DEFAULT_MODEL)
    session_service = InMemorySessionService()
    runner = Runner(agent=agent, app_name=APP_NAME, session_service=session_service)

    user_id = "eval-user"
    timestamp = int(time.time())

    for i, item in enumerate(prompts, start=1):
        prompt = item["prompt"]
        session_id = f"eval-{timestamp}-{i}"

        asyncio.run(
            session_service.create_session(
                app_name=APP_NAME, user_id=user_id, session_id=session_id
            )
        )

        content = types.Content(role="user", parts=[types.Part(text=prompt)])
        events = runner.run(user_id=user_id, session_id=session_id, new_message=content)

        run_id = str(uuid.uuid4())
        trace = build_trace_from_events(
            run_id=run_id,
            query=prompt,
            events=events,
            max_steps=MAX_STEPS,
        )
        path = write_trace(trace, TRACES_DIR)
        print(f"[eval] prompt {i}/{len(prompts)} -> {path} (stop_reason={trace.stop_reason})")


if __name__ == "__main__":
    main()

