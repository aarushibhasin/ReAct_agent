"""CLI entrypoint: run the ReAct agent once and write a JSON trace."""
from __future__ import annotations

import argparse
import asyncio
import time
import uuid

from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agent import create_react_agent, build_trace_from_events, write_trace


DEFAULT_MODEL = "gemini-2.0-flash"
MAX_STEPS = 10
TRACES_DIR = "traces"
# Align app name with ADK's default "agents" to avoid mismatch warnings.
APP_NAME = "agents"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ReAct demo agent once.")
    parser.add_argument("question", type=str, help="User question to send to the agent.")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=MAX_STEPS,
        help=f"Maximum ReAct steps before stopping (default: {MAX_STEPS})",
    )
    args = parser.parse_args()

    load_dotenv()

    agent = create_react_agent(model=args.model)
    session_service = InMemorySessionService()
    user_id = "cli-user"
    session_id = f"session-{int(time.time())}"

    # create_session is async in recent ADK versions.
    asyncio.run(
        session_service.create_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id
        )
    )

    runner = Runner(agent=agent, app_name=APP_NAME, session_service=session_service)

    content = types.Content(role="user", parts=[types.Part(text=args.question)])

    # Run the agent and bound the number of steps in the trace builder.
    events = runner.run(user_id=user_id, session_id=session_id, new_message=content)

    run_id = str(uuid.uuid4())
    trace = build_trace_from_events(
        run_id=run_id,
        query=args.question,
        events=events,
        max_steps=args.max_steps,
    )
    trace_path = write_trace(trace, TRACES_DIR)

    print(trace.final_answer)
    print()
    print(f"[trace] {trace_path}")


if __name__ == "__main__":
    main()

