"""Streamlit UI for interacting with the ReAct demo agent."""
from __future__ import annotations

import asyncio
import time
import uuid

import streamlit as st
from dotenv import load_dotenv
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agent import create_react_agent, build_trace_from_events, write_trace


# Use the default ADK app name convention ("agents") to avoid mismatch warnings.
APP_NAME = "agents"
TRACES_DIR = "traces"
MAX_STEPS = 10


def _extract_display_answer(raw: str | None) -> str:
    """Extract just the final answer portion from the planner output, if present.

    Looks for /FINAL_ANSWER/ or /*FINAL_ANSWER*/ markers and returns text
    after the last occurrence. Falls back to the raw string if no marker
    or no trailing content is found.
    """
    if not raw:
        return ""
    text = raw.strip()
    markers = ["/FINAL_ANSWER/", "/*FINAL_ANSWER*/"]
    for marker in markers:
        idx = text.rfind(marker)
        if idx != -1:
            tail = text[idx + len(marker) :].strip()
            if tail:
                return tail
    return text


def get_runner():
    load_dotenv()

    if "runner" not in st.session_state:
        agent = create_react_agent()
        session_service = InMemorySessionService()
        user_id = "ui-user"
        session_id = f"ui-session-{int(time.time())}"

        # InMemorySessionService.create_session is async in recent ADK versions.
        asyncio.run(
            session_service.create_session(
                app_name=APP_NAME, user_id=user_id, session_id=session_id
            )
        )

        runner = Runner(agent=agent, app_name=APP_NAME, session_service=session_service)

        st.session_state["runner"] = runner
        st.session_state["user_id"] = user_id
        st.session_state["session_id"] = session_id
        st.session_state["messages"] = []

    return (
        st.session_state["runner"],
        st.session_state["user_id"],
        st.session_state["session_id"],
    )


def main() -> None:
    st.set_page_config(page_title="ReAct Demo Agent", page_icon="🤖")
    st.title("ReAct Demo Agent (Google ADK)")
    st.markdown(
        "Ask a question. The agent will decide whether to use tools "
        "(web search, calculator, read file) and produce a final answer. "
        "Each run also writes a JSON trace file under `traces/`."
    )

    runner, user_id, session_id = get_runner()

    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Type your question...")
    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                content = types.Content(role="user", parts=[types.Part(text=prompt)])
                events = runner.run(user_id=user_id, session_id=session_id, new_message=content)

                run_id = str(uuid.uuid4())
                trace = build_trace_from_events(
                    run_id=run_id,
                    query=prompt,
                    events=events,
                    max_steps=MAX_STEPS,
                )
                trace_path = write_trace(trace, TRACES_DIR)

                display_answer = _extract_display_answer(trace.final_answer)
                st.markdown(display_answer or "_No answer produced._")
                st.caption(f"Trace written to `{trace_path}`")

        st.session_state["messages"].append(
            {"role": "assistant", "content": display_answer or "_No answer produced._"}
        )


if __name__ == "__main__":
    main()

