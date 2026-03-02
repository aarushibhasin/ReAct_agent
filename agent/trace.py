"""Utilities to build and write a JSON trace from ADK events."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional, Iterable

from google.adk.events import Event


@dataclass
class ToolCallTrace:
    name: str
    args: Dict[str, Any]


@dataclass
class ToolObservationTrace:
    name: str
    result: Dict[str, Any]


@dataclass
class StepTrace:
    step: int
    tool_calls: List[ToolCallTrace] = field(default_factory=list)
    tool_observations: List[ToolObservationTrace] = field(default_factory=list)
    reasoning: Optional[str] = None


@dataclass
class RunTrace:
    run_id: str
    query: str
    steps: List[StepTrace]
    stop_reason: str
    final_answer: str
    total_steps: int
    total_tool_calls: int


def _get_text_from_event(event: Event) -> str:
    if not event.content or not event.content.parts:
        return ""
    part = event.content.parts[0]
    return getattr(part, "text", "") or ""


def _extract_final_answer(raw: str) -> str:
    """Extract just the final answer portion from planner-style output, if present.

    Heuristic:
    - Prefer text after the last /FINAL_ANSWER/ or /*FINAL_ANSWER*/ marker.
    - If nothing comes after that marker, fall back to the text after the
      last /REASONING/ or /*REASONING*/ marker.
    - As a last resort, return the raw string.
    """
    if not raw:
        return ""
    text = raw.strip()

    # 1) Try FINAL_ANSWER markers
    final_markers = ["/FINAL_ANSWER/", "/*FINAL_ANSWER*/"]
    for marker in final_markers:
        idx = text.rfind(marker)
        if idx != -1:
            tail = text[idx + len(marker) :].strip()
            if tail:
                return tail
            # Nothing after FINAL_ANSWER: recursively try on the prefix
            return _extract_final_answer(text[:idx])

    # 2) Try REASONING markers
    reasoning_markers = ["/REASONING/", "/*REASONING*/"]
    for marker in reasoning_markers:
        idx = text.rfind(marker)
        if idx != -1:
            tail = text[idx + len(marker) :].strip()
            if tail:
                return tail
            return _extract_final_answer(text[:idx])

    # 3) No markers at all – return as-is
    return text


def build_trace_from_events(
    run_id: str,
    query: str,
    events: Iterable[Event],
    max_steps: int,
) -> RunTrace:
    """Build a RunTrace object from an ADK event stream."""
    steps: List[StepTrace] = []
    current_step = StepTrace(step=1)
    step_index = 1
    total_tool_calls = 0
    final_answer = ""
    stop_reason = "completed"

    for event in events:
        calls = getattr(event, "get_function_calls", lambda: [])()
        responses = getattr(event, "get_function_responses", lambda: [])()

        if calls or responses:
            # Start a new step if this one already has content. We keep
            # iterating over all events (no early break) so that we
            # never miss a final LLM response, but we can still label
            # runs that exceed max_steps via stop_reason at the end.
            if current_step.tool_calls or current_step.tool_observations:
                steps.append(current_step)
                step_index += 1
                current_step = StepTrace(step=step_index)

        for c in calls:
            current_step.tool_calls.append(
                ToolCallTrace(name=getattr(c, "name", ""), args=getattr(c, "args", {}) or {})
            )
            total_tool_calls += 1

        for r in responses:
            current_step.tool_observations.append(
                ToolObservationTrace(
                    name=getattr(r, "name", ""), result=getattr(r, "response", {}) or {}
                )
            )

        text = _get_text_from_event(event)
        if text:
            # Treat non-tool text as reasoning or final answer
            current_step.reasoning = (current_step.reasoning or "") + text
            if getattr(event, "is_final_response", None):
                try:
                    if event.is_final_response():
                        final_answer = text
                        stop_reason = "completed"
                except TypeError:
                    # Older ADK versions may not support is_final_response
                    pass

    # Append the last step if it has any content
    if (
        current_step.tool_calls
        or current_step.tool_observations
        or (current_step.reasoning and current_step.reasoning.strip())
    ):
        steps.append(current_step)

    if not final_answer:
        # Fallback to the reasoning from the last step if we never
        # saw an explicit final response event.
        if steps and steps[-1].reasoning:
            final_answer = steps[-1].reasoning.strip()

    # Normalize to just the user-facing final answer text, keeping the
    # full planner content in the step reasoning for debugging.
    final_answer = _extract_final_answer(final_answer)

    # Label runs that exceeded the configured max_steps based on how
    # many ReAct steps we actually observed.
    if len(steps) > max_steps:
        stop_reason = "max_steps_reached"
    else:
        stop_reason = "completed"

    return RunTrace(
        run_id=run_id,
        query=query,
        steps=steps,
        stop_reason=stop_reason,
        final_answer=final_answer,
        total_steps=len(steps),
        total_tool_calls=total_tool_calls,
    )


def write_trace(trace: RunTrace, traces_dir: str) -> str:
    """Write a RunTrace to disk as JSON and return the file path."""
    os.makedirs(traces_dir, exist_ok=True)
    path = os.path.join(traces_dir, f"{trace.run_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(trace), f, indent=2, ensure_ascii=False)
    return path

