"""Summarize evaluation traces: success rate, avg steps/tool calls, error count."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def load_prompts(root: Path) -> List[Dict[str, Any]]:
    path = root / "evaluation" / "prompts.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_traces(root: Path) -> List[Dict[str, Any]]:
    traces_dir = root / "traces"
    traces: List[Dict[str, Any]] = []
    if not traces_dir.is_dir():
        return traces
    for file in traces_dir.glob("*.json"):
        try:
            with file.open("r", encoding="utf-8") as f:
                traces.append(json.load(f))
        except json.JSONDecodeError:
            continue
    return traces


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    prompts = load_prompts(root)
    prompt_texts = {p["prompt"] for p in prompts}

    traces = load_traces(root)
    eval_traces = [t for t in traces if t.get("query") in prompt_texts]

    if not eval_traces:
        print("No evaluation traces found. Run evaluation/run_eval.py first.")
        return

    total = len(eval_traces)
    successes = sum(1 for t in eval_traces if t.get("stop_reason") == "completed")
    errors = total - successes
    avg_steps = sum(t.get("total_steps", 0) for t in eval_traces) / total
    avg_tool_calls = sum(t.get("total_tool_calls", 0) for t in eval_traces) / total

    print(f"Total eval runs: {total}")
    print(f"Successes (stop_reason='completed'): {successes}")
    print(f"Errors (including max_steps_reached): {errors}")
    print(f"Average steps per run: {avg_steps:.2f}")
    print(f"Average tool calls per run: {avg_tool_calls:.2f}")


if __name__ == "__main__":
    main()

