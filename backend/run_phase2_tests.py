"""Live Phase 2 evaluation script for running Foley NLU descriptions against Groq."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.prompt import PromptProcessingError, process_prompt

STABILIZATION_TEST_DESCRIPTIONS: List[str] = [
    "A person walks on gravel, opens a metal gate and starts running.",
    "A glass falls from a table and breaks on the floor.",
    "Heavy rain falls on a metal roof while thunder rumbles.",
]

EXTENDED_TEST_DESCRIPTIONS: List[str] = [
    "A dog runs across a garden, barks twice and jumps into a swimming pool.",
    "A man walks slowly on a wooden floor, opens a creaking door and enters a room.",
    "Heavy rain falls on a metal roof while thunder rumbles in the distance.",
    "A glass falls from a table, breaks on the floor and small pieces scatter.",
    "A person runs through a forest, stops near a river and jumps into the water.",
]


def display_result(index: int, original_description: str, result: dict) -> None:
    """Print every Phase 2 NLU field in a clean, readable format."""
    print("=" * 84)
    print(f"TEST {index}")
    print(f"Original Description  : {original_description}")
    print(f"Scene                 : {result['scene']}")
    print(f"Identified Environment: {result['environment']}")
    print(f"Total Duration        : {result['total_duration']}s ({result['duration_source']})")
    print("\nExtracted Sound Events & Sequence:")
    for event in result["events"]:
        print(
            f"  [{event['event_id']}] {event['sound']} | "
            f"object={event['object']} | material={event['material']} | "
            f"surface={event['surface']} | action={event['action']}"
        )
        print(f"      Characteristics  : {', '.join(event['characteristics'])}")
        print(
            f"      Timestamp        : {event['start_time']}s -> {event['end_time']}s "
            f"({event['timestamp_source']})"
        )
        print(f"      Generation Prompt: {event['generation_prompt']}")
    print("\nFinal Validated JSON:")
    print(json.dumps(result, indent=2))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run FoleyAI Phase 2 NLU tests against live LLM API.")
    parser.add_argument("--prompt", type=str, default=None, help="Run a single custom scene description.")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional total scene duration in seconds.",
    )
    parser.add_argument(
        "--suite",
        choices=["stabilization", "extended", "all"],
        default="stabilization",
        help="Select built-in prompt suite when --prompt is omitted.",
    )
    args = parser.parse_args(argv)

    if args.prompt:
        prompts = [args.prompt]
    elif args.suite == "extended":
        prompts = EXTENDED_TEST_DESCRIPTIONS
    elif args.suite == "all":
        prompts = STABILIZATION_TEST_DESCRIPTIONS + EXTENDED_TEST_DESCRIPTIONS
    else:
        prompts = STABILIZATION_TEST_DESCRIPTIONS

    failures = 0
    for idx, description in enumerate(prompts, start=1):
        try:
            result = process_prompt(description, total_duration=args.duration)
            display_result(idx, description, result)
        except PromptProcessingError as exc:
            failures += 1
            print("=" * 84)
            print(f"TEST {idx} FAILED: {description}")
            print(f"Error ({type(exc).__name__}): {exc}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
