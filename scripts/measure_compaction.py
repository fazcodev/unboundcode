#!/usr/bin/env python3
"""Replay a recorded session and report what compaction did.

This is the measurement script from section 12 of the compaction plan, not a
unit test. It grows a recorded JSONL session message by message and runs the
real compactor whenever the estimated context crosses the trigger. That shows
how often stage A (clear tool results) is enough, how often a summary call is
needed, the summary latency, and whether pinned rules survive.

Examples::

    python scripts/measure_compaction.py ~/.unboundcode/sessions/main_ab12.jsonl
    python scripts/measure_compaction.py session.jsonl --manual --focus auth
    python scripts/measure_compaction.py session.jsonl --offline

``--offline`` uses a deterministic fake summarizer. It exercises the full
pipeline without a provider, so it can check the harness itself; only the
latency numbers differ from a real call.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from unboundcode.config import ContextConfig, get_settings
from unboundcode.context_engine.budget import (
    Budget,
    compute_budget,
    estimate_messages,
    resolve_window,
)
from unboundcode.context_engine.checkpoint import Checkpoint
from unboundcode.context_engine.compaction import ContextCompactor, format_compaction_result
from unboundcode.providers import LLMResponse, Message, Provider

OFFLINE_SUMMARY = """## RULES
none
## GOAL
Continue the recorded task.
## PROGRESS
unknown
## DECISIONS
unknown
## FINDINGS
unknown
## FAILED
unknown
## NEXT
Continue from the latest request.
"""


class OfflineProvider:
    """A fake summarizer for harness checks; no network, no real latency."""

    async def chat(
        self,
        messages: list[Message],
        tools=None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        return LLMResponse(content=OFFLINE_SUMMARY, usage={"prompt_tokens": 10})


def load_messages(path: Path, *, limit: int | None = None) -> list[Message]:
    """Read message records from a session JSONL, skipping meta/checkpoints."""

    messages: list[Message] = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict) or record.get("_type"):
                continue
            role = record.get("role")
            if not role or role == "system":
                continue
            messages.append(
                Message(
                    role=str(role),
                    content=record.get("content"),
                    tool_calls=record.get("tool_calls"),
                    tool_call_id=record.get("tool_call_id"),
                    name=record.get("name"),
                    seq=len(messages) + 1,
                )
            )
            if limit is not None and len(messages) >= limit:
                break
    return messages


def make_budget(
    config: ContextConfig, model: str, window_override: int | None = None
) -> Budget:
    if window_override:
        window, source = int(window_override), "override"
    else:
        window, source = resolve_window(model, config.window_overrides)
    return compute_budget(
        window,
        source=source,
        assumed=source == "default",
        trigger_pct=config.trigger_pct,
        trigger_cap_tokens=config.trigger_cap_tokens,
        target_pct_of_trigger=config.target_pct_of_trigger,
        hard_limit_pct=config.hard_limit_pct,
    )


async def replay(
    messages: list[Message],
    *,
    provider: Any,
    config: ContextConfig,
    budget: Budget,
    model: str,
    manual: bool,
    focus: str | None,
    max_compactions: int,
) -> tuple[list[Message], list[tuple[Checkpoint, float]], int, int]:
    """Grow the context and compact on the trigger.

    Returns ``(final_messages, checkpoints_with_latency, stage_a, stage_b)``.
    """

    compactor = ContextCompactor(provider, config=config)
    current: list[Message] = []
    previous: Checkpoint | None = None
    checkpoints: list[tuple[Checkpoint, float]] = []
    stage_a = 0
    stage_b = 0

    if manual:
        started = time.perf_counter()
        result = await compactor.compact(
            messages,
            trigger="manual",
            force=True,
            focus=focus,
            budget=budget,
            model=model,
        )
        elapsed = time.perf_counter() - started
        if result.cleared_results:
            stage_a += 1
        if result.checkpoint is not None:
            stage_b += 1
            checkpoints.append((result.checkpoint, elapsed))
        if result.messages is not None:
            current = result.messages
        print(format_compaction_result(result))
        return current or messages, checkpoints, stage_a, stage_b

    for message in messages:
        current.append(message)
        tokens = estimate_messages(current)
        if tokens <= budget.trigger or len(checkpoints) >= max_compactions:
            continue
        started = time.perf_counter()
        result = await compactor.compact(
            current,
            trigger="auto",
            budget=budget,
            previous=previous,
            model=model,
            tokens_before=tokens,
        )
        elapsed = time.perf_counter() - started
        if result.cleared_results:
            stage_a += 1
        if result.checkpoint is not None:
            stage_b += 1
            previous = result.checkpoint
            checkpoints.append((result.checkpoint, elapsed))
        if result.messages is not None:
            current = result.messages
        print(format_compaction_result(result))

    return current, checkpoints, stage_a, stage_b


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Session JSONL to replay")
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Compact the whole session once instead of simulating triggers",
    )
    parser.add_argument("--focus", default=None, help="Focus text for the summarizer")
    parser.add_argument(
        "--model",
        default="",
        help="Model id for the window and the summarizer (default: the configured model)",
    )
    parser.add_argument(
        "--window", type=int, default=None, help="Override the model window in tokens"
    )
    parser.add_argument("--limit", type=int, default=None, help="Read only the first N messages")
    parser.add_argument(
        "--max-compactions", type=int, default=10, help="Stop after this many automatic runs"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use a deterministic fake summarizer instead of the provider",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.session.exists():
        print(f"Session not found: {args.session}")
        return 2
    settings = get_settings()
    config = settings.context
    provider = OfflineProvider() if args.offline else Provider()
    configured_model = getattr(getattr(provider, "config", None), "model", "")
    model = args.model or str(configured_model or "")
    budget = make_budget(config, model, args.window)
    messages = load_messages(args.session, limit=args.limit)
    if not messages:
        print("No messages in that session.")
        return 1

    before = estimate_messages(messages)
    print(
        f"Session: {args.session} | {len(messages)} messages | ~{before:,} tokens\n"
        f"Model: {model or '(unknown)'} | window {budget.window:,} ({budget.source}) | "
        f"trigger {budget.trigger:,} | target {budget.target:,} | "
        f"hard {budget.hard:,}\n"
    )
    final, checkpoints, stage_a, stage_b = asyncio.run(
        replay(
            messages,
            provider=provider,
            config=config,
            budget=budget,
            model=model,
            manual=args.manual,
            focus=args.focus,
            max_compactions=max(0, args.max_compactions),
        )
    )
    after = estimate_messages(final)
    latencies = [latency for _, latency in checkpoints]
    pinned = checkpoints[-1][0].pinned_rules if checkpoints else []
    print("\nResult")
    print(f"Tokens: {before:,} -> {after:,} (saved {max(0, before - after):,})")
    print(f"Stage A (tool results only): {stage_a} | Stage B (checkpoints): {stage_b}")
    if latencies:
        print(
            f"Summary latency: total {sum(latencies):.2f}s | "
            f"mean {sum(latencies) / len(latencies):.2f}s | "
            f"max {max(latencies):.2f}s"
        )
    print(f"Pinned rules retained: {len(pinned)}")
    for rule in pinned:
        print(f"  - {rule}")
    if checkpoints:
        last = checkpoints[-1][0]
        print(
            f"Last checkpoint: n={last.n} kind={last.kind} trigger={last.trigger} "
            f"{last.tokens_before:,} -> {last.tokens_after:,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
