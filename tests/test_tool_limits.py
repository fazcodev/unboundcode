"""Per-result caps, truncation, and the per-turn total."""

from __future__ import annotations

import asyncio

from unboundcode.tools import limits
from unboundcode.tools.file import FileReadTool


def test_truncate_bytes_respects_code_points():
    text = "é" * 100
    cut, dropped = limits.truncate_bytes(text, 64)
    assert cut.startswith("é")
    assert "truncated" in cut
    assert len(cut.encode("utf-8")) <= 64
    assert dropped > 0
    assert "\ufffd" not in cut


def test_truncate_bytes_never_exceeds_a_tiny_cap():
    cut, dropped = limits.truncate_bytes("abcdef", 5)
    assert len(cut.encode("utf-8")) <= 5
    assert dropped == 6


def test_turn_budget_stub_keeps_touched_paths():
    budget = limits.TurnBudget(limit=10)
    output, hit = budget.consume("x" * 50, ["/tmp/a.py"])
    assert hit is True
    assert "/tmp/a.py" in output
    output, hit = budget.consume("more", ["/tmp/b.py"])
    assert hit is True
    assert "per-turn output budget" in output


def test_read_is_line_capped(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "big.txt"
    target.write_text("\n".join(f"line-{n}" for n in range(1, 2_501)) + "\n", encoding="utf-8")

    result = asyncio.run(FileReadTool().execute(path=str(target)))
    assert result.success
    assert len(result.output.splitlines()) == limits.READ_LINES
    assert result.metadata["truncated"] is True
    assert result.metadata["next_start_line"] == limits.READ_LINES + 1


def test_read_byte_cap_on_one_huge_line(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)
    executor.budget.limit = limits.MAX_RESULT_BYTES * 2
    target = tool_repo / "huge.txt"
    target.write_text("a" * (limits.READ_BYTES + 10_000), encoding="utf-8")

    result = asyncio.run(FileReadTool().execute(path=str(target)))
    assert result.success
    assert len(result.output.encode("utf-8")) <= limits.READ_BYTES + 64
    assert "truncated" in result.output
    assert result.metadata["truncated"] is True


def test_per_turn_budget_across_results(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)
    executor.budget.limit = 64
    first = tool_repo / "one.txt"
    second = tool_repo / "two.txt"
    first.write_text("a" * 100, encoding="utf-8")
    second.write_text("b" * 100, encoding="utf-8")

    async def run():
        one = await FileReadTool().execute(path=str(first))
        two = await FileReadTool().execute(path=str(second))
        return one, two

    one, two = asyncio.run(run())
    assert one.metadata.get("turn_budget_reached") is not True or two.metadata.get(
        "turn_budget_reached"
    )
    assert two.metadata.get("turn_budget_reached") is True
    assert "per-turn output budget" in two.output
    assert str(second) in two.output


def test_grep_stops_at_the_match_cap(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "matches.txt"
    target.write_text(
        "\n".join(f"match line {n}" for n in range(1, 251)) + "\n",
        encoding="utf-8",
    )
    from unboundcode.tools.file import FileGrepTool

    result = asyncio.run(
        FileGrepTool().execute(pattern="match", path=str(target))
    )
    assert result.success
    assert len(result.output.splitlines()) == limits.GREP_MATCHES
    assert result.metadata["truncated"] is True


def test_grep_caps_a_single_long_line(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "long-line.txt"
    target.write_text("match " + "x" * 2_000 + "\n", encoding="utf-8")
    from unboundcode.tools.file import FileGrepTool

    result = asyncio.run(
        FileGrepTool().execute(pattern="match", path=str(target))
    )
    assert result.success
    assert "truncated" in result.output
    assert len(result.output.encode("utf-8")) < 700


def test_result_cap_marks_truncated(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)
    executor.budget.limit = limits.MAX_RESULT_BYTES * 2
    target = tool_repo / "mid.txt"
    target.write_text("y" * (limits.MAX_RESULT_BYTES + 1_000), encoding="utf-8")

    result = asyncio.run(FileReadTool().execute(path=str(target)))
    assert result.success
    assert len(result.output.encode("utf-8")) <= limits.MAX_RESULT_BYTES + 64
    assert result.metadata["truncated"] is True
