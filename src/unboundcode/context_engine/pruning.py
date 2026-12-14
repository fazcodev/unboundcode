"""Trim oversized tool results before a request.

This is the cheap, always-safe layer: one tool result larger than the window
is cut to a head and a tail. Age-based and "aggressive" pruning are gone --
they truncated old user and assistant text before compaction could run and
destroyed verbatim user instructions. Compaction clears stale tool results in
memory instead, and it measures real tokens against the real window.
"""

from typing import Any

# 10K chars (~3K tokens) of a result is enough for the model to act on.
DEFAULT_TOOL_RESULT_MAX_CHARS = 10_000


class ContextPruner:
    """Trim each tool result to a bounded head plus tail.

    System, user, and assistant messages are never touched: a user
    instruction stays verbatim.
    """

    def __init__(
        self,
        tool_result_max_chars: int = DEFAULT_TOOL_RESULT_MAX_CHARS,
    ):
        self.tool_result_max_chars = tool_result_max_chars

    def _trim_content(self, content: str, max_chars: int) -> str:
        """Trim content to max_chars, keeping head + tail."""
        if not content or len(content) <= max_chars:
            return content

        head_size = int(max_chars * 0.6)
        tail_size = int(max_chars * 0.3)

        head = content[:head_size]
        tail = content[-tail_size:]

        trimmed = len(content) - head_size - tail_size
        return f"{head}\n\n... [{trimmed} chars trimmed] ...\n\n{tail}"

    def prune(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return a copy with oversized tool results trimmed."""
        if not messages:
            return messages
        return self._trim_tool_results(messages)

    def _trim_tool_results(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        result = []
        for msg in messages:
            if msg.get("role") == "tool":
                content = msg.get("content", "") or ""
                result.append(
                    {
                        **msg,
                        "content": self._trim_content(
                            content, self.tool_result_max_chars
                        ),
                    }
                )
            else:
                result.append(msg)
        return result
