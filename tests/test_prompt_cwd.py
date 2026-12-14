"""The system prompt's cwd must follow the executor's live working root.

Regression: in isolated-workspace mode tools write to the hidden clone
while the prompt still named the main checkout, so the model believed
its edits landed in main. The toggle itself never switches sessions —
session_key/conversation_id are untouched by workspace switches.
"""

from __future__ import annotations

from types import SimpleNamespace

from unboundcode.agent.enhanced_loop import EnhancedAgentLoop
from unboundcode.agent.loop import AgentLoop


def _cwd_of(loop: object) -> str:
    return loop._prompt_cwd()  # noqa: SLF001 - behavior under test


def test_prompt_cwd_prefers_executor_working_root() -> None:
    for cls in (EnhancedAgentLoop, AgentLoop):
        loop = object.__new__(cls)
        loop.project_path = "/main/checkout"  # type: ignore[attr-defined]
        loop.tool_executor = SimpleNamespace(working="/hidden/clone")  # type: ignore[attr-defined]
        assert _cwd_of(loop) == "/hidden/clone", cls.__name__


def test_prompt_cwd_falls_back_to_project_path() -> None:
    for cls in (EnhancedAgentLoop, AgentLoop):
        loop = object.__new__(cls)
        loop.project_path = "/main/checkout"  # type: ignore[attr-defined]
        loop.tool_executor = SimpleNamespace(working="")  # type: ignore[attr-defined]
        assert _cwd_of(loop) == "/main/checkout", cls.__name__
        loop.tool_executor = None  # type: ignore[attr-defined]
        assert _cwd_of(loop) == "/main/checkout", cls.__name__
