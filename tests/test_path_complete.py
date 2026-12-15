"""@path completion for the idle prompt and the queue dock."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from unboundcode.agent import path_complete
from unboundcode.agent.chat_prompt import (
    PromptState,
    reduce_prompt_key,
    render_prompt,
)
from unboundcode.agent.path_complete import (
    accept_mention,
    filter_paths,
    mention_at,
    mention_suggestions,
    set_workspace_root,
)
from unboundcode.agent.prompt_queue import PromptQueue
from unboundcode.agent.queue_dock import QueueUIState, reduce_queue_key, render_dock


@pytest.fixture(autouse=True)
def _workspace(tmp_path: Path):
    (tmp_path / "src" / "util").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "src" / "util" / "helper.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "docs" / "readme.md").write_text("docs\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("root\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("secret\n", encoding="utf-8")
    (tmp_path / ".hidden.py").write_text("hidden\n", encoding="utf-8")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("x\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    set_workspace_root(tmp_path)
    yield tmp_path
    set_workspace_root(None)


def _type(text: str) -> PromptState:
    state = PromptState()
    for char in text:
        state = reduce_prompt_key(state, char)
    return state


def test_mention_at_requires_a_word_boundary() -> None:
    assert mention_at("read @src/ap", 12) == path_complete.Mention(5, 12, "src/ap")
    # An email address is not a mention, but punctuation may start one.
    assert mention_at("user@example.com", 10) is None
    assert mention_at("see (@src", 9) == path_complete.Mention(5, 9, "src")
    # The caret may sit inside the token; the whole token is replaced.
    mention = mention_at("read @src/app.py now", 12)
    assert mention is not None
    assert mention.start == 5
    assert mention.end == 16
    assert mention.query == "src/ap"
    assert mention_at("read @src ap", 12) is None


def test_index_lists_every_path_regardless_of_git_state(_workspace: Path) -> None:
    git_dir = _workspace / ".git"
    git_dir.mkdir()
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    paths = {entry.path for entry in filter_paths("")}
    assert {"src", "docs", "src/app.py", "src/util", "src/util/helper.py"} <= paths
    assert "README.md" in paths
    # Tracked, untracked, gitignored, and hidden files all appear.
    assert "ignored.txt" in paths
    assert ".hidden.py" in paths
    assert ".gitignore" in paths
    assert "node_modules/pkg/index.js" in paths
    # Git metadata is the only thing the palette skips.
    assert ".git" not in paths
    assert not any(path.startswith(".git/") for path in paths)


def test_mention_panel_uses_a_neutral_border() -> None:
    panel = path_complete.render_mention_panel(filter_paths("src"), 0)
    assert panel.border_style == "grey50"


def test_prefix_and_basename_matches_rank_first() -> None:
    assert filter_paths("app")[0].path == "src/app.py"
    assert filter_paths("helper")[0].path == "src/util/helper.py"
    # Directories match before their contents at the same prefix.
    assert filter_paths("src")[0].path == "src"


def test_file_insertion_does_not_double_an_existing_space() -> None:
    text = "read @REA now"
    mention = mention_at(text, 9)
    assert mention is not None
    file = next(entry for entry in filter_paths("README") if entry.path == "README.md")
    completed, _ = accept_mention(text, mention, file)
    assert completed == "read @README.md now"


def test_directory_insertion_keeps_drilling_and_a_file_closes() -> None:
    text = "look at @sr"
    mention = mention_at(text, len(text))
    assert mention is not None
    directory = filter_paths("sr")[0]
    assert directory.is_dir
    drilled, caret = accept_mention(text, mention, directory)
    assert drilled == "look at @src/"
    assert caret == len(drilled)

    typed = drilled + "app"
    mention = mention_at(typed, len(typed))
    assert mention is not None
    file = next(entry for entry in filter_paths("src/app") if entry.path == "src/app.py")
    completed, caret = accept_mention(typed, mention, file)
    assert completed == "look at @src/app.py "
    assert caret == len(completed)


def test_prompt_tab_inserts_a_directory_then_enter_completes_a_file() -> None:
    state = _type("read @sr")
    assert "src" in [entry.path for entry in filter_paths("sr")]

    state = reduce_prompt_key(state, "tab")
    assert state.text == "read @src/"
    assert not state.done

    for char in "app":
        state = reduce_prompt_key(state, char)
    state = reduce_prompt_key(state, "enter")
    assert state.text == "read @src/app.py "
    assert not state.done

    state = reduce_prompt_key(state, "enter")
    assert state.done


def test_arrow_keys_move_the_mention_highlight() -> None:
    state = _type("read @")
    state = reduce_prompt_key(state, "down")
    assert state.mention_navigated
    assert state.mention_index == 1


def test_prompt_accepts_a_file_with_the_indexed_name() -> None:
    state = _type("see @REA")
    state = reduce_prompt_key(state, "enter")
    assert state.text == "see @README.md "
    assert not state.done


def test_dock_enter_embeds_a_path_and_does_not_queue() -> None:
    queue = PromptQueue()
    state = QueueUIState(draft="see @REA", caret=8)
    state = reduce_queue_key(state, queue, "enter")
    assert state.draft == "see @README.md "
    assert queue.count() == 0

    state = reduce_queue_key(state, queue, "enter")
    assert queue.count() == 1
    assert queue.snapshot()[0].text == "see @README.md "


def test_prompt_renders_the_path_palette() -> None:
    stream = StringIO()
    console = Console(file=stream, width=100, no_color=True)
    console.print(render_prompt(PromptState(text="see @sr", caret=7)))
    output = stream.getvalue()
    assert "Paths (" in output
    assert "src/" in output
    assert "Enter/Tab insert" in output


def test_dock_renders_the_path_palette_above_the_input() -> None:
    stream = StringIO()
    console = Console(file=stream, width=100, no_color=True)
    console.print(
        render_dock(QueueUIState(draft="see @sr", caret=7), PromptQueue(), width=100)
    )
    output = stream.getvalue()
    assert "Paths (" in output
    assert "src/" in output
    assert output.index("src/") < output.index("You (queued):")


def test_no_matches_still_shows_the_palette() -> None:
    assert mention_suggestions("see @zzz", 9) == []
    stream = StringIO()
    console = Console(file=stream, width=100, no_color=True)
    console.print(render_prompt(PromptState(text="see @zzz", caret=9)))
    assert "No matching path" in stream.getvalue()
