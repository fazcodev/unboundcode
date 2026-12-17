"""Interactive decision-model menu for ``unboundcode memory decide`` (plan 13.2).

The reducer and renderer are separate from the terminal loop so the menu can
be tested without a TTY. Keys are read with the same decoder ``/swarm-models``
uses. Changes are held in memory until Done; Esc discards them after asking.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from unboundcode.memstore import decision_settings

MAIN_ROWS = ("model", "stages", "key", "test", "done")
STAGE_ROWS = ("candidate", "triage", "rerank")
MODEL_OPTIONS: tuple[tuple[str, str], ...] = (
    *decision_settings.DECISION_MODELS,
    ("", "Off"),
    ("__custom__", "Custom id"),
)
HINT_MAIN = "Up/Down: choose    Enter: open    Esc: discard and close"
HINT_MODEL = "Up/Down: choose    Enter: use it    Esc or Left: back"
HINT_STAGES = "Up/Down: choose    Enter: toggle    Esc or Left: back"
HINT_CONFIRM = "Enter: confirm    Esc: back"


@dataclass(slots=True)
class MenuState:
    model: str
    stages: set[str] = field(default_factory=set)
    row: int = 0
    screen: str = "main"
    model_index: int = 0
    stage_index: int = 0
    pending_model: str = ""
    message: str = ""
    done: bool = False
    cancelled: bool = False


def _wrap(index: int, length: int) -> int:
    return (index + 1) % max(1, length)


def _move(index: int, key: str, length: int) -> int:
    if key == "up":
        return (index - 1) % max(1, length)
    return _wrap(index, length)


def reduce_menu_key(state: MenuState, key: str) -> tuple[MenuState, str | None]:
    """Apply one key; return the new state and an action for the runner."""

    if key in ("interrupt", "ctrl_c"):
        return replace(state, cancelled=True), None
    if state.screen == "model":
        return _reduce_model(state, key)
    if state.screen == "stages":
        return _reduce_stages(state, key)
    if state.screen == "confirm":
        return _reduce_confirm(state, key)

    if key == "up" or key == "down":
        return replace(state, row=_move(state.row, key, len(MAIN_ROWS))), None
    if key == "esc":
        return replace(state, cancelled=True), None
    if key not in ("enter", "right"):
        return state, None
    row = MAIN_ROWS[state.row]
    if row == "model":
        current = next(
            (
                index
                for index, (value, _label) in enumerate(MODEL_OPTIONS)
                if value == state.model
            ),
            0,
        )
        return replace(state, screen="model", model_index=current), None
    if row == "stages":
        return replace(state, screen="stages", stage_index=0), None
    if row == "key":
        return state, "key"
    if row == "test":
        return state, "test"
    return replace(state, done=True), "save"


def _reduce_model(state: MenuState, key: str) -> tuple[MenuState, str | None]:
    if key == "up" or key == "down":
        return (
            replace(state, model_index=_move(state.model_index, key, len(MODEL_OPTIONS))),
            None,
        )
    if key in ("esc", "left"):
        return replace(state, screen="main"), None
    if key not in ("enter", "right"):
        return state, None
    value, label = MODEL_OPTIONS[state.model_index]
    if value == "__custom__":
        return state, "custom"
    if value == "":
        return (
            replace(
                state,
                model="",
                pending_model="",
                screen="main",
                message="Decision model off. Done saves the change.",
            ),
            None,
        )
    if value == state.model:
        return replace(state, screen="main", message=f"{label} is already selected."), None
    return (
        replace(state, pending_model=value, screen="confirm", message=""),
        None,
    )


def _reduce_confirm(state: MenuState, key: str) -> tuple[MenuState, str | None]:
    if key in ("esc", "left"):
        return replace(state, screen="main", pending_model=""), None
    if key not in ("enter", "right"):
        return state, None
    model = state.pending_model
    if not model:
        return replace(state, screen="main"), None
    return (
        replace(
            state,
            model=model,
            pending_model="",
            screen="main",
            message="Model staged. Done saves it.",
        ),
        None,
    )


def _reduce_stages(state: MenuState, key: str) -> tuple[MenuState, str | None]:
    if key == "up" or key == "down":
        return (
            replace(state, stage_index=_move(state.stage_index, key, len(STAGE_ROWS))),
            None,
        )
    if key in ("esc", "left"):
        return replace(state, screen="main"), None
    if key not in ("enter", "right"):
        return state, None
    stage = STAGE_ROWS[state.stage_index]
    if (
        stage == "rerank"
        and stage not in state.stages
        and not decision_settings.RERANK_EVAL_PASSED
    ):
        return (
            replace(
                state,
                message="Rerank needs the decision and rerank eval first.",
            ),
            None,
        )
    stages = set(state.stages)
    if stage in stages:
        stages.remove(stage)
        message = f"{stage} off. Done saves the change."
    else:
        if not state.model:
            return replace(state, message="Choose a decision model before stages."), None
        stages.add(stage)
        message = f"{stage} on. Done saves the change."
    return replace(state, stages=stages, message=message), None


def _stage_label(stages: set[str]) -> str:
    enabled = [name for name in STAGE_ROWS if name in stages]
    return ", ".join(enabled) or "none"


def _provider_label(model: str) -> str:
    parsed = decision_settings.decision.parse_model(model)
    if parsed is None:
        return "not configured"
    return parsed[0]


def _key_status(state: MenuState) -> str:
    if not state.model:
        return "no model selected"
    parsed = decision_settings.decision.parse_model(state.model)
    if parsed is None:
        return "invalid model id"
    try:
        from unboundcode.onboarding import load_credential

        return "set" if load_credential(parsed[0]) else "missing"
    except Exception:  # noqa: BLE001 - status never blocks the menu
        return "unknown"


def render_menu(state: MenuState, *, status: dict[str, Any] | None = None) -> Group:
    """Draw the status header and the current screen."""

    status = status or {}
    header = [
        Text("Decision model", style="bold"),
        Text(
            f"Model: {state.model or 'off'}  |  provider: "
            f"{_provider_label(state.model)}  |  key: {_key_status(state)}"
        ),
        Text(
            f"Stages: {_stage_label(state.stages)}  |  "
            f"cost today: ${float(status.get('cost_today_usd') or 0.0):.6f}"
        ),
    ]
    if state.model:
        header.append(
            Text(
                "Sends: candidate, neighbour, memory, and recent query text "
                f"to {_provider_label(state.model)} (secrets redacted)"
            )
        )
        light_model = (status.get("bypassed") or [""])[0]
        if light_model:
            header.append(
                Text(
                    f"Bypasses: the light model for decisions ({light_model} "
                    "still produces candidates)"
                )
            )
    else:
        header.append(Text("No memory text leaves this machine."))
    # Plan 13.2: the header always names the fallbacks that will run.
    header.append(
        Text(
            "Fallbacks: candidates -> deterministic gate, triage -> regex "
            "candidates, rerank -> ONNX or fused order"
        )
    )

    if state.screen == "model":
        body = _render_model_screen(state)
        hint = HINT_MODEL
    elif state.screen == "stages":
        body = _render_stage_screen(state)
        hint = HINT_STAGES
    elif state.screen == "confirm":
        body = _render_confirm_screen(state)
        hint = HINT_CONFIRM
    else:
        body = _render_main_screen(state)
        hint = HINT_MAIN

    return Group(
        *header,
        Panel(body, title="Memory decisions", border_style="cyan"),
        Text(hint, style="dim"),
        Text(state.message, style="green"),
    )


def _render_main_screen(state: MenuState) -> Table:
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(no_wrap=True)
    table.add_column(style="dim")
    values = {
        "model": (state.model or "Off", _provider_label(state.model)),
        "stages": (
            _stage_label(state.stages),
            "rerank needs eval" if not decision_settings.RERANK_EVAL_PASSED else "",
        ),
        "key": (_key_status(state), "stored in the credential store"),
        "test": ("Run one call", "same example as `decide test`"),
        "done": ("Save changes", "one config write"),
    }
    for index, row in enumerate(MAIN_ROWS):
        selected = index == state.row
        style = "reverse" if selected else ""
        value, note = values[row]
        table.add_row(
            Text(">" if selected else " ", style=style),
            Text(row.title(), style=style),
            Text(value, style=style),
            Text(note),
        )
    return table


def _render_model_screen(state: MenuState) -> Table:
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(no_wrap=True)
    table.add_column(style="dim")
    for index, (value, label) in enumerate(MODEL_OPTIONS):
        selected = index == state.model_index
        style = "reverse" if selected else ""
        note = ""
        if value == state.model:
            note = "(current)"
        elif value and value != "__custom__" and value == state.pending_model:
            note = "(staged)"
        table.add_row(
            Text(">" if selected else " ", style=style),
            Text(label, style=style),
            Text(note),
        )
    return table


def _render_stage_screen(state: MenuState) -> Table:
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(no_wrap=True)
    table.add_column(style="dim")
    notes = {
        "candidate": "ADD/NOOP/UPDATE/SUPERSEDE per candidate",
        "triage": "durable-only filter for regex candidates",
        "rerank": (
            "ready"
            if decision_settings.RERANK_EVAL_PASSED
            else "needs eval; cannot be enabled yet"
        ),
    }
    for index, stage in enumerate(STAGE_ROWS):
        selected = index == state.stage_index
        style = "reverse" if selected else ""
        mark = "[x]" if stage in state.stages else "[ ]"
        table.add_row(
            Text(">" if selected else " ", style=style),
            Text(f"{mark} {stage}", style=style),
            Text(notes[stage]),
        )
    return table


def _render_confirm_screen(state: MenuState) -> Group:
    label = next(
        (
            label
            for value, label in MODEL_OPTIONS
            if value == state.pending_model
        ),
        state.pending_model,
    )
    return Group(
        Text(f"Use {label} ({state.pending_model})?", style="bold"),
        Text(decision_settings.CONSENT_TEXT),
        Text(
            "Fallbacks: the deterministic gate for candidates, the regex path "
            "for triage, and the ONNX reranker or fused order for recall."
        ),
        Text("Enter confirms this choice; Esc returns without changing it.", style="dim"),
    )


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _prompt_key(console: Console, state: MenuState) -> MenuState:
    if not state.model:
        return replace(state, message="Choose a decision model first.")
    parsed = decision_settings.decision.parse_model(state.model)
    if parsed is None:
        return replace(state, message="The model id is not provider:model.")
    from rich.prompt import Prompt

    from unboundcode.onboarding import save_credential

    value = Prompt.ask(f"API key for {parsed[0]}", password=True)
    if not value:
        return replace(state, message="No key entered.")
    try:
        save_credential(parsed[0], value)
    except Exception as error:  # noqa: BLE001 - show the failure, keep editing
        return replace(state, message=f"Key not saved: {error}")
    return replace(state, message=f"Key saved for {parsed[0]}.")


def _prompt_custom(console: Console, state: MenuState) -> MenuState:
    from rich.prompt import Prompt

    value = Prompt.ask("Custom decision model (provider:model)").strip()
    parsed = decision_settings.decision.parse_model(value)
    if parsed is None:
        return replace(
            state,
            message="Use provider:model, for example openrouter:typesafe/jev-1.14",
        )
    if value == state.model:
        return replace(state, screen="main", message="That model is already selected.")
    return replace(
        state,
        pending_model=value,
        screen="confirm",
        message="",
    )


def _run_test(console: Console, state: MenuState) -> MenuState:
    if not state.model:
        return replace(state, message="Choose a decision model first.")
    try:
        result = decision_settings.test_call(model=state.model)
    except Exception as error:  # noqa: BLE001 - the menu reports the fallback
        reason = getattr(error, "reason", str(error))
        return replace(
            state,
            message=f"Test failed: {reason}. Candidates keep the deterministic fallback.",
        )
    return replace(
        state,
        message=(
            f"Test ok: P(durable)={result['probability']:.2f}, "
            f"{result['latency_ms']:.0f} ms, ${result['cost_usd']:.6f}"
        ),
    )


def run_decision_menu(console: Console) -> dict[str, Any]:
    """Run the menu, or print the status in a non-interactive shell."""

    status = decision_settings.view()
    state = MenuState(
        model=str(status["model"] or ""),
        stages=set(status["stages"]),
    )
    if not _interactive():
        console.print(render_menu(state, status=status))
        return status

    from unboundcode.agent.terminal_frame import suspended_frame

    initial = (state.model, set(state.stages))
    result: dict[str, Any] | None = None
    message = ""
    # Keep the Live menu, raw-key prompts, and confirmations on the frame's
    # screen while they run; print the final outcome after resume so it lands
    # in the chat instead of disappearing.
    with suspended_frame():
        while result is None:
            action: str | None = None
            while not state.done and not state.cancelled:
                with Live(
                    render_menu(state, status=status),
                    console=console,
                    auto_refresh=False,
                    transient=True,
                ) as live:
                    state, action = reduce_menu_key(state, _read_key())
                    live.update(render_menu(state, status=status), refresh=True)
                if action == "key":
                    state = _prompt_key(console, state)
                elif action == "custom":
                    state = _prompt_custom(console, state)
                elif action == "test":
                    state = _run_test(console, state)
            if state.done:
                try:
                    result = decision_settings.update(
                        state.model, sorted(state.stages), confirm_model=True
                    )
                except Exception as error:  # noqa: BLE001 - stay in the menu
                    state = replace(state, done=False, message=str(error))
                    continue
                message = (
                    f"Decision model: {result['model'] or 'off'} | "
                    f"stages {', '.join(result['stages']) or 'none'}"
                )
                break
            changed = (state.model, set(state.stages)) != initial
            if changed:
                from rich.prompt import Confirm

                if not Confirm.ask("Discard changes?", default=False):
                    state = replace(state, cancelled=False)
                    continue
                # A key is stored as soon as it is entered (Key row), so do not
                # claim that nothing was saved; only the model and stage changes
                # were discarded.
                message = "Unsaved model and stage changes were discarded."
            result = status
            break
    if message:
        console.print(message)
    return result if result is not None else status


def _read_key() -> str:
    from unboundcode.autonomous.swarm_picker import read_key

    return read_key()


__all__ = [
    "MenuState",
    "reduce_menu_key",
    "render_menu",
    "run_decision_menu",
]
