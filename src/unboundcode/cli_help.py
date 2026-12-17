"""Curated command reference for ``unboundcode --help`` and ``/help``.

The two pages share one source of truth so the terminal, the chat prompt, and
the docs cannot drift apart. Only commands a user can act on are listed; every
command still has its own generated ``--help`` for flags and defaults.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rich.console import Console, Group, RenderableType
from rich.table import Table
from rich.text import Text

from unboundcode import __version__

# A help page is shown by a surface, not printed into the chat transcript.
# The callback receives the page title and body and owns the placement.
ShowReference = Callable[[str, RenderableType], None]

# Slash commands handled locally by the interactive chat loop in cli.py.
SESSION_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/help", "Show this command list"),
    ("/clear", "Clear this session's conversation history"),
    (
        "/auto-approve",
        "\u26a0 Toggle running tool calls without permission prompts for this "
        "session; the list shows the current state",
    ),
    (
        "/compaction [focus|status|auto]",
        "Checkpoint the context now (focus text steers the summary), show "
        "token use and thresholds, or toggle auto-compaction for this session",
    ),
    ("/trust [on|off]", "Toggle folder trust for this project (loads its docs, skills, memory, hooks, and LSP)"),
    ("/permissions", "List or remove saved per-project shell prefix rules"),
    ("/sandbox [list|allow|allow-read] [path]", "Show or add OS sandbox path exceptions for this project"),
    ("/reveal-secrets [seconds]", "Show vendor secrets in model context briefly"),
    ("/allow <path>", "Allow a directory root (default: this project; --global for all sessions)"),
    ("/deny <glob>", "Deny a path or glob (default: this project; --global for all sessions)"),
    ("/unallow <path>", "Remove an allow entry (--global/--project selects the list)"),
    ("/undeny <glob>", "Remove a deny entry (--global/--project selects the list)"),
    ("/paths", "Show effective allow/deny path rules for this session"),
    ("/allow-domain <host>", "Allow a hostname or glob for web access (default: this project; --global for all sessions)"),
    ("/deny-domain <host>", "Deny a hostname or glob for web access (default: this project; --global for all sessions)"),
    ("/unallow-domain <host>", "Remove a domain allow entry (--global/--project selects the list)"),
    ("/undeny-domain <host>", "Remove a domain deny entry (--global/--project selects the list)"),
    ("/domains", "Show effective allow/deny domain rules for this session"),
    ("/status (alias /session)", "Session id, messages, routing, and memory brief (enhanced mode)"),
    (
        "/sessions",
        "Browse saved sessions grouped by project; Enter switches to the "
        "highlighted session, Del deletes it",
    ),
    ("/effort [level|default]", "Show or set reasoning effort; levels depend on the model"),
    (
        "/worktree on|off|status|sync|merge|resolve|abort",
        "Run this session in a hidden isolated workspace (internal branch, "
        "invisible in your repo) so parallel sessions never contend; merge "
        "back cleanly or review conflicts before anything lands in main",
    ),
    ("/provider", "Choose a provider (and enter a key if needed) without restarting"),
    ("/models", "Choose any model for the current provider; type to search or add a custom id"),
    ("/key", "Keep the current model but use the stored key or enter a different one"),
    ("/swarm <task>", "Plan, build, test, review, and merge a task across specialist agents"),
    (
        "/swarm-models",
        "Pick each swarm role's model and effort, let the planner choose, or disable roles",
    ),
    (
        "/attach <platform>",
        "Let Telegram or WhatsApp drive this session (--profile full|developer)",
    ),
    ("/attachments", "List chats attached to this session"),
    ("/detach", "End the active chat attachment"),
    (
        "/forget <uid> [--hard]",
        "Archive a memory fact; --hard deletes it, --global allows shared",
    ),
    (
        "/memory-models",
        "Global memory models & stages menu (decision, extraction, recall)",
    ),
    ("exit / quit", "End the session"),
)

# Ways to start or resume a session from the shell.
STARTUP_COMMANDS: tuple[tuple[str, str], ...] = (
    ("unboundcode", "Start interactive chat in this project"),
    ('unboundcode chat "task"', "Start a session with that task as the first message"),
    ('unboundcode chat "task" -H', "Run one task without prompts and exit"),
    ("unboundcode chat --session ID", "Resume a saved session"),
    ("-p, --provider NAME", "Override the provider"),
    ("-m, --model NAME", "Override the model"),
    ("-e, --effort LEVEL", "Start at a reasoning effort the model supports"),
    ("-i, --max-iterations N", "Cap tool-use iterations per request (0 = unlimited)"),
    ("chat -H, --headless", "One-shot run without prompts (CI/CD)"),
    ("chat -j, --json", "Machine-readable output"),
    ("--classic", "Use the classic agent (no v2 modules)"),
)

CLI_SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Start here",
        (
            ("setup", "Guided first run: provider, key, messaging, soul, daemon"),
            ("login", "Re-run provider key setup; change models in a session"),
            ("config --show", "Show the default provider and config location"),
            ("init [PATH]", "Create a project UNBOUNDCODE.md with commands and conventions"),
            ("scan", "Detect languages, frameworks, test/build commands, and layout"),
            ("--install-completion", "Add shell tab completion (--show-completion prints it)"),
        ),
    ),
    (
        "Tool output limits",
        (
            (
                "config --show-limits",
                "Show the per-result, per-turn, and hard limits",
            ),
            (
                "config --set-max-result-bytes",
                "Set the cap for one tool result (default 512KB)",
            ),
            (
                "config --set-max-turn-output-bytes",
                "Set the budget for all tool output in one turn (default 5MB)",
            ),
            (
                "config --set-max-turn-hard-bytes",
                "Set the hard maximum (default 10MB, ceiling 64MB)",
            ),
            (
                "UNBOUNDCODE_TOOLS__MAX_*_BYTES",
                "Set the same limits as env vars, in raw bytes",
            ),
        ),
    ),
    (
        "Chat & one-shot work",
        (
            ("unboundcode", "Start interactive chat in this project"),
            ('chat "task"', "Start a session with that task as the first message"),
            ('chat "task" -H', "One-shot: run one task without prompts and exit"),
            ('plan "task"', "Write a step-by-step TASK.md plan before coding"),
            ('arcane "task"', "Iterate autonomously until tests/lint pass or limits are hit"),
            ('background "task"', "Queue a task and return immediately"),
            ("jobs", "List or inspect background jobs"),
            (
                "sessions",
                "Browse saved sessions by project; Enter opens one",
            ),
        ),
    ),
    (
        "Automation & dashboard",
        (
            ("agent", "24/7 daemon: start, stop, status, task, soul, result, list"),
            ("web", "Launch the local web dashboard"),
            ("messaging", "Telegram/WhatsApp setup, pairing, and listening"),
        ),
    ),
    (
        "Memory & safety",
        (
            ("memory", "Status, facts, sync, promote, export/import, and prune"),
            ("checkpoint", "Inspect, restore, and prune file checkpoints"),
            ("worktree", "Inspect and remove managed git worktrees"),
        ),
    ),
    (
        "Extend",
        (
            ("skills", "List, run, or create reusable workflows (--list, --run, --create)"),
            ("plugins", "Manage UnboundCode plugins"),
            ("mcp", "Manage Model Context Protocol servers"),
        ),
    ),
    (
        "Diagnostics",
        (
            ("models", "Model quality tiers and availability"),
            ("usage", "Tokens, per-model spend, and budget"),
            ("tools", "Tool runtime and output limits"),
            ("version", "Print the UnboundCode version"),
        ),
    ),
)

RUNNING_COMMANDS: tuple[tuple[str, str], ...] = (
    ("type a prompt, Enter", "Queue it for the next safe model boundary"),
    ("/help, /status, /auto-approve", "Run it immediately, without queueing"),
    ("Alt+Q", "Open or close the queue panel"),
    ("↑ / ↓", "Select a queued prompt or the Clear row"),
    ("Delete", "Remove the selected prompt"),
    ("[ / ]", "Move the selected prompt up or down"),
    ("Enter on Clear, c", "Empty the queue"),
    ("Esc", "Cancel the running turn, close the queue, or clear the draft"),
)

# Keys and gestures handled by the idle input line itself.
PROMPT_SHORTCUTS: tuple[tuple[str, str], ...] = (
    ("type / or @", "List commands, or pick a file or directory to embed"),
    (
        "↑ / ↓",
        "Move through the suggestions, or scroll the rows of a long prompt",
    ),
    ("Tab / Enter", "Accept the highlighted suggestion, or send the line"),
    ("Esc", "Close the suggestions, or clear the draft"),
    ("Ctrl+A / Ctrl+E", "Jump to the start or end of the line (Home/End too)"),
    ("Ctrl+← / Ctrl+→", "Move by word (Alt+←/→ also works)"),
    ("Ctrl+Backspace / Ctrl+W", "Delete the word before the caret"),
    ("Ctrl+Delete", "Delete the word after the caret"),
    ("Ctrl+U / Ctrl+K", "Clear the line, or delete from the caret to the end"),
    ("Mouse", "Click to place the caret; drag to select and copy"),
    ("PgUp", "Review earlier messages in the scroll view; scroll down to return"),
    ("Wheel", "Scroll terminal history; a resumed session opens the scroll view"),
    ("Ctrl+C", "Cancel the running turn; at the prompt, leave the chat"),
)

CHAT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("-p, --provider NAME", "Override the provider"),
    ("-m, --model NAME", "Override the model"),
    ("-e, --effort LEVEL", "Reasoning effort; valid levels depend on the model"),
    ("-i, --max-iterations N", "Cap tool-use iterations per request (0 = unlimited)"),
    ("--session ID", "Resume a saved session (chat only)"),
    ("-H, --headless", "No prompts; for CI/CD (chat only)"),
    ("-j, --json", "Machine-readable output (chat only)"),
    ("--classic", "Use the classic agent (no v2 modules)"),
    ("-h, --help", "Show this reference (top level only)"),
)

EXAMPLES: tuple[str, ...] = (
    "unboundcode setup",
    'unboundcode chat "fix the failing tests"',
    'unboundcode chat "explain src/app.py" -H --json',
    'unboundcode arcane "make CI green" --max-iterations 20',
    "unboundcode --provider openai --model gpt-5.2 --effort high",
)


@dataclass(frozen=True)
class CommandDetails:
    """The full reference for one session command."""

    summary: str
    usage: tuple[str, ...]
    arguments: tuple[tuple[str, str], ...] = ()
    notes: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()


# Every session command has one detail page, reached with `/help <command>`
# or `/<command> help`. Keep the summaries aligned with SESSION_COMMANDS.
COMMAND_DETAILS: dict[str, CommandDetails] = {
    "/help": CommandDetails(
        summary="Show the command list, or the full reference for one command.",
        usage=("/help", "/help <command>", "/<command> help"),
        arguments=(
            (
                "<command>",
                "Any session command, with or without its leading slash: "
                "/help compaction and /help /compaction are the same page.",
            ),
        ),
        notes=(
            "Every slash command also accepts help as its argument, so "
            "/allow help opens the same page as /help allow.",
            "Help is read-only and runs immediately, even while a turn is "
            "working.",
        ),
        examples=("/help", "/help compaction", "/allow help"),
    ),
    "/clear": CommandDetails(
        summary="Start this session over with an empty conversation.",
        usage=("/clear",),
        notes=(
            "Clears the conversation history and resets the context gauge. The "
            "session id, provider, model, path rules, saved checkpoints, and "
            "the auto-approve switch stay.",
            "Can't run mid-turn: wait for the turn or press Esc to cancel it.",
        ),
        examples=("/clear",),
    ),
    "/auto-approve": CommandDetails(
        summary="Turn this session's tool-permission prompts on or off.",
        usage=("/auto-approve", "/auto-approve on", "/auto-approve off"),
        arguments=(
            (
                "on | off",
                "Set the switch explicitly. With no argument, toggles the "
                "current state.",
            ),
        ),
        notes=(
            "Alias: /autoapprove.",
            "Turning it on prints a critical warning: every tool call the "
            "current security profile allows then runs without asking, "
            "including file writes and deletes, shell commands, and git "
            "pushes.",
            "Capability and sandbox denials still apply, and irreversible "
            "actions (checkpoint restore, memory export/import, hard forget, "
            "global memory save) still ask for confirmation.",
            "Saved with this session: resuming it restores the switch. Never "
            "written to the global config, so a new session starts off.",
            "Runs immediately mid-turn and never touches the conversation.",
        ),
        examples=("/auto-approve", "/auto-approve off", "/autoapprove on"),
    ),
    "/trust": CommandDetails(
        summary="Trust or untrust this folder for project instructions.",
        usage=("/trust", "/trust on", "/trust off"),
        arguments=(
            (
                "on | off",
                "Set the state explicitly. With no argument, toggles the "
                "current state.",
            ),
        ),
        notes=(
            "A trusted folder loads its UNBOUNDCODE.md, project skills, "
            "repo memory, project hooks, and LSP servers. An untrusted "
            "folder loads none of those; the files stay readable with "
            "file_read at tool-output trust.",
            "Trust is recorded per folder in ~/.unboundcode/hook_trust.json "
            "and takes effect immediately, without a restart.",
            "Hooks keep a separate content fingerprint: editing a hook "
            "script needs one new confirmation even in a trusted folder.",
        ),
        examples=("/trust", "/trust on", "/trust off"),
    ),
    "/permissions": CommandDetails(
        summary="List or remove saved per-project shell prefix rules.",
        usage=("/permissions", "/permissions remove <n|prefix>"),
        arguments=(
            (
                "remove <n|prefix>",
                "Remove the rule by its 1-based number or exact prefix.",
            ),
        ),
        notes=(
            "Rules are saved when you answer 't' (yes to this command "
            "prefix) at a permission prompt, e.g. approving 'npm test' "
            "saves the 'npm test' prefix for this project.",
            "Only simple commands become rules; compound shell commands "
            "with metacharacters are never saved.",
        ),
        examples=("/permissions", "/permissions remove 1"),
    ),
    "/sandbox": CommandDetails(
        summary="Show or add OS sandbox path exceptions for this project.",
        usage=(
            "/sandbox",
            "/sandbox list",
            "/sandbox allow <path>",
            "/sandbox allow-read <path>",
        ),
        arguments=(
            (
                "allow <path>",
                "Allow read-write access to a path inside the shell sandbox.",
            ),
            (
                "allow-read <path>",
                "Allow read-only access to a path inside the shell sandbox.",
            ),
        ),
        notes=(
            "Rules are stored in ~/.unboundcode/sandbox.json for this "
            "project only and never in the repository.",
            "Without the OS sandbox backend (for example on Windows), the "
            "permission gate still applies to every command.",
        ),
        examples=("/sandbox", "/sandbox allow ~/cache", "/sandbox allow-read /data"),
    ),
    "/reveal-secrets": CommandDetails(
        summary="Temporarily show vendor secrets in model context.",
        usage=("/reveal-secrets", "/reveal-secrets <seconds>"),
        arguments=(
            (
                "<seconds>",
                "How long to keep context redaction off (default 60).",
            ),
        ),
        notes=(
            "Only high-confidence vendor keys are hidden from the model; "
            "storage and outbound redaction stay on the whole time.",
            "Turns itself off when the timer expires.",
        ),
        examples=("/reveal-secrets", "/reveal-secrets 30"),
    ),
    "/compaction": CommandDetails(
        summary=(
            "Checkpoint the context now, show token use and thresholds, or "
            "set auto-compaction."
        ),
        usage=(
            "/compaction",
            "/compaction <focus>",
            "/compaction status",
            "/compaction auto on|off",
            "/compaction auto <NN%>",
        ),
        arguments=(
            ("(none)", "Compact the context immediately, summarizing older messages."),
            (
                "<focus>",
                "Free text passed to the summarizer to steer what to keep, e.g. "
                "/compaction keep the auth refactor.",
            ),
            (
                "status",
                "Show the model window, current tokens, trigger, target, hard "
                "limit, auto-compaction state, checkpoints, and pinned rules.",
            ),
            (
                "auto on|off",
                "Enable or disable automatic compaction for this session.",
            ),
            (
                "auto <NN%>",
                "Set the provider-reported usage percentage (1-100) that "
                "triggers auto-compaction.",
            ),
        ),
        notes=(
            "Enhanced mode only; with --classic the command is refused.",
            "status reports the same anchored prompt size as the context gauge "
            "under the input line.",
            "Can't run mid-turn.",
        ),
        examples=(
            "/compaction",
            "/compaction status",
            "/compaction auto 70%",
            "/compaction keep the API changes",
        ),
    ),
    "/allow": CommandDetails(
        summary="Allow a directory root.",
        usage=("/allow <path> [--global|--project]",),
        arguments=(
            (
                "<path>",
                "Directory root to allow. Relative or absolute; ~ expands. "
                "Spaces can be typed unquoted; one pair of surrounding quotes "
                "is stripped. Stored as a resolved absolute path.",
            ),
            (
                "--project",
                "Store the entry in this project's allow list (the default).",
            ),
            (
                "--global",
                "Store it in the global list every session inherits.",
            ),
        ),
        notes=(
            "Saved to ~/.unboundcode/config.yaml and applied to the running "
            "session immediately.",
            "Built-in deny patterns (credentials, keys, .env) still apply on "
            "top of allow roots.",
            "With no allow roots at all, only the launch directory is allowed.",
        ),
        examples=("/allow ../shared-lib", "/allow C:/work/lib --global"),
    ),
    "/deny": CommandDetails(
        summary="Deny a path or glob.",
        usage=("/deny <glob> [--global|--project]",),
        arguments=(
            (
                "<glob>",
                "Path or glob to deny, stored exactly as typed (for example "
                "secrets/** or *.pem).",
            ),
            ("--project", "Store it in this project's deny list (the default)."),
            ("--global", "Store it in the global deny list for all sessions."),
        ),
        notes=(
            "Deny rules win over allow roots.",
            "Saved to ~/.unboundcode/config.yaml and active immediately.",
        ),
        examples=("/deny secrets/**", "/deny *.pem --global"),
    ),
    "/unallow": CommandDetails(
        summary="Remove an allow entry.",
        usage=("/unallow <path> [--global|--project]",),
        arguments=(
            (
                "<path>",
                "Allow root to remove. Matching tolerates slash direction and a "
                "trailing separator.",
            ),
            (
                "--project",
                "Remove from this project's list (the default).",
            ),
            ("--global", "Remove from the global list."),
        ),
        notes=(
            "Prints a notice when the entry is not present.",
            "Saved to ~/.unboundcode/config.yaml and active immediately.",
        ),
        examples=("/unallow ../shared-lib", "/unallow C:/work/lib --global"),
    ),
    "/undeny": CommandDetails(
        summary="Remove a deny entry.",
        usage=("/undeny <glob> [--global|--project]",),
        arguments=(
            ("<glob>", "Deny entry to remove, matched tolerantly as above."),
            ("--project", "Remove from this project's list (the default)."),
            ("--global", "Remove from the global list."),
        ),
        notes=(
            "Prints a notice when the entry is not present.",
            "Saved to ~/.unboundcode/config.yaml and active immediately.",
        ),
        examples=("/undeny secrets/**", "/undeny *.pem --global"),
    ),
    "/paths": CommandDetails(
        summary="Show the path allow/deny rules that apply to this session.",
        usage=("/paths",),
        notes=(
            "Lists global and this-project allow roots and deny entries.",
            "Built-in deny patterns for credentials, keys, and .env are not "
            "listed because they always apply.",
        ),
        examples=("/paths",),
    ),
    "/allow-domain": CommandDetails(
        summary="Allow a hostname or glob for web access.",
        usage=("/allow-domain <host> [--global|--project]",),
        arguments=(
            (
                "<host>",
                "Hostname or glob to allow (for example docs.python.org or "
                "*.githubusercontent.com). A full URL is accepted; only the "
                "hostname is stored. Matching is case-insensitive.",
            ),
            (
                "--project",
                "Store the entry in this project's allow list (the default).",
            ),
            (
                "--global",
                "Store it in the global list every session inherits.",
            ),
        ),
        notes=(
            "When any allow entries exist (global or this project), only "
            "matching hosts may be fetched; everything else is refused.",
            "Built-in deny patterns (*.internal, localhost, cloud metadata "
            "addresses) still apply on top of allow entries.",
            "Saved to ~/.unboundcode/config.yaml and applied immediately.",
        ),
        examples=(
            "/allow-domain docs.python.org",
            "/allow-domain *.githubusercontent.com --global",
        ),
    ),
    "/deny-domain": CommandDetails(
        summary="Deny a hostname or glob for web access.",
        usage=("/deny-domain <host> [--global|--project]",),
        arguments=(
            (
                "<host>",
                "Hostname or glob to deny, stored exactly as typed after "
                "normalization (for example tracker.example.com).",
            ),
            ("--project", "Store it in this project's deny list (the default)."),
            ("--global", "Store it in the global deny list for all sessions."),
        ),
        notes=(
            "Deny rules win over allow entries.",
            "Saved to ~/.unboundcode/config.yaml and active immediately.",
        ),
        examples=("/deny-domain tracker.example.com", "/deny-domain *.ads.example --global"),
    ),
    "/unallow-domain": CommandDetails(
        summary="Remove a domain allow entry.",
        usage=("/unallow-domain <host> [--global|--project]",),
        arguments=(
            (
                "<host>",
                "Allow entry to remove. Matching tolerates case, scheme, "
                "port, and a trailing dot.",
            ),
            (
                "--project",
                "Remove from this project's list (the default).",
            ),
            ("--global", "Remove from the global list."),
        ),
        notes=(
            "Prints a notice when the entry is not present.",
            "Saved to ~/.unboundcode/config.yaml and active immediately.",
        ),
        examples=("/unallow-domain docs.python.org", "/unallow-domain *.githubusercontent.com --global"),
    ),
    "/undeny-domain": CommandDetails(
        summary="Remove a domain deny entry.",
        usage=("/undeny-domain <host> [--global|--project]",),
        arguments=(
            ("<host>", "Deny entry to remove, matched tolerantly as above."),
            ("--project", "Remove from this project's list (the default)."),
            ("--global", "Remove from the global list."),
        ),
        notes=(
            "Prints a notice when the entry is not present.",
            "Saved to ~/.unboundcode/config.yaml and active immediately.",
        ),
        examples=("/undeny-domain tracker.example.com", "/undeny-domain *.ads.example --global"),
    ),
    "/domains": CommandDetails(
        summary="Show the domain allow/deny rules that apply to this session.",
        usage=("/domains",),
        notes=(
            "Lists global and this-project allow/deny entries.",
            "Built-in deny patterns (*.internal, localhost, metadata "
            "addresses) are not listed because they always apply.",
        ),
        examples=("/domains",),
    ),
    "/status": CommandDetails(
        summary=(
            "Show the session id, messages, routing, and memory brief as JSON."
        ),
        usage=("/status",),
        notes=(
            "Alias: /session.",
            "Enhanced mode only; the classic loop has no session summary to "
            "report.",
            "Read-only, so it runs immediately even while a turn is working.",
        ),
        examples=("/status", "/session"),
    ),
    "/sessions": CommandDetails(
        summary="Browse saved sessions grouped by project and switch to one.",
        usage=("/sessions",),
        notes=(
            "Up/Down select a session, Enter switches to it, Del deletes the "
            "highlighted session, and Esc closes the browser.",
            "Detach any active chat attachment first with /detach.",
            "Can't run mid-turn.",
        ),
        examples=("/sessions",),
    ),
    "/effort": CommandDetails(
        summary="Show or set the reasoning effort for the current model.",
        usage=("/effort", "/effort <level>", "/effort default"),
        arguments=(
            (
                "<level>",
                "One of the levels the current model supports: minimal, low, "
                "medium, high, xhigh, or max. Models expose different subsets.",
            ),
            (
                "default",
                "Send no effort parameter (the model's default). none and off "
                "are aliases.",
            ),
        ),
        notes=(
            "With no argument, opens an arrow-key picker with the current "
            "level marked.",
            "An unsupported level lists the levels this model does accept.",
            "Not every model supports effort selection.",
            "Can't change mid-turn.",
        ),
        examples=("/effort", "/effort high", "/effort default"),
    ),
    "/worktree": CommandDetails(
        summary=(
            "Toggle this session between your checkout (shared, the "
            "default) and a hidden isolated workspace on an internal "
            "branch that never appears in your repo. Isolated work "
            "merges back cleanly per turn; conflicts wait for your "
            "per-file decisions before anything lands in main."
        ),
        usage=(
            "/worktree",
            "/worktree status",
            "/worktree sync",
            "/worktree merge",
            "/worktree diff <path>",
            "/worktree approve-all",
            "/worktree reject-all",
            "/worktree discard-all",
            "/worktree resolve",
            "/worktree abort",
        ),
        arguments=(
            (
                "(none) / toggle / on / off",
                "Flip (or explicitly set) isolated mode. On provisions "
                "a hidden clone whose base snapshot includes your "
                "uncommitted changes and switches this same session "
                "into it — session, conversation, and memory are "
                "unchanged. Off merges back into main and returns to "
                "the shared checkout. The state is saved with the "
                "session, so a resumed session comes back in the mode "
                "it was left in.",
            ),
            (
                "status",
                "Show mode, internal branch, whether main moved since "
                "branching (with its changed files), the session's "
                "changed files, and any orphaned workspaces left by "
                "dead sessions.",
            ),
            (
                "sync",
                "Fold current main into the session branch when the "
                "two sides did not touch the same files; refuses on "
                "overlap (conflicts surface at merge-back instead).",
            ),
            (
                "merge [session-id]",
                "Attempt merge-back now. Unlike off, a conflict keeps "
                "the session isolated so you can keep working. With a "
                "session id, merges that orphan workspace instead "
                "(crash recovery).",
            ),
            (
                "diff <path>",
                "Open the navigable menu for one conflicted file: "
                "View its diffs, Approve (keep session version), or "
                "Reject (keep main version). Decisions persist "
                "across turns until applied.",
            ),
            (
                "approve-all | reject-all",
                "Decide every currently conflicted file at once: "
                "session version for approve-all, main version for "
                "reject-all. Decisions only — run resolve to apply.",
            ),
            (
                "discard-all",
                "Discard every change in this workspace and reset it "
                "to its base snapshot, staying isolated: committed "
                "turn work, uncommitted edits, and new files all go, "
                "immediately, with nothing left to resolve. Main is "
                "never touched. (abort goes further: it deletes the "
                "workspace and returns to shared mode.)",
            ),
            (
                "resolve",
                "Apply your per-file decisions: approved files take "
                "the session version, rejected files keep main, "
                "everything else merges cleanly. Refuses while any "
                "file is undecided and lists what is missing. Only "
                "valid after a conflict.",
            ),
            (
                "abort [session-id]",
                "Discard the workspace and its changes, returning to "
                "the shared checkout. With a session id, discards "
                "that orphan workspace instead.",
            ),
        ),
        notes=(
            "The internal branch (unboundcode/session-<id>) exists "
            "only inside the hidden workspace; your repo's branch "
            "list is untouched, and toggling never switches sessions.",
            "In isolated mode the agent cannot read or write main "
            "directly. Main changes are checked automatically during the "
            "turn and reported in the conversation; status and sync remain "
            "available to you, and merge-back applies results. Writes "
            "outside the workspace are refused.",
            "Clean merges apply automatically at each turn end and "
            "the session stays isolated. On conflict nothing is "
            "applied: review diffs, decide per file, then resolve.",
            "Submodule contents are provisioned and editable like "
            "the main repo; unreachable remotes stay empty and are "
            "reported in status.",
            "Launch flags: --worktree / --no-worktree, or set "
            "workspace.default_mode in config.",
            "Can't run mid-turn.",
        ),
        examples=(
            "/worktree",
            "/worktree status",
            "/worktree sync",
            "/worktree off",
        ),
    ),
    "/provider": CommandDetails(
        summary="Switch provider without restarting, choosing its key and model.",
        usage=("/provider", "/provider <name>", "/provider custom"),
        arguments=(
            (
                "<name>",
                "A configured provider name. With no argument, opens the "
                "provider menu.",
            ),
            (
                "custom",
                "Define an OpenAI-compatible provider (add is an alias).",
            ),
        ),
        notes=(
            "If the provider has no stored key you are prompted for one, then "
            "choose a model to finish the switch.",
            "The context gauge refreshes to the new provider's model window.",
            "Can't change mid-turn.",
        ),
        examples=("/provider", "/provider openrouter", "/provider custom"),
    ),
    "/models": CommandDetails(
        summary="Choose any model for the current provider.",
        usage=("/models", "/models <model-id>"),
        arguments=(
            (
                "<model-id>",
                "Model to use. With no argument, opens a type-to-search menu "
                "that also accepts a custom id.",
            ),
        ),
        notes=(
            "The pick is saved for the provider and auto-routing is paused so "
            "it sticks.",
            "The context gauge switches to the new model's window.",
            "Can't change mid-turn.",
        ),
        examples=("/models", "/models anthropic/claude-sonnet-4"),
    ),
    "/key": CommandDetails(
        summary=(
            "Keep the current model but use the stored key or enter a "
            "different one."
        ),
        usage=("/key",),
        notes=(
            "Prompts for the current provider's key. Choosing the stored key "
            "leaves the provider untouched.",
            "A new key is used for this session and saved for the next one.",
            "Can't change mid-turn.",
        ),
        examples=("/key",),
    ),
    "/swarm": CommandDetails(
        summary=(
            "Plan, build, test, review, and merge a task across specialist "
            "agents."
        ),
        usage=("/swarm <task>",),
        arguments=(
            (
                "<task>",
                "Free-text task for the swarm, e.g. add pagination to the "
                "users API.",
            ),
        ),
        notes=(
            "Uses the role models picked with /swarm-models; disabled roles "
            "are skipped and Best roles are resolved when the swarm starts.",
            "The swarm report is recorded against the session.",
            "Can't start mid-turn.",
        ),
        examples=("/swarm add pagination to the users API"),
    ),
    "/swarm-models": CommandDetails(
        summary=(
            "Pick each swarm role's model and effort, let the planner choose, "
            "or disable roles."
        ),
        usage=("/swarm-models",),
        notes=(
            "Pick a model and effort per role, mark a role Best so the planner "
            "resolves it at run time, or disable the role.",
            "Picks last for this chat session.",
            "Can't change mid-turn.",
        ),
        examples=("/swarm-models",),
    ),
    "/attach": CommandDetails(
        summary="Let Telegram or WhatsApp drive this session.",
        usage=("/attach <platform> [--profile full|developer]",),
        arguments=(
            ("<platform>", "telegram or whatsapp."),
            (
                "--profile",
                "full or developer. Default: developer.",
            ),
        ),
        notes=(
            "Prints a one-time code that expires in 10 minutes. Send "
            "/attach <code> from the chosen platform to connect.",
            "This terminal must stay open for the attachment to work.",
            "Attaching replaces any active attachment. /detach ends it.",
            "Can't change mid-turn.",
        ),
        examples=("/attach telegram", "/attach whatsapp --profile full"),
    ),
    "/attachments": CommandDetails(
        summary="List the chats attached to this session.",
        usage=("/attachments",),
        notes=("Shows each platform, chat id, and profile.",),
        examples=("/attachments",),
    ),
    "/detach": CommandDetails(
        summary="End the active chat attachment.",
        usage=("/detach",),
        notes=("Says so plainly when nothing is attached.",),
        examples=("/detach",),
    ),
    "/forget": CommandDetails(
        summary="Archive a memory fact, or delete it permanently with --hard.",
        usage=("/forget <uid> [--hard] [--global]",),
        arguments=(
            ("<uid>", "Id of the memory fact, as shown in the memory lists."),
            (
                "--hard",
                "Delete permanently after a confirmation. Without it the fact "
                "is archived and stops being recalled.",
            ),
            (
                "--global",
                "Allow acting on a shared fact.",
            ),
        ),
        notes=("Can't change memory mid-turn.",),
        examples=("/forget fact_12", "/forget fact_12 --hard"),
    ),
    "/memory-models": CommandDetails(
        summary=(
            "Tweak the global memory models and stages from inside a "
            "session: decision model/stages, extraction mode and light "
            "model, embedder, and ONNX reranker. (The relevance floor "
            "is automatic: on whenever no reranker is scoring.)"
        ),
        usage=(
            "/memory-models",
            "/memory-models status",
            "/memory-models extraction off|local|hosted [provider/model]",
            "/memory-models decision [test]",
        ),
        arguments=(
            (
                "(none) / menu",
                "Open the navigable menu: status header, then pickers "
                "for decision model & stages (the same menu as "
                "`unboundcode memory decide`), extraction mode, and "
                "recall models (embedder, ONNX reranker).",
            ),
            (
                "status",
                "Print the current global state without opening a menu.",
            ),
            (
                "extraction off|local|hosted [model]",
                "Set the global extraction mode; hosted asks for "
                "confirmation and validates the light model, exactly "
                "like `unboundcode memory extraction`.",
            ),
            (
                "decision [test]",
                "Open the decision-model menu, or run one test call "
                "with `decision test`.",
            ),
        ),
        notes=(
            "Every change is global (~/.unboundcode/config.yaml), "
            "shared by all projects and sessions — never session-only. "
            "Embedder/reranker changes apply to new sessions.",
            "Can't change memory models mid-turn.",
        ),
        examples=(
            "/memory-models",
            "/memory-models status",
            "/memory-models extraction hosted openrouter:openai/gpt-4o-mini",
        ),
    ),
    "exit": CommandDetails(
        summary="End the interactive session.",
        usage=("exit", "quit"),
        notes=(
            "These are typed without a leading slash.",
            "Mid-turn they are refused: press Esc to cancel the turn, then "
            "exit.",
        ),
        examples=("exit",),
    ),
}

# Old spellings resolve to the canonical detail page.
_ALIASES: dict[str, str] = {
    "/session": "/status",
    "/autoapprove": "/auto-approve",
    "quit": "exit",
}

_BARE_COMMANDS = frozenset({"exit", "quit"})


def resolve_command(name: str) -> str | None:
    """Return the canonical COMMAND_DETAILS key for *name*, or None."""

    key = name.strip().lower()
    if not key:
        return None
    if key not in _BARE_COMMANDS and not key.startswith("/"):
        key = "/" + key
    key = _ALIASES.get(key, key)
    return key if key in COMMAND_DETAILS else None


def command_help_request(text: str) -> str | None:
    """Return the command a line asks about, or None when it is not help.

    Recognizes both spellings: ``/help <command>`` and ``/<command> help``.
    A bare ``/help`` returns None because it shows the full command list.
    """

    parts = text.strip().split()
    if not parts:
        return None
    head = parts[0].lower()
    if head == "/help":
        return parts[1] if len(parts) > 1 else None
    if head.startswith("/") and len(parts) == 2 and parts[1].lower() == "help":
        return head
    return None


def command_help_page(
    name: str, *, auto_approve: bool | None = None
) -> tuple[str, RenderableType]:
    """Title and body for one command's reference page.

    One builder feeds both the printed page and the help box, so the two can
    never list different details. The box wraps this body in a border.
    """

    key = resolve_command(name)
    if key is None:
        body = Text(f"Unknown command: {name}", style="red")
        body.append(
            "\nType /help for the full list, or /help <command> for details.",
            style="dim",
        )
        return "Help", body

    details = COMMAND_DETAILS[key]
    parts: list[RenderableType] = [
        Text.assemble((key, "bold cyan"), (f"  {details.summary}", "")),
        Text(),
        Text("Usage", style="bold cyan"),
    ]
    for line in details.usage:
        parts.append(Text(f"  {line}", style="bold"))

    if details.arguments:
        parts.append(Text())
        parts.append(Text("Arguments", style="bold cyan"))
        table = Table(
            box=None, show_header=False, pad_edge=False, padding=(0, 2, 0, 0)
        )
        table.add_column("Argument", style="bold", width=22, no_wrap=True)
        table.add_column("Meaning", overflow="fold")
        for argument, meaning in details.arguments:
            table.add_row(Text(argument, style="bold"), Text(meaning))
        parts.append(table)

    if key == "/auto-approve" and auto_approve is not None:
        state = "ON" if auto_approve else "OFF"
        parts.append(Text(f"Currently {state} in this session.", style="yellow"))

    if details.notes:
        parts.append(Text())
        parts.append(Text("Notes", style="bold cyan"))
        for note in details.notes:
            parts.append(Text(f"  - {note}"))

    if details.examples:
        parts.append(Text())
        parts.append(Text("Examples", style="bold cyan"))
        for example in details.examples:
            parts.append(Text(f"  {example}", style="bold"))

    parts.append(Text())
    parts.append(
        Text(
            "Full list: /help   |   Shell commands: unboundcode --help",
            style="dim",
        )
    )
    return key, Group(*parts)


def print_command_help(
    console: Console, name: str, *, auto_approve: bool | None = None
) -> bool:
    """Print one command's full reference; False when it is unknown."""

    if resolve_command(name) is None:
        _title, body = command_help_page(name, auto_approve=auto_approve)
        console.print(body)
        return False
    _title, body = command_help_page(name, auto_approve=auto_approve)
    console.print()
    console.print(body)
    console.print()
    return True


def handle_command_help(
    text: str,
    console: Console,
    *,
    auto_approve: bool | None = None,
    show: ShowReference | None = None,
) -> bool:
    """Show a command's reference page when *text* asks for one.

    ``show`` places the page (the help box that stays until Esc). Without it
    the page prints straight to the console. Returns True when the line was a
    help request, including an unknown command, whose error page is shown.
    """

    target = command_help_request(text)
    if target is None:
        return False
    title, body = command_help_page(target, auto_approve=auto_approve)
    if show is not None:
        show(title, body)
    else:
        print_command_help(console, target, auto_approve=auto_approve)
    return True


# One shared width keeps every section's purpose column aligned.
_COMMAND_WIDTH = 34


def _section_table(rows: Sequence[tuple[str, str]]) -> Table:
    """One two-column command table; shared by print and the help box."""

    table = Table(box=None, show_header=False, pad_edge=False, padding=(0, 2, 0, 0))
    table.add_column("Command", style="bold", width=_COMMAND_WIDTH, no_wrap=True)
    table.add_column("Purpose", overflow="fold")
    for usage, purpose in rows:
        # Usage strings contain brackets ([--hard], [level|default]); render them
        # as plain text so Rich never mistakes them for markup tags.
        table.add_row(Text(usage, style="bold"), Text(purpose))
    return table


def _section(console: Console, title: str, rows: Sequence[tuple[str, str]]) -> None:
    """Print one heading and its two-column command table."""

    console.print()
    console.print(f"[bold cyan]{title}[/bold cyan]")
    console.print(_section_table(rows))


def session_help_page(
    *, auto_approve: bool | None = None
) -> tuple[str, RenderableType]:
    """Title and body for the ``/help`` session page."""

    rows = SESSION_COMMANDS
    if auto_approve is not None:
        state = "ON" if auto_approve else "OFF"
        rows = tuple(
            (usage, f"{purpose} (currently {state})")
            if usage == "/auto-approve"
            else (usage, purpose)
            for usage, purpose in SESSION_COMMANDS
        )
    parts: list[RenderableType] = [
        Text(
            "Type a message to chat; commands starting with / are handled locally.",
            style="dim",
        ),
        Text("Type @ in a prompt to pick a file or directory to embed.", style="dim"),
        Text(
            "Full details for one command: /help <command> "
            "(or /<command> help).",
            style="dim",
        ),
        Text(),
        Text("Typing a prompt", style="bold cyan"),
        _section_table(PROMPT_SHORTCUTS),
        Text(),
        Text("Session commands", style="bold cyan"),
        _section_table(rows),
        Text(),
        Text(
            "During a turn: /help, /help <command>, /status (/session), and "
            "/auto-approve run immediately; other commands say why they have "
            "to wait.",
            style="dim",
        ),
        Text(),
        Text("While a turn runs", style="bold cyan"),
        _section_table(RUNNING_COMMANDS),
        Text(),
        Text("Start or resume from a shell", style="bold cyan"),
        _section_table(STARTUP_COMMANDS),
        Text(),
        Text(
            "Tool output limits: unboundcode config --show-limits "
            "(or --set-max-result-bytes, --set-max-turn-output-bytes, "
            "--set-max-turn-hard-bytes)",
            style="dim",
        ),
        Text(
            "Full command list outside a session: unboundcode --help",
            style="dim",
        ),
        Text(
            "Details for one shell command: unboundcode <command> --help",
            style="dim",
        ),
    ]
    return "UnboundCode session help", Group(*parts)


def print_session_help(
    console: Console,
    *,
    auto_approve: bool | None = None,
    show: ShowReference | None = None,
) -> None:
    """Render the ``/help`` page shown inside an interactive session."""

    title, body = session_help_page(auto_approve=auto_approve)
    if show is not None:
        show(title, body)
        return
    console.print(f"[bold]{title}[/bold]")
    console.print(body)


def print_cli_help(console: Console) -> None:
    """Render the curated page for ``unboundcode --help``."""

    console.print(
        f"[bold]UnboundCode[/bold] [dim]{__version__}[/dim] - AI coding agent for your terminal"
    )
    console.print("[dim]Usage: unboundcode [OPTIONS] [COMMAND][/dim]")
    console.print("[dim]New here? Run: unboundcode setup[/dim]")
    for title, rows in CLI_SECTIONS:
        _section(console, title, rows)
    _section(console, "Chat options", CHAT_OPTIONS)
    console.print()
    console.print("[bold cyan]Examples[/bold cyan]")
    for example in EXAMPLES:
        console.print(Text(f"  {example}", style="bold"))
    console.print()
    console.print("[dim]Inside a session, type /help for session commands.[/dim]")
    console.print("[dim]Details for one command: unboundcode <command> --help[/dim]")
