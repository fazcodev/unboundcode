"""Large pastes become small text files attached to the prompt box.

The draft holds a short placeholder token, while the full text lives in a
file under ``~/.unboundcode/pastes``. Sending expands the token back to the
full text, so the model sees the same prompt without the terminal redrawing
a huge draft on every key press.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Pasted blocks at or above this many characters are written to a file.
PASTE_ATTACHMENT_CHARS = 2000
# A paste that pushes the draft past this many characters also spills.
PASTE_DRAFT_CHARS = 4000


@dataclass(frozen=True, slots=True)
class PromptAttachment:
    token: str
    name: str
    path: str
    chars: int
    lines: int
    text: str = field(repr=False, compare=False)


def paste_directory() -> Path:
    return Path.home() / ".unboundcode" / "pastes"


def create_attachment(
    text: str,
    existing: tuple[PromptAttachment, ...] = (),
    directory: Path | None = None,
) -> PromptAttachment | None:
    """Write ``text`` to a small .txt file and return its attachment chip."""

    if not text:
        return None
    folder = directory if directory is not None else paste_directory()
    used = {item.name for item in existing}
    try:
        folder.mkdir(parents=True, exist_ok=True)
        index = 1
        while True:
            name = f"paste-{index}.txt"
            path = folder / name
            if name not in used and not path.exists():
                break
            index += 1
        path.write_text(text, encoding="utf-8")
    except OSError:
        return None
    return PromptAttachment(
        token=f"[paste {index}]",
        name=name,
        path=str(path),
        chars=len(text),
        lines=text.count("\n") + 1,
        text=text,
    )


def should_attach(pasted: str, current: str) -> bool:
    """True when a paste is large enough to keep out of the draft."""

    return (
        len(pasted) >= PASTE_ATTACHMENT_CHARS
        or len(current) + len(pasted) >= PASTE_DRAFT_CHARS
    )


def prune_attachments(
    text: str, attachments: tuple[PromptAttachment, ...]
) -> tuple[PromptAttachment, ...]:
    """Keep only attachments whose placeholder token is still in the draft."""

    if not attachments:
        return ()
    return tuple(item for item in attachments if item.token in text)


def expand_attachments(
    text: str, attachments: tuple[PromptAttachment, ...]
) -> str:
    """Replace placeholder tokens with the attached text."""

    expanded = text
    for item in attachments:
        if item.token in expanded:
            expanded = expanded.replace(item.token, item.text)
    return expanded


def attachment_summary(item: PromptAttachment) -> str:
    return f"📎 {item.name} · {item.chars:,} chars"


__all__ = [
    "PASTE_ATTACHMENT_CHARS",
    "PASTE_DRAFT_CHARS",
    "PromptAttachment",
    "attachment_summary",
    "create_attachment",
    "expand_attachments",
    "paste_directory",
    "prune_attachments",
    "should_attach",
]
