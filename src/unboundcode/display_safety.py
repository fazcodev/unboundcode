"""Control-character checks and safe terminal display helpers.

Approval panels must never let a terminal escape hide part of a command.
Commands with control characters (other than tab/newline), DEL, or Unicode
format characters (category Cf, for example bidi overrides) are denied.
Other displayed arguments escape those characters visibly.
"""

from __future__ import annotations

import unicodedata


def has_unsafe_command_chars(text: str) -> bool:
    """True when a shell command contains hidden/control/direction chars."""

    for char in text:
        code = ord(char)
        if code == 127 or code < 32 and char not in ("\t", "\n"):
            return True
        if unicodedata.category(char) == "Cf":
            return True
    return False


def escape_display(text: str) -> str:
    """Escape control and format characters so they show as visible text."""

    parts: list[str] = []
    for char in text:
        code = ord(char)
        if char == "\n":
            parts.append(char)
        elif char == "\t":
            parts.append("\\t")
        elif code < 32 or code == 127:
            parts.append(f"\\x{code:02x}")
        elif unicodedata.category(char) == "Cf":
            if code <= 0xFFFF:
                parts.append(f"\\u{code:04x}")
            else:
                parts.append(f"\\U{code:08x}")
        elif code == 0x2028 or code == 0x2029:
            parts.append(f"\\u{code:04x}")
        else:
            parts.append(char)
    return "".join(parts)
