"""Tool-call validation and repair.

The executor owns the model-facing repair: malformed JSON, tool-name aliases,
argument aliases, and safe type coercion. The runtime then validates the
normalized payload. Repair never changes the meaning of a value.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


class InvalidToolArguments(Exception):
    """Raised when a call cannot be repaired into a valid shape."""


TOOL_ALIASES: dict[str, str] = {
    "read": "file_read",
    "readfile": "file_read",
    "read_file": "file_read",
    "fileread": "file_read",
    "write": "file_write",
    "write_file": "file_write",
    "writefile": "file_write",
    "filewrite": "file_write",
    "edit": "file_edit",
    "edit_file": "file_edit",
    "editfile": "file_edit",
    "str_replace": "file_edit",
    "strreplace": "file_edit",
    "replace": "file_edit",
    "grep": "file_grep",
    "search": "file_grep",
    "search_files": "file_grep",
    "glob": "file_glob",
    "find_files": "file_glob",
    "findfiles": "file_glob",
    "ls": "directory_list",
    "list_dir": "directory_list",
    "listdir": "directory_list",
    "list_directory": "directory_list",
    "bash": "bash_execute",
    "shell": "bash_execute",
    "run": "bash_execute",
    "execute": "bash_execute",
    "batch": "batch_read",
    "multi_read": "batch_read",
    "read_many": "batch_read",
    "process": "process_status",
    # No bare "stat" alias: it is ambiguous between file_stat and
    # process_status, and silently picking one sends the model to the
    # wrong tool. "file_info" is unambiguous.
    "file_info": "file_stat",
    "websearch": "web_search",
    "search_web": "web_search",
    "fetch": "web_fetch",
    "fetch_url": "web_fetch",
    "browser": "browser_tool",
    "remember": "memory_save",
}

ARGUMENT_ALIASES: dict[str, str] = {
    "file_path": "path",
    "filepath": "path",
    "filename": "path",
    "old_str": "old_content",
    "old_string": "old_content",
    "old": "old_content",
    "new_str": "new_content",
    "new_string": "new_content",
    "new": "new_content",
    "cmd": "command",
    "dir": "working_directory",
    "cwd": "working_directory",
    "line_start": "start_line",
    # No "offset" -> "start_line" alias: offset means byte/char/row offset
    # on the paging tools (git, web_fetch, memory_search, browser_read,
    # process_logs), and silently reinterpreting it as a line number on
    # file_read returned the wrong slice with no error. "line_start"
    # already covers the intended alias.
    "line_end": "end_line",
    "query": "pattern",
}

MAX_REPAIRS_PER_TURN = 3

_INT_RE = re.compile(r"^-?(?:0|[1-9]\d*)$")


def _key(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def canonical_tool_name(name: str, tool_names: set[str] | None = None) -> str | None:
    """Resolve a model-supplied tool name to the canonical name."""
    raw = name.strip()
    if tool_names and raw in tool_names:
        return raw
    key = _key(raw)
    if tool_names and key in tool_names:
        return key
    return TOOL_ALIASES.get(key)


def _strip_fences(text: str) -> str:
    text = text.strip()
    fence = re.match(r"^```(?:json|JSON)?\s*(.*?)```$", text, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return text


def _strip_comments(text: str) -> str:
    """Remove // and /* */ comments that are outside JSON strings."""
    out: list[str] = []
    index = 0
    in_string = False
    escaped = False
    while index < len(text):
        char = text[index]
        if in_string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < len(text) and text[index + 1] == "/":
            index += 2
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            continue
        if char == "/" and index + 1 < len(text) and text[index + 1] == "*":
            index += 2
            while index + 1 < len(text) and not (
                text[index] == "*" and text[index + 1] == "/"
            ):
                index += 1
            index += 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _escape_newlines(text: str) -> str:
    out: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
                out.append(char)
                continue
            if char == "\\":
                escaped = True
                out.append(char)
                continue
            if char == "\n":
                out.append("\\n")
                continue
            if char == "\r":
                out.append("\\r")
                continue
            if char == '"':
                in_string = False
            out.append(char)
        else:
            if char == '"':
                in_string = True
            out.append(char)
    return "".join(out)


def _close_unbalanced(text: str) -> str:
    opens = {"{": "}", "[": "]"}

    def scan(candidate: str) -> tuple[str, bool]:
        stack: list[str] = []
        in_string = False
        escaped = False
        for char in candidate:
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char in opens:
                stack.append(char)
            elif char in ("}", "]"):
                if not stack or opens[stack[-1]] != char:
                    return candidate, False
                stack.pop()
        if in_string:
            return candidate + '"', False
        if stack:
            return candidate + "".join(opens[ch] for ch in reversed(stack)), True
        return candidate, True

    return scan(text)[0]


def parse_arguments(raw: Any) -> dict[str, Any]:
    """Parse a model-supplied argument payload.

    Tries direct JSON, code fences, prose wrappers, trailing commas, comments,
    smart quotes, literal newlines, and one unbalanced closer before giving up.
    """
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    if not isinstance(raw, str):
        raise InvalidToolArguments(f"Arguments must be an object, got {type(raw).__name__}")

    text = raw.strip()
    if not text:
        return {}

    candidates: list[str] = []
    fenced = _strip_fences(text)
    candidates.append(fenced)

    start = fenced.find("{")
    end = fenced.rfind("}")
    if start != -1 and end > start:
        candidates.append(fenced[start : end + 1])

    # Try the payload verbatim first. The cleaning passes below are not
    # string-aware (the trailing-comma regex and smart-quote replacement
    # happily rewrite characters inside string values), so running them on
    # already-valid JSON could silently change a value's meaning — e.g.
    # {"command": "echo }"} losing its comma. Valid JSON must pass through
    # untouched; cleaning is only a fallback for payloads that fail as-is.
    verbatim: list[str] = list(candidates)

    cleaned: list[str] = []
    for candidate in candidates:
        candidate = candidate.replace("\u201c", '"').replace("\u201d", '"')
        candidate = candidate.replace("\u2018", "'").replace("\u2019", "'")
        candidate = _strip_comments(candidate)
        candidate = re.sub(r",(\s*[}\]])", r"\1", candidate)
        cleaned.append(candidate)
        cleaned.append(_escape_newlines(candidate))
        cleaned.append(_close_unbalanced(_escape_newlines(candidate)))

    last_error: Exception | None = None
    for candidate in verbatim + cleaned:
        try:
            parsed = json.loads(candidate)
        except Exception as error:  # noqa: BLE001 - collected for the final message
            last_error = error
            continue
        if isinstance(parsed, dict):
            return parsed
        raise InvalidToolArguments("Arguments must decode to a JSON object")

    raise InvalidToolArguments(f"Invalid JSON arguments: {last_error}")


def validate_arguments(
    args: dict[str, Any], schema: dict[str, Any]
) -> list[str]:
    """Validate normalized arguments against the tool's JSON Schema.

    Returns a list of human-readable problems (empty when valid). This runs
    after alias/coercion repair, so a remaining problem is a genuine model
    error the retry loop can correct. Only the subset of JSON Schema the
    built-in tools use is checked: required keys, primitive types, enums,
    and array item types.
    """
    problems: list[str] = []
    if not isinstance(schema, dict):
        return problems
    properties = schema.get("properties") or {}
    if not isinstance(properties, dict):
        properties = {}

    for key in schema.get("required") or []:
        if key not in args or args[key] is None:
            problems.append(f"missing required argument '{key}'")

    def _type_ok(value: Any, expected: Any) -> bool:
        # Union types ("type": ["integer", "string"] — memory ids) pass when
        # any member matches. Previously a list expected fell through to True
        # for every value, so garbage items reached the tool unchecked.
        if isinstance(expected, (list, tuple)):
            return any(_type_ok(value, member) for member in expected)
        if expected == "string":
            return isinstance(value, str)
        if expected == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if expected == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if expected == "boolean":
            return isinstance(value, bool)
        if expected == "array":
            return isinstance(value, list)
        if expected == "object":
            return isinstance(value, dict)
        return True

    for key, value in args.items():
        subschema = properties.get(key)
        if not isinstance(subschema, dict):
            continue
        if value is None:
            continue
        expected = subschema.get("type")
        if expected and not _type_ok(value, expected):
            problems.append(
                f"argument '{key}' must be of type {expected}, "
                f"got {type(value).__name__}"
            )
            continue
        enum = subschema.get("enum")
        if enum and value not in enum:
            problems.append(
                f"argument '{key}' must be one of {list(enum)}, got {value!r}"
            )
        # Declared numeric ranges (importance 1-5, confidence 0-1, depth 1-2)
        # were previously ignored, so out-of-range values reached the tool.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            minimum = subschema.get("minimum")
            maximum = subschema.get("maximum")
            if isinstance(minimum, (int, float)) and value < minimum:
                problems.append(
                    f"argument '{key}' must be at least {minimum}, got {value!r}"
                )
            if isinstance(maximum, (int, float)) and value > maximum:
                problems.append(
                    f"argument '{key}' must be at most {maximum}, got {value!r}"
                )
        if expected == "array" and isinstance(value, list):
            items = subschema.get("items")
            if isinstance(items, dict) and items.get("type"):
                item_type = items["type"]
                bad = [item for item in value if not _type_ok(item, item_type)]
                if bad:
                    problems.append(
                        f"argument '{key}' items must be of type {item_type}"
                    )
    return problems


def _type_matches(value: Any, expected: Any) -> bool:
    """Scalar mirror of the validator's type check (for union coercion)."""
    if isinstance(expected, (list, tuple)):
        return any(_type_matches(value, member) for member in expected)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def _coerce(value: Any, schema: dict[str, Any]) -> Any:
    expected = schema.get("type")
    if isinstance(expected, (list, tuple)):
        # Union types ("type": ["integer", "string"]): try each member in
        # order and keep the first coercion that changes the value's type
        # to match that member. Previously the list fell through every
        # branch, so "42" for a union id stayed a string while the
        # validator accepted it as an integer — coercer and validator
        # disagreed on the same schema.
        for member in expected:
            coerced = _coerce(value, {"type": member})
            if coerced is not value and _type_matches(coerced, member):
                return coerced
        return value
    if expected == "integer" and isinstance(value, str):
        stripped = value.strip()
        return int(stripped) if _INT_RE.match(stripped) else value
    if expected == "number" and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    if expected == "boolean" and isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "1"):
            return True
        if lowered in ("false", "no", "0"):
            return False
        return value
    if expected == "array" and not isinstance(value, list):
        if value is None:
            return []
        return [value]
    if expected == "object" and isinstance(value, str):
        try:
            decoded = json.loads(value)
            return decoded if isinstance(decoded, dict) else value
        except Exception:  # noqa: BLE001 - leave the value untouched
            return value
    if expected == "array" and isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            return [_coerce(item, items) for item in value]
    return value


def normalize_arguments(args: dict[str, Any], schema: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Apply argument aliases, coercion, and unknown-key removal.

    Aliases are scoped to the tool's schema. A name the tool defines itself is
    never treated as an alias: ``query`` is a real parameter of ``web_search``
    and ``memory_search``, while it is only a stand-in for ``pattern`` on grep.
    """
    repairs: list[str] = []
    normalized = dict(args)
    properties = schema.get("properties") or {}
    valid = set(properties) if isinstance(properties, dict) else set()

    for alias, canonical in ARGUMENT_ALIASES.items():
        if alias not in normalized or canonical in normalized:
            continue
        if alias in valid:
            continue
        if valid and canonical not in valid:
            continue
        normalized[canonical] = normalized.pop(alias)
        repairs.append(f"arg:{alias}->{canonical}")

    if isinstance(properties, dict) and properties:
        unknown = [key for key in normalized if key not in properties]
        for key in unknown:
            normalized.pop(key, None)
            repairs.append(f"drop:{key}")
        for key, subschema in properties.items():
            if key in normalized and isinstance(subschema, dict):
                coerced = _coerce(normalized[key], subschema)
                if coerced is not normalized[key] and coerced != normalized[key]:
                    normalized[key] = coerced
                    repairs.append(f"coerce:{key}")

    return normalized, repairs


def normalize_tool_call(
    name: str,
    args: dict[str, Any],
    tool_map: dict[str, Any],
) -> tuple[str, dict[str, Any], list[str]]:
    """Return (canonical name, normalized args, repair notes)."""
    if not isinstance(args, dict):
        raise InvalidToolArguments("Tool arguments must be an object")

    canonical = canonical_tool_name(name, set(tool_map))
    if not canonical:
        raise InvalidToolArguments(f"Unknown tool: {name}")
    if canonical not in tool_map:
        raise InvalidToolArguments(f"Unknown tool: {name}")

    repairs: list[str] = []
    if canonical != name:
        repairs.append(f"tool:{name}->{canonical}")

    tool = tool_map[canonical]
    schema = tool.parameters if hasattr(tool, "parameters") else {}
    normalized, arg_repairs = normalize_arguments(args, schema)
    return canonical, normalized, repairs + arg_repairs


def call_signature(arguments: dict[str, Any] | None) -> str:
    """Shape signature of a call: its sorted argument keys.

    Two calls to the same tool with *different* shapes (e.g. one missing
    ``path``, another with a mistyped ``pattern``) are different mistakes;
    keying failures by shape alone would let the second shape's first
    failure be blocked by the first shape's history. Values are never
    included — keys only, so signatures are safe to log.
    """
    if not arguments:
        return ""
    return ",".join(sorted(str(key) for key in arguments))


@dataclass
class RetryTracker:
    """Exactly one corrected retry per call shape, three repairs per turn."""

    repairs_this_turn: int = 0
    _validation_failures: dict[tuple[str, str], int] = field(default_factory=dict)

    @staticmethod
    def _key(tool_name: str, signature: str | None) -> tuple[str, str]:
        return (tool_name, signature or "")

    def begin_turn(self) -> None:
        self.repairs_this_turn = 0
        self._validation_failures.clear()

    def note_repairs(self, count: int) -> bool:
        """Record repairs. Returns False once the per-turn cap is exceeded."""
        self.repairs_this_turn += count
        return self.repairs_this_turn <= MAX_REPAIRS_PER_TURN

    def note_validation_failure(
        self, tool_name: str, signature: str | None = None
    ) -> bool:
        """Return True when this call shape may be corrected once more."""
        key = self._key(tool_name, signature)
        count = self._validation_failures.get(key, 0) + 1
        self._validation_failures[key] = count
        return count <= 1

    def is_blocked(self, tool_name: str, signature: str | None = None) -> bool:
        """True after the second validation failure for a call shape.

        The plan allows exactly one corrected retry. Once a call shape has
        failed validation twice, a third call with that shape must not
        execute; otherwise the model can keep retrying instead of the turn
        ending. A *different* shape gets its own single retry.
        """
        return self._validation_failures.get(self._key(tool_name, signature), 0) > 1

    def clear(self, tool_name: str, signature: str | None = None) -> None:
        self._validation_failures.pop(self._key(tool_name, signature), None)


def invalid_json_arguments(message: str) -> dict[str, Any]:
    """Marker payload used when the provider could not parse arguments."""
    return {"__invalid_json__": message}
