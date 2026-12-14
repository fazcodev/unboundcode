"""Pure terminal key decoding and UTF-8 handling."""

from __future__ import annotations

import os

import pytest

from unboundcode.agent.terminal_keys import (
    MOUSE_DISABLE,
    MOUSE_ENABLE,
    KeyReader,
    MouseEvent,
    PasteEvent,
    decode_mouse_sgr,
    decode_posix_key,
    decode_windows_key,
    mouse_from_console,
    normalize_paste,
)


def test_windows_arrows_and_extended_keys() -> None:
    assert decode_windows_key("\x00", "H") == "up"
    assert decode_windows_key("\xe0", "P") == "down"
    assert decode_windows_key("\x00", "K") == "left"
    assert decode_windows_key("\xe0", "M") == "right"
    assert decode_windows_key("\x00", "S") == "delete"
    assert decode_windows_key("\x00", "G") == "home"
    assert decode_windows_key("\xe0", "O") == "end"
    assert decode_windows_key("\x00", "I") == "pgup"
    assert decode_windows_key("\x00", "Q") == "pgdn"


def test_windows_control_keys_and_printables() -> None:
    assert decode_windows_key("\x03") == "interrupt"
    assert decode_windows_key("\x15") == "ctrl_u"
    assert decode_windows_key("\r") == "enter"
    assert decode_windows_key("\x7f") == "backspace"
    assert decode_windows_key("\x1b") == "esc"
    assert decode_windows_key("A") == "A"
    assert decode_windows_key(" ") == " "


def test_posix_sequences() -> None:
    assert decode_posix_key("\x1b[A") == "up"
    assert decode_posix_key("\x1bOB") == "down"
    assert decode_posix_key("\x1b[1;2A") == "shift_up"
    assert decode_posix_key("\x1b[1;2B") == "shift_down"
    assert decode_posix_key("\x1b[3~") == "delete"
    assert decode_posix_key("\x1b[H") == "home"
    assert decode_posix_key("\x1b[F") == "end"
    assert decode_posix_key("\x1b[4~") == "end"
    assert decode_posix_key("\x1b[5~") == "pgup"
    assert decode_posix_key("\x1b[6~") == "pgdn"


def test_posix_alt_letters_and_ctrl_q_is_inert() -> None:
    # Alt+Q toggles the queue panel; Ctrl+Q is no longer a shortcut.
    assert decode_posix_key("\x1bq") == "alt_q"
    assert decode_posix_key("\x1bQ") == "alt_q"
    assert decode_posix_key("\x11") == ""


def test_posix_control_keys() -> None:
    assert decode_posix_key("\x03") == "interrupt"
    assert decode_posix_key("\x15") == "ctrl_u"
    assert decode_posix_key("\r") == "enter"
    assert decode_posix_key("\x7f") == "backspace"
    assert decode_posix_key("\x1b") == "esc"
    assert decode_posix_key("\x01") == "ctrl_a"
    assert decode_posix_key("\x05") == "ctrl_e"
    assert decode_posix_key("\x17") == "ctrl_w"
    assert decode_posix_key("\x08") == "ctrl_backspace"


def test_posix_word_and_caret_sequences() -> None:
    assert decode_posix_key("\x1b[1;5D") == "ctrl_left"
    assert decode_posix_key("\x1b[1;5C") == "ctrl_right"
    assert decode_posix_key("\x1b[1;3D") == "alt_left"
    assert decode_posix_key("\x1b[3;5~") == "ctrl_delete"
    assert decode_posix_key("\x1b[127;5u") == "ctrl_backspace"


def test_sgr_mouse_reports() -> None:
    press = decode_posix_key("\x1b[<0;12;5M")
    assert press == MouseEvent("press", 12, 5, button=0)
    release = decode_posix_key("\x1b[<0;12;5m")
    assert release == MouseEvent("release", 12, 5, button=0)
    drag = decode_posix_key("\x1b[<32;13;5M")
    assert drag == MouseEvent("drag", 13, 5, button=0)
    wheel_up = decode_posix_key("\x1b[<64;12;5M")
    assert wheel_up == MouseEvent("wheel", 12, 5, wheel=1)
    wheel_down = decode_posix_key("\x1b[<65;12;5M")
    assert wheel_down == MouseEvent("wheel", 12, 5, wheel=-1)
    assert decode_mouse_sgr("\x1b[<0;1;1M") == MouseEvent("press", 1, 1)
    assert decode_mouse_sgr("not a mouse") is None


def test_windows_console_mouse_state_machine() -> None:
    event, buttons = mouse_from_console(1, 0, 4, 2, 0)
    assert event == MouseEvent("press", 4, 2, button=0)
    assert buttons == 1
    event, buttons = mouse_from_console(1, 1, 6, 2, buttons)
    assert event == MouseEvent("drag", 6, 2, button=0)
    event, buttons = mouse_from_console(0, 0, 6, 2, buttons)
    assert event == MouseEvent("release", 6, 2, button=0)
    assert buttons == 0
    event, _ = mouse_from_console(0x00010000, 4, 6, 2, 0)
    assert event == MouseEvent("wheel", 6, 2, wheel=1)


def test_windows_vt_mouse_reports_use_console_rows(monkeypatch) -> None:
    # VT reports count visible rows; the prompt block is anchored on the
    # console cursor row, which counts the whole buffer (scrollback included).
    reader = KeyReader()
    try:
        monkeypatch.setattr(reader, "_viewport_top", lambda: 40)
        monkeypatch.setattr(reader, "_cursor_row", lambda: 60)
        shifted = reader._windows_mouse(MouseEvent("wheel", 12, 5, wheel=1))
        assert shifted == MouseEvent("wheel", 12, 45, wheel=1, cursor_row=60)
    finally:
        reader.close()


def test_utf8_characters_survive_decoding() -> None:
    assert decode_posix_key("é") == "é"
    assert decode_posix_key("λ") == "λ"
    assert decode_posix_key("🧠") == "🧠"


def test_unknown_sequences_are_ignored() -> None:
    assert decode_posix_key("\x1b[99~") == ""
    assert decode_windows_key("\x00", "?") == ""


def test_close_swallows_termios_restore_errors(monkeypatch) -> None:
    import sys
    import types

    import unboundcode.agent.terminal_keys as terminal_keys

    calls: list[tuple[int, int, object]] = []

    class _TermiosError(Exception):
        pass

    fake_termios = types.ModuleType("termios")
    fake_termios.TCSADRAIN = 0
    fake_termios.error = _TermiosError

    def fail(fd: int, when: int, attrs: object) -> None:
        calls.append((fd, when, attrs))
        raise _TermiosError("restore failed")

    fake_termios.tcsetattr = fail
    monkeypatch.setitem(sys.modules, "termios", fake_termios)
    monkeypatch.setattr(
        terminal_keys, "os", types.SimpleNamespace(name="posix")
    )

    reader = KeyReader()
    reader._fd = 7
    reader._saved = ["saved"]
    reader.close()

    assert reader._closed
    assert calls == [(7, 0, ["saved"])]


@pytest.mark.skipif(os.name != "nt", reason="exercises the msvcrt reader")
def test_windows_reader_maps_alt_q(monkeypatch) -> None:
    import msvcrt

    import unboundcode.agent.terminal_keys as terminal_keys

    pending = ["q"]
    monkeypatch.setattr(msvcrt, "kbhit", lambda: bool(pending))
    monkeypatch.setattr(msvcrt, "getwch", lambda: pending.pop(0))
    monkeypatch.setattr(terminal_keys, "_windows_modifiers", lambda: (False, True))
    reader = KeyReader()
    try:
        assert reader.read(0.01) == "alt_q"
    finally:
        reader.close()


@pytest.mark.skipif(os.name != "nt", reason="exercises the msvcrt reader")
def test_windows_vt_reader_assembles_an_sgr_mouse(monkeypatch) -> None:
    import msvcrt

    pending = list("\x1b[<64;12;5M")
    monkeypatch.setattr(msvcrt, "kbhit", lambda: bool(pending))
    monkeypatch.setattr(msvcrt, "getwch", lambda: pending.pop(0))
    reader = KeyReader()
    reader._vt_input = True
    monkeypatch.setattr(reader, "_viewport_top", lambda: 0)
    monkeypatch.setattr(reader, "_cursor_row", lambda: 9)
    try:
        assert reader.read(0.01) == MouseEvent(
            "wheel", 12, 5, wheel=1, cursor_row=9
        )
    finally:
        reader.close()


@pytest.mark.skipif(os.name != "nt", reason="exercises the msvcrt reader")
def test_windows_vt_reader_keeps_typing_and_escape(monkeypatch) -> None:
    import msvcrt

    pending = list("h\x7f\x1b[A\x1b")
    monkeypatch.setattr(msvcrt, "kbhit", lambda: bool(pending))
    monkeypatch.setattr(msvcrt, "getwch", lambda: pending.pop(0))
    # The fake feeds keystrokes already buffered, which is what a paste looks
    # like; disable coalescing so each read still returns one decoded key.
    reader = KeyReader(paste=False)
    reader._vt_input = True
    monkeypatch.setattr(reader, "_viewport_top", lambda: 0)
    monkeypatch.setattr(reader, "_cursor_row", lambda: 9)
    try:
        assert reader.read(0.01) == "h"
        assert reader.read(0.01) == "backspace"
        assert reader.read(0.01) == "up"
        assert reader.read(0.01) == "esc"
    finally:
        reader.close()


@pytest.mark.skipif(os.name != "nt", reason="exercises the msvcrt reader")
def test_windows_reader_returns_named_keys(monkeypatch) -> None:
    import msvcrt

    pending = ["a", "\x00", "H", "\x03"]
    monkeypatch.setattr(msvcrt, "kbhit", lambda: bool(pending))
    monkeypatch.setattr(msvcrt, "getwch", lambda: pending.pop(0))
    reader = KeyReader(paste=False)
    try:
        assert reader.read(0.01) == "a"
        assert reader.read(0.01) == "up"
        assert reader.read(0.01) == "interrupt"
        assert reader.read(0.01) is None
    finally:
        reader.close()


def test_paste_line_endings_are_normalized() -> None:
    assert normalize_paste("a\r\nb\rc\nd") == "a\nb\nc\nd"
    assert normalize_paste("plain") == "plain"


@pytest.mark.skipif(os.name != "nt", reason="exercises the msvcrt reader")
def test_windows_vt_reader_collects_a_buffered_paste_into_text(monkeypatch) -> None:
    import msvcrt

    pending = list("one\r\ntwo\r")
    monkeypatch.setattr(msvcrt, "kbhit", lambda: bool(pending))
    monkeypatch.setattr(msvcrt, "getwch", lambda: pending.pop(0))
    reader = KeyReader()
    reader._vt_input = True
    try:
        # Every line break is data: a pasted block is one event, not a stream
        # of Enter presses that would submit or queue each line.
        assert reader.read(0.01) == PasteEvent("one\ntwo\n")
        assert not pending
    finally:
        reader.close()


@pytest.mark.skipif(os.name != "nt", reason="exercises the msvcrt reader")
def test_windows_vt_reader_decodes_a_bracketed_paste(monkeypatch) -> None:
    import msvcrt

    pending = list("\x1b[200~first\r\nsecond\x1b[201~")
    monkeypatch.setattr(msvcrt, "kbhit", lambda: bool(pending))
    monkeypatch.setattr(msvcrt, "getwch", lambda: pending.pop(0))
    reader = KeyReader()
    reader._vt_input = True
    try:
        assert reader.read(0.01) == PasteEvent("first\nsecond")
        assert not pending
    finally:
        reader.close()


def test_posix_reader_decodes_a_bracketed_paste(monkeypatch) -> None:
    import unboundcode.agent.terminal_keys as terminal_keys

    chunks = [bytes([byte]) for byte in b"\x1b[200~one\r\ntwo\x1b[201~"]
    monkeypatch.setattr(
        terminal_keys.select,
        "select",
        lambda read, _write, _error, _timeout: ([read[0]] if chunks else [], [], []),
    )
    monkeypatch.setattr(terminal_keys.os, "read", lambda _fd, _size: chunks.pop(0))
    reader = KeyReader()
    reader._fd = 3
    try:
        assert reader._read_posix(0.01) == PasteEvent("one\ntwo")
        assert not chunks
    finally:
        reader.close()


def test_release_mouse_hands_the_wheel_back_and_grab_mouse_retakes_it() -> None:
    class FakeStream:
        def __init__(self) -> None:
            self.written: list[str] = []

        def isatty(self) -> bool:
            return True

        def write(self, text: str) -> int:
            self.written.append(text)
            return len(text)

        def flush(self) -> None:
            return None

    output = FakeStream()
    reader = KeyReader(stream=FakeStream(), output=output)
    reader._vt_input = True
    reader._mouse_enabled = True

    assert reader.release_mouse()
    assert MOUSE_DISABLE in output.written
    assert not reader._mouse_enabled
    # Releasing twice is a no-op, so in-flight wheel reports cannot flip it.
    assert not reader.release_mouse()

    assert reader.grab_mouse()
    assert MOUSE_ENABLE in output.written
    assert reader._mouse_enabled
    assert not reader.grab_mouse()
