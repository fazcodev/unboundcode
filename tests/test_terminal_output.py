"""The console file proxy that holds turn output during the history view."""

from __future__ import annotations

from io import StringIO

from unboundcode.agent.terminal_output import BufferedOutput


def test_buffered_output_holds_writes_until_drained() -> None:
    stream = StringIO()
    output = BufferedOutput(stream)

    output.write("hello ")
    output.write("world")

    assert stream.getvalue() == ""
    assert output.pending
    output.drain()
    assert stream.getvalue() == "hello world"
    assert not output.pending


def test_buffered_output_drops_the_oldest_text_past_the_limit() -> None:
    stream = StringIO()
    output = BufferedOutput(stream, limit=10)

    output.write("abcdefgh")
    output.write("ijklmnop")
    output.drain()

    text = stream.getvalue()
    assert "dropped" in text
    assert text.endswith("ijklmnop")
    assert "abcdefgh" not in text


def test_buffered_output_forwards_stream_attributes() -> None:
    stream = StringIO()
    output = BufferedOutput(stream)

    assert output.isatty() is False
    assert output.writable()
    assert output.encoding == getattr(stream, "encoding", "utf-8")
