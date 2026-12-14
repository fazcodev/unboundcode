"""Web tools for UnboundCode.

``web_fetch`` treats every URL as untrusted input from the model:

- Only ``http``/``https`` schemes; embedded credentials are rejected.
- The hostname is resolved and **every** returned address must be public
  (private, loopback, link-local, reserved, and multicast ranges are
  rejected) — this stops DNS names that resolve to internal addresses and
  alternate IP spellings, which hostname-string matching cannot.
- The TCP connection is pinned to a validated IP while TLS keeps the real
  hostname for SNI and certificate verification (``asyncio.open_connection``
  with ``ssl=`` + ``server_hostname=``). That closes the DNS-rebinding
  TOCTOU gap without breaking CDN sites. httpx/httpcore 1.0 exposes no
  SNI-override or connect hook, so the fetch is done over asyncio streams
  with a small HTTP/1.1 reader (chunked + gzip/deflate decoding, hard byte
  cap) instead of rewriting the URL to an IP literal, which would break
  certificate verification.
- Redirects are followed manually, re-validating and re-pinning each hop.
- The body is streamed with a hard byte cap instead of being buffered
  whole; the existing offset paging still applies to the decoded text.

Local development servers can be opted in explicitly via
``security.allow_private_fetch_domains`` in config (exact hostnames or
``*.suffix`` patterns); everything else stays blocked.
"""

from __future__ import annotations

import asyncio
import gzip
import ipaddress
import re
import socket
import ssl
import zlib
from fnmatch import fnmatch
from typing import Any
from urllib.parse import quote_plus, urljoin, urlparse

from unboundcode.tools.base import Tool, ToolResult

_MAX_FETCH_BYTES = 8 * 1024 * 1024  # 8 MiB hard cap on the response body
_MAX_REDIRECTS = 5
_USER_AGENT = "Mozilla/5.0 (compatible; UnboundCode/1.0)"


def _private_fetch_allowed(hostname: str) -> bool:
    """True when the user opted this host into private-address fetching."""

    try:
        from unboundcode.config import get_settings

        patterns = getattr(
            get_settings().security, "allow_private_fetch_domains", []
        )
    except Exception:
        return False
    host = hostname.lower().rstrip(".")
    return any(fnmatch(host, str(p).lower().rstrip(".")) for p in patterns or [])


def _is_blocked_ip(ip_text: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_text)
    except ValueError:
        return True  # Unparseable address: fail closed.
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


async def _resolve_validated(hostname: str, port: int) -> str:
    """Resolve *hostname* and return one validated IP address.

    Every returned address must be public unless the user opted this host
    into private fetching. Raises ``ValueError`` with a user-facing reason.
    """

    allow_private = _private_fetch_allowed(hostname)
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError) as exc:
        raise ValueError(f"Cannot resolve host {hostname!r}: {exc}") from exc
    addresses = sorted({info[4][0] for info in infos})
    if not addresses:
        raise ValueError(f"Cannot resolve host {hostname!r}")

    if not allow_private:
        for addr in addresses:
            if _is_blocked_ip(addr):
                raise ValueError(
                    f"Refusing to fetch {hostname!r}: it resolves to a "
                    f"non-public address ({addr}). Private, loopback, and "
                    "link-local destinations are blocked; add the host to "
                    "security.allow_private_fetch_domains to opt in."
                )
    return addresses[0]


def _host_header(parsed: Any) -> str:
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if parsed.port and parsed.port not in (80, 443):
        return f"{host}:{parsed.port}"
    return host


async def _read_http11_response(
    reader: asyncio.StreamReader,
) -> tuple[int, dict[str, str], bytes]:
    """Read one HTTP/1.1 response (headers + body) from *reader*."""

    header_blob = bytearray()
    while b"\r\n\r\n" not in header_blob:
        chunk = await reader.read(65536)
        if not chunk:
            break
        header_blob.extend(chunk)
        if len(header_blob) > 64 * 1024:
            raise ValueError("Response headers too large")
    head, _, rest = bytes(header_blob).partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    try:
        status = int(lines[0].split()[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Malformed HTTP response: {lines[0]!r}") from exc
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()

    body = bytearray(rest)
    if headers.get("transfer-encoding", "").lower() == "chunked":
        body = bytearray(await _read_chunked(reader, bytes(body)))
    else:
        length = headers.get("content-length")
        if length is not None:
            need = int(length)
            if need > _MAX_FETCH_BYTES:
                raise ValueError("Response exceeded the fetch size limit")
            while len(body) < need:
                chunk = await reader.read(65536)
                if not chunk:
                    break
                body.extend(chunk)
            body = body[:need]
        else:
            while True:
                chunk = await reader.read(65536)
                if not chunk:
                    break
                body.extend(chunk)
                if len(body) > _MAX_FETCH_BYTES:
                    raise ValueError("Response exceeded the fetch size limit")
    if len(body) > _MAX_FETCH_BYTES:
        raise ValueError("Response exceeded the fetch size limit")

    encoding = headers.get("content-encoding", "").lower()
    if encoding == "gzip":
        body = bytearray(gzip.decompress(bytes(body)))
    elif encoding == "deflate":
        try:
            body = bytearray(zlib.decompress(bytes(body)))
        except zlib.error:
            body = bytearray(zlib.decompress(bytes(body), -zlib.MAX_WBITS))
    if len(body) > _MAX_FETCH_BYTES:
        raise ValueError("Response exceeded the fetch size limit")
    return status, headers, bytes(body)


async def _read_chunked(reader: asyncio.StreamReader, initial: bytes) -> bytes:
    buffer = bytearray(initial)
    out = bytearray()
    while True:
        while b"\r\n" not in buffer:
            chunk = await reader.read(65536)
            if not chunk:
                return bytes(out)
            buffer.extend(chunk)
        # partition() on bytes returns bytes parts; keep the tail a bytearray
        # so extend()/del below keep working (bytes is immutable).
        line, _, tail = bytes(buffer).partition(b"\r\n")
        buffer = bytearray(tail)
        try:
            size = int(line.strip().split(b";")[0], 16)
        except ValueError as exc:
            raise ValueError("Malformed chunked response") from exc
        if size == 0:
            return bytes(out)
        while len(buffer) < size + 2:
            chunk = await reader.read(65536)
            if not chunk:
                break
            buffer.extend(chunk)
        out.extend(buffer[:size])
        if len(out) > _MAX_FETCH_BYTES:
            raise ValueError("Response exceeded the fetch size limit")
        del buffer[: size + 2]


async def _pinned_get(
    pinned_ip: str, hostname: str, port: int, url: str
) -> tuple[int, dict[str, str], bytes]:
    """One HTTP/1.1 GET pinned to *pinned_ip*.

    For HTTPS the TLS handshake uses *hostname* for SNI and certificate
    verification while the TCP peer is the validated IP.
    """

    parsed = urlparse(url)
    is_https = parsed.scheme == "https"
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    if is_https:
        context = ssl.create_default_context()
        reader, writer = await asyncio.open_connection(
            pinned_ip, port, ssl=context, server_hostname=hostname
        )
    else:
        reader, writer = await asyncio.open_connection(pinned_ip, port)
    try:
        request_bytes = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {_host_header(parsed)}\r\n"
            f"User-Agent: {_USER_AGENT}\r\n"
            "Accept: */*\r\n"
            "Accept-Encoding: gzip, deflate\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("utf-8")
        writer.write(request_bytes)
        await writer.drain()
        return await _read_http11_response(reader)
    finally:
        try:
            writer.close()
        except Exception:
            pass


class WebFetchTool(Tool):
    """Fetch content from a URL."""

    @property
    def timeout_seconds(self) -> float | None:
        return 60.0

    @property
    def name(self) -> str:
        return "web_fetch"

    @property
    def description(self) -> str:
        return (
            "Fetch the content of a web page and return it as text. "
            "Useful for reading documentation, APIs, or any public web page. "
            "Long pages are paged: pass offset with the next value from a "
            "truncated result to continue where the previous call stopped."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to fetch",
                },
                "max_length": {
                    "type": "integer",
                    "description": "Maximum length of content to return (default 10000)",
                },
                "offset": {
                    "type": "integer",
                    "description": "Character offset into the fetched text "
                    "(default 0). Use the next offset from a truncated "
                    "result to fetch the remainder.",
                },
            },
            "required": ["url"],
        }

    async def execute(
        self, url: str, max_length: int = 10000, offset: int = 0, **kwargs: Any
    ) -> ToolResult:
        try:
            current_url = url
            for _hop in range(_MAX_REDIRECTS + 1):
                parsed = urlparse(current_url)
                if parsed.scheme not in ("http", "https"):
                    return ToolResult(
                        success=False,
                        output="",
                        error=f"Unsupported URL scheme: {parsed.scheme or '(none)'}",
                    )
                hostname = parsed.hostname
                if not hostname:
                    return ToolResult(
                        success=False, output="", error="URL has no host"
                    )
                if parsed.username or parsed.password:
                    return ToolResult(
                        success=False,
                        output="",
                        error="URLs with embedded credentials are not allowed",
                    )
                default_port = 443 if parsed.scheme == "https" else 80
                port = parsed.port or default_port
                pinned_ip = await _resolve_validated(hostname, port)
                status, headers, raw = await _pinned_get(
                    pinned_ip, hostname, port, current_url
                )

                if status in (301, 302, 303, 307, 308):
                    location = headers.get("location")
                    if not location:
                        return ToolResult(
                            success=False,
                            output="",
                            error="Redirect without a Location header",
                        )
                    current_url = urljoin(current_url, location)
                    continue
                if status >= 400:
                    return ToolResult(
                        success=False,
                        output="",
                        error=f"HTTP {status} when fetching {current_url}",
                    )

                content_type = headers.get("content-type", "")
                text_decoded = raw.decode("utf-8", errors="replace")
                if "text/html" in content_type:
                    text = self._html_to_text(text_decoded)
                else:
                    text = text_decoded

                # Page with offset instead of a dead-end cut: the same call
                # repeated must advance, not return the same prefix.
                start = max(0, int(offset or 0))
                window = text[start : start + max_length]
                end = start + len(window)
                truncated = end < len(text)
                if truncated:
                    window += (
                        f"\n\n[... {len(text) - end} more chars; "
                        f"call again with offset={end}]"
                    )

                return ToolResult(
                    success=True,
                    output=window,
                    metadata={
                        "truncated": truncated,
                        "next_offset": end if truncated else None,
                        "total_chars": len(text),
                    },
                )
            return ToolResult(
                success=False,
                output="",
                error=f"Too many redirects (limit {_MAX_REDIRECTS})",
            )

        except ValueError as e:
            return ToolResult(success=False, output="", error=str(e))
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))

    def _html_to_text(self, html: str) -> str:
        """Convert HTML to plain text."""
        # Remove script and style elements
        html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)

        # Remove HTML tags
        html = re.sub(r"<[^>]+>", " ", html)

        # Decode HTML entities
        html = html.replace("&nbsp;", " ")
        html = html.replace("&amp;", "&")
        html = html.replace("&lt;", "<")
        html = html.replace("&gt;", ">")
        html = html.replace("&quot;", '"')

        # Clean up whitespace
        html = re.sub(r"\s+", " ", html)
        html = "\n".join(line.strip() for line in html.split("\n") if line.strip())

        return html.strip()


class WebSearchTool(Tool):
    """Search the web using DuckDuckGo."""

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return (
            "Search the web for information. Returns a list of search results "
            "with titles, URLs, and snippets."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum length of content to return (default 5)",
                },
            },
            "required": ["query"],
        }

    async def execute(
        self, query: str, max_results: int = 5, **kwargs: Any
    ) -> ToolResult:
        try:
            import httpx

            # Use DuckDuckGo HTML search (no API key needed)
            url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"

            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.get(
                    url,
                    headers={
                        "User-Agent": "Mozilla/5.0 (compatible; UnboundCode/1.0)"
                    },
                )
                response.raise_for_status()
                html = response.text

            # Parse results from HTML
            results = self._parse_ddg_results(html, max_results)

            if not results:
                return ToolResult(
                    success=True,
                    output="No results found for the query.",
                )

            output_lines = [f"Search results for: {query}\n"]
            for i, result in enumerate(results, 1):
                output_lines.append(f"{i}. {result['title']}")
                output_lines.append(f"   {result['url']}")
                output_lines.append(f"   {result['snippet']}\n")

            return ToolResult(success=True, output="\n".join(output_lines))

        except ImportError:
            return ToolResult(
                success=False,
                output="",
                error="httpx library not installed. Run: pip install httpx",
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))

    def _parse_ddg_results(self, html: str, max_results: int) -> list[dict[str, str]]:
        """Parse DuckDuckGo HTML search results."""
        results = []

        # Find result blocks
        result_pattern = r'<a rel="nofollow" class="result__a" href="([^"]+)"[^>]*>(.+?)</a>'
        snippet_pattern = r'<a class="result__snippet"[^>]*>(.+?)</a>'

        urls = re.findall(result_pattern, html, re.DOTALL)
        snippets = re.findall(snippet_pattern, html, re.DOTALL)

        for i, (url, title) in enumerate(urls[:max_results]):
            # Clean up title
            title = re.sub(r"<[^>]+>", "", title).strip()

            # Get snippet if available (snippets may be fewer than urls)
            raw_snippet = snippets[i] if i < len(snippets) else ""
            snippet = re.sub(r"<[^>]+>", "", raw_snippet).strip()

            # DuckDuckGo uses redirect URLs, extract actual URL
            if "uddg=" in url:
                import urllib.parse
                parsed = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                if "uddg" in parsed:
                    url = parsed["uddg"][0]

            results.append({
                "title": title,
                "url": url,
                "snippet": snippet,
            })

        return results
