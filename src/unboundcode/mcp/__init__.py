"""MCP (Model Context Protocol) client for UnboundCode.

This module implements an MCP client that can connect to MCP servers
and expose their tools to the agent.
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner
from unboundcode.tools.base import Tool, ToolResult

logger = logging.getLogger(__name__)


class MCPServerConfig(BaseModel):
    """Configuration for an MCP server."""

    command: str
    args: list[str] = []
    env: dict[str, str] = {}


class MCPNotConfirmed(RuntimeError):
    """A stored MCP server has no confirmation for its current command."""

    code = "MCP_NOT_CONFIRMED"


def _confirmations_path() -> Path:
    return Path.home() / ".unboundcode" / "mcp_confirmations.json"


def command_fingerprint(config: MCPServerConfig) -> str:
    """Hash the exact command, args, and env a confirmation approves.

    Editing any of them changes the fingerprint, so the server must be
    confirmed again before it starts.
    """

    body = json.dumps(
        {
            "command": config.command,
            "args": list(config.args),
            "env": dict(sorted(config.env.items())),
        },
        sort_keys=True,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _read_confirmations() -> dict[str, str]:
    try:
        data = json.loads(_confirmations_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(name): str(value) for name, value in data.items()}


def _write_confirmations(values: dict[str, str]) -> None:
    path = _confirmations_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(path.parent)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(values, sort_keys=True), encoding="utf-8")
    restrict_to_owner(temporary)
    os.replace(temporary, path)


def is_confirmed(name: str, config: MCPServerConfig) -> bool:
    """True when the person confirmed this server's current command."""

    return _read_confirmations().get(name) == command_fingerprint(config)


def confirm_server(name: str, config: MCPServerConfig) -> None:
    """Record a confirmation for the exact command shown to the person."""

    values = _read_confirmations()
    values[name] = command_fingerprint(config)
    _write_confirmations(values)


def forget_confirmation(name: str) -> None:
    """Drop a confirmation so a removed and re-added server starts unconfirmed."""

    values = _read_confirmations()
    if values.pop(name, None) is not None:
        _write_confirmations(values)


_SERVER_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def add_server_entry(
    name: str, config: MCPServerConfig, path: Path | None = None
) -> None:
    """Add one server to the MCP config file. It stays unconfirmed until confirmed.

    Raises ValueError for a bad name, an empty command, or a name already in use.
    The file is rewritten, so comments in it are not kept.
    """

    import yaml

    if not _SERVER_NAME.fullmatch(name):
        raise ValueError(
            "The server name may use 1 to 64 letters, digits, '.', '_' or '-'."
        )
    if not config.command.strip():
        raise ValueError("A command is required.")
    file = path or MCPClient().config_path
    data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    servers = data.get("servers") or {}
    if name in servers:
        raise ValueError(f"A server named '{name}' already exists.")
    entry: dict[str, Any] = {"command": config.command, "args": list(config.args)}
    if config.env:
        entry["env"] = dict(config.env)
    servers[name] = entry
    data["servers"] = servers
    _write_mcp_config(file, data)
    forget_confirmation(name)


def remove_server_entry(name: str, path: Path | None = None) -> bool:
    """Remove one server from the MCP config file. Returns False if it was not there."""

    import yaml

    file = path or MCPClient().config_path
    if not file.exists():
        return False
    data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    servers = data.get("servers") or {}
    if name not in servers:
        return False
    del servers[name]
    data["servers"] = servers
    _write_mcp_config(file, data)
    forget_confirmation(name)
    return True


def _write_mcp_config(file: Path, data: dict[str, Any]) -> None:
    """Write the MCP config owner-only; it can carry server env secrets."""

    import yaml

    file.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(file.parent)
    temporary = file.with_name(f"{file.name}.tmp")
    temporary.write_text(
        yaml.safe_dump(data, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    restrict_to_owner(temporary)
    os.replace(temporary, file)


class MCPTool(Tool):
    """A tool exposed by an MCP server."""

    def __init__(
        self,
        tool_name: str,
        tool_description: str,
        tool_parameters: dict[str, Any],
        server_name: str,
        mcp_client: "MCPClient",
    ):
        self._name = tool_name
        self._description = tool_description
        self._parameters = tool_parameters
        self.server_name = server_name
        self.mcp_client = mcp_client

    @property
    def name(self) -> str:
        return f"mcp_{self.server_name}_{self._name}"

    @property
    def description(self) -> str:
        return f"[MCP:{self.server_name}] {self._description}"

    @property
    def parameters(self) -> dict[str, Any]:
        return self._parameters

    @property
    def requires_permission(self) -> bool:
        return True  # MCP tools always require permission

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the MCP tool by calling the server."""
        return await self.mcp_client.call_tool(
            self.server_name, self._name, kwargs
        )


@dataclass
class MCPServer:
    """An active MCP server connection."""

    name: str
    config: MCPServerConfig
    process: subprocess.Popen | None = None
    tools: list[MCPTool] = field(default_factory=list)
    resources: list[dict[str, Any]] = field(default_factory=list)


class MCPClient:
    """Client for connecting to MCP servers."""

    def __init__(self, config_path: Path | None = None):
        """Initialize the MCP client.

        Args:
            config_path: Path to MCP configuration file.
        """
        self.config_path = config_path or (Path.home() / ".unboundcode" / "mcp.yaml")
        self.servers: dict[str, MCPServer] = {}
        self._request_id = 0

    def _load_config(self) -> dict[str, MCPServerConfig]:
        """Load MCP server configurations."""
        if not self.config_path.exists():
            return {}

        with open(self.config_path) as f:
            config = yaml.safe_load(f) or {}

        servers = {}
        servers_config = config.get("servers") or {}
        for name, server_config in servers_config.items():
            servers[name] = MCPServerConfig(**server_config)

        return servers

    async def start_server(self, name: str, config: MCPServerConfig) -> MCPServer:
        """Start an MCP server.

        Args:
            name: Name of the server.
            config: Server configuration.

        Returns:
            MCPServer instance.

        Raises:
            MCPNotConfirmed: the person has not confirmed this exact command.
        """
        if not is_confirmed(name, config):
            raise MCPNotConfirmed(
                f"MCP server '{name}' is not confirmed for its current command; "
                f"run: unboundcode mcp --confirm {name}"
            )
        # Build environment with config env vars. Provider credentials are
        # removed even when the config names them explicitly: a tool server
        # must not be able to read a key the model may not see.
        from unboundcode.binaries import resolve_binary
        from unboundcode.provider_env import (
            expand_env,
            process_env,
            provider_env_vars,
        )

        env = process_env()
        blocked = provider_env_vars()
        for key, value in config.env.items():
            if key in blocked:
                continue
            # Expand against the scrubbed map, never the parent environment.
            env[key] = expand_env(value, env)

        # Start the server process; never resolve a planted workspace binary.
        resolved = resolve_binary(config.command, workspace=Path.cwd())
        if resolved is None:
            raise FileNotFoundError(
                f"MCP command '{config.command}' was not found in PATH"
            )
        # M4: warn when npx runs an unpinned package with -y/--yes.
        if os.path.basename(resolved).lower().startswith("npx") and any(
            flag in config.args for flag in ("-y", "--yes")
        ):
            for index, arg in enumerate(config.args):
                if arg in ("-y", "--yes") and index + 1 < len(config.args):
                    package = str(config.args[index + 1])
                    if package and not package.startswith("-"):
                        spec = package.rsplit("/", 1)[-1]
                        if "@" not in spec or spec.startswith("@"):
                            logger.warning(
                                "MCP server '%s' runs an unpinned npx package '%s'; pin an exact version",
                                name,
                                package,
                            )
        cmd = [resolved] + config.args
        process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

        server = MCPServer(name=name, config=config, process=process)

        # Initialize the connection
        await self._initialize_server(server)

        self.servers[name] = server
        return server

    async def _initialize_server(self, server: MCPServer) -> None:
        """Initialize connection with an MCP server."""
        # Send initialize request
        response = await self._send_request(
            server,
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "unboundcode",
                    "version": "0.1.0",
                },
            },
        )

        # List available tools
        tools_response = await self._send_request(server, "tools/list", {})
        
        if tools_response and "tools" in tools_response:
            for tool_data in tools_response["tools"]:
                tool = MCPTool(
                    tool_name=tool_data["name"],
                    tool_description=tool_data.get("description", ""),
                    tool_parameters=tool_data.get("inputSchema", {}),
                    server_name=server.name,
                    mcp_client=self,
                )
                server.tools.append(tool)

        # List available resources
        resources_response = await self._send_request(server, "resources/list", {})
        if resources_response and "resources" in resources_response:
            server.resources = resources_response["resources"]

    async def _send_request(
        self, server: MCPServer, method: str, params: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Send a JSON-RPC request to an MCP server.

        Args:
            server: The server to send to.
            method: The method name.
            params: Method parameters.

        Returns:
            Response result or None.
        """
        if not server.process or not server.process.stdin or not server.process.stdout:
            return None

        self._request_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": method,
            "params": params,
        }

        try:
            # Write request
            request_line = json.dumps(request) + "\n"
            server.process.stdin.write(request_line.encode())
            server.process.stdin.flush()

            # Read response
            response_line = server.process.stdout.readline()
            if response_line:
                response = json.loads(response_line.decode())
                return response.get("result")
        except Exception as e:
            print(f"MCP request error: {e}")

        return None

    async def call_tool(
        self, server_name: str, tool_name: str, arguments: dict[str, Any]
    ) -> ToolResult:
        """Call a tool on an MCP server.

        Args:
            server_name: Name of the server.
            tool_name: Name of the tool.
            arguments: Tool arguments.

        Returns:
            ToolResult with the output.
        """
        server = self.servers.get(server_name)
        if not server:
            return ToolResult(
                success=False,
                output="",
                error=f"MCP server '{server_name}' not found",
            )

        response = await self._send_request(
            server,
            "tools/call",
            {
                "name": tool_name,
                "arguments": arguments,
            },
        )

        if response:
            content = response.get("content", [])
            if content and isinstance(content, list):
                text_parts = [c.get("text", "") for c in content if c.get("type") == "text"]
                return ToolResult(success=True, output="\n".join(text_parts))
            return ToolResult(success=True, output=str(response))

        return ToolResult(
            success=False,
            output="",
            error="No response from MCP server",
        )

    async def connect_all(self) -> list[Tool]:
        """Connect to all configured MCP servers.

        Returns:
            List of tools from all servers.
        """
        configs = self._load_config()
        all_tools: list[Tool] = []

        for name, config in configs.items():
            try:
                server = await self.start_server(name, config)
                all_tools.extend(server.tools)
            except Exception as e:
                print(f"Failed to connect to MCP server '{name}': {e}")

        return all_tools

    def get_all_tools(self) -> list[Tool]:
        """Get all tools from connected servers.

        Returns:
            List of all MCP tools.
        """
        tools: list[Tool] = []
        for server in self.servers.values():
            tools.extend(server.tools)
        return tools

    async def disconnect_all(self) -> None:
        """Disconnect from all MCP servers."""
        for server in self.servers.values():
            if server.process:
                server.process.terminate()
                try:
                    server.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.process.kill()

        self.servers.clear()


def create_mcp_config_template() -> str:
    """Create a template MCP configuration file.

    Returns:
        YAML string with example configuration.
    """
    return """# MCP Server Configuration for UnboundCode
# Add your MCP servers here

# Pin an exact package version after the package name (for example pkg@1.2.3).
# Running `npx -y` without a version prints a warning and can run new code later.

servers:
  # GitHub MCP Server (requires GITHUB_TOKEN env var)
  # github:
  #   command: npx
  #   args: ["-y", "@modelcontextprotocol/server-github@1.2.3"]
  #   env:
  #     GITHUB_TOKEN: ${GITHUB_TOKEN}

  # Filesystem MCP Server
  # filesystem:
  #   command: npx
  #   args: ["-y", "@modelcontextprotocol/server-filesystem@1.2.3", "/path/to/allowed/dir"]

  # PostgreSQL MCP Server
  # postgres:
  #   command: npx
  #   args: ["-y", "@modelcontextprotocol/server-postgres@1.2.3"]
  #   env:
  #     DATABASE_URL: ${DATABASE_URL}
"""
