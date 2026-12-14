"""MCP (Model Context Protocol) API routes.

The dashboard only lists servers. Entries are added in the MCP config file and
confirmed at the terminal with `unboundcode mcp --confirm`, so the dashboard
never creates a command that could run.
"""

from fastapi import APIRouter, Depends

from unboundcode.auth.session import Session
from unboundcode.web.auth import require_dashboard_session

router = APIRouter()


@router.get("/mcp/servers")
async def list_mcp_servers(session: Session = Depends(require_dashboard_session)):
    """List configured MCP servers and whether each one is confirmed."""
    del session
    from unboundcode.mcp import MCPClient, is_confirmed

    client = MCPClient()
    configs = client._load_config()

    return {
        "servers": [
            {
                "name": name,
                "command": config.command,
                "args": config.args,
                "confirmed": is_confirmed(name, config),
            }
            for name, config in configs.items()
        ],
        "config_path": str(client.config_path),
        "config_exists": client.config_path.exists(),
    }
