"""Plugins API routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()


@router.get("/plugins")
async def list_plugins():
    """List installed plugins."""
    from unboundcode.plugins import PluginManager
    
    plugin_manager = PluginManager()
    plugins = plugin_manager.load_all_plugins()
    
    return {
        "plugins": [
            {
                "name": p.name,
                "version": p.manifest.version,
                "description": p.manifest.description,
                "tools_count": len(p.tools),
                "hooks_count": len(p.hooks),
            }
            for p in plugins
        ],
        "plugins_dir": str(plugin_manager.plugins_dir),
    }


class CreatePluginRequest(BaseModel):
    """Request to create a new plugin."""
    name: str


@router.post("/plugins/create")
async def create_plugin(request: CreatePluginRequest):
    """Create a new plugin template."""
    import re

    from unboundcode.plugins import PluginManager, create_plugin_template

    name = request.name.strip() if request.name else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise HTTPException(
            status_code=400,
            detail=(
                "Plugin name must be 1-64 characters of letters, numbers, "
                "underscore, or hyphen"
            ),
        )

    plugin_manager = PluginManager()
    plugin_path = plugin_manager.plugins_dir / name
    root = plugin_manager.plugins_dir.resolve()
    try:
        plugin_path.resolve().relative_to(root)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Invalid plugin path") from error

    if plugin_path.exists():
        raise HTTPException(status_code=400, detail=f"Plugin '{name}' already exists")

    create_plugin_template(name, plugin_path)

    return {
        "success": True,
        "message": f"Plugin '{name}' created",
        "path": str(plugin_path),
    }


@router.get("/plugins/{name}")
async def get_plugin(name: str):
    """Get details about a specific plugin."""
    from unboundcode.plugins import PluginManager
    
    plugin_manager = PluginManager()
    plugins = plugin_manager.load_all_plugins()
    
    plugin = next((p for p in plugins if p.name == name), None)
    if not plugin:
        raise HTTPException(status_code=404, detail=f"Plugin '{name}' not found")
    
    return {
        "name": plugin.name,
        "version": plugin.manifest.version,
        "description": plugin.manifest.description,
        "tools": [{"name": t.__name__, "doc": t.__doc__} for t in plugin.tools],
        "hooks": list(plugin.hooks.keys()),
        "path": str(plugin.path),
    }
