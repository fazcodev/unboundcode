"""Base tool interface for UnboundCode."""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ToolResult(BaseModel):
    """Result from a tool execution.

    ``metadata`` carries truncation state, hashes, touched paths, diffs, and
    status. Existing call sites that ignore it keep working.
    """

    success: bool
    output: str
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ensure_runtime_metadata(self) -> "ToolResult":
        """Every result carries the contract's path and truncation state."""
        self.metadata.setdefault("touched_paths", [])
        self.metadata.setdefault("truncated", False)
        return self


class Tool(ABC):
    """Base class for all tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique name of the tool."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Description of what the tool does."""
        pass

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """JSON Schema for the tool's parameters."""
        pass

    @property
    def requires_permission(self) -> bool:
        """Whether this tool requires user permission to execute."""
        return False

    @property
    def timeout_seconds(self) -> float | None:
        """Per-tool execution timeout. None uses the executor default."""
        return None

    @property
    def capabilities(self) -> list[Any]:
        """Capabilities this tool needs.

        Tools with action-dependent needs (Git) are resolved by the permission
        gate; everything else uses the central tool-to-capability map. An empty
        list is treated as deny.
        """
        from unboundcode.auth.capabilities import CapabilitySet

        return CapabilitySet.for_tool(self.name)

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with the given parameters.

        Args:
            **kwargs: Tool-specific parameters.

        Returns:
            ToolResult with success status and output.
        """
        pass

    def to_definition(self) -> dict[str, Any]:
        """Convert to a tool definition for the LLM."""
        from unboundcode.providers import ToolDefinition

        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )
