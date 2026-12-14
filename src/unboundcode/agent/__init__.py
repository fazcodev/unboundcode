"""Agent module for UnboundCode.

Provides both the original AgentLoop and the enhanced EnhancedAgentLoop
with capability-based security, smart routing, and hierarchical memory.
"""

from unboundcode.agent.arcane import ArcaneMode, ArcaneResult
from unboundcode.agent.enhanced_loop import EnhancedAgentLoop
from unboundcode.agent.loop import AgentLoop
from unboundcode.runtime import AgentRuntime, build_agent_runtime, build_memory_service

__all__ = [
    "AgentLoop",
    "AgentRuntime",
    "EnhancedAgentLoop",
    "ArcaneMode",
    "ArcaneResult",
    "build_agent_runtime",
    "build_memory_service",
]
