"""UnboundCode - Open Source Autonomous AI Coding Agent.

Architecture v2 modules:
    - auth: Capability-based security, policy engine, audit logging
    - sessions: JSONL-based session persistence
    - context_engine: Bootstrap files, context pruning, compaction
    - routing: Smart model routing with cost optimization
    - heartbeat: Proactive agent task scheduling
    - memstore: Versioned fact memory with FTS and vector recall

Autonomous modules:
    - autonomous.daemon: 24/7 agent daemon with task queue
    - autonomous.swarm: Multi-agent swarm orchestrator
    - autonomous.discovery: Self-skill discovery engine
    - autonomous.intake: Task intake from files, webhooks, git hooks
"""

__version__ = "0.7.0"

__all__ = [
    "AgentRuntime",
    "__version__",
    "build_agent_runtime",
    "build_memory_service",
]


def __getattr__(name: str):
    """Keep the shared runtime importable without loading it for every CLI run."""

    if name in __all__:
        from unboundcode import runtime

        return getattr(runtime, name)
    raise AttributeError(name)
