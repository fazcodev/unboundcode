"""Agent Auth & Security Layer for UnboundCode.

Solves the core problem: autonomous agents need security guarantees.
People fear that:
1. Agents might execute harmful commands
2. Agents might exfiltrate sensitive data
3. Agents might make unauthorized changes
4. There's no audit trail of what agents did
5. There's no way to scope agent capabilities

This module provides:
- Capability-based security (agents get scoped tokens)
- Sandbox policies (file/network/exec boundaries)
- Audit logging (every action is recorded)
- Session auth for web dashboard
- Rate limiting
"""

from unboundcode.auth.capabilities import (
    Capability,
    CapabilityScope,
    CapabilitySet,
)
from unboundcode.auth.policy import (
    SandboxPolicy,
    PolicyEngine,
    PolicyViolation,
)
from unboundcode.auth.audit import (
    AuditLog,
    AuditEvent,
    AuditEventType,
)
from unboundcode.auth.session import (
    SessionManager,
    Session,
)
from unboundcode.auth.pact_identity import (
    PactIdentityManager,
    PactSessionInfo,
    PROFILE_CAPABILITIES,
)

__all__ = [
    "Capability",
    "CapabilityScope",
    "CapabilitySet",
    "SandboxPolicy",
    "PolicyEngine",
    "PolicyViolation",
    "AuditLog",
    "AuditEvent",
    "AuditEventType",
    "SessionManager",
    "Session",
    "PactIdentityManager",
    "PactSessionInfo",
    "PROFILE_CAPABILITIES",
]
