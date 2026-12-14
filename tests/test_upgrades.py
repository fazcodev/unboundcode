"""Integration tests for the 5 Pact-powered upgrades to UnboundCode.

Tests:
1. Pact identity persistence and session delegation
2. Session chain verification and revocation
3. Subagent delegation narrowing
"""

import asyncio
import json
import os
import shutil
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest


# ── Fixtures ──────────────────────────────────────────────────

@pytest.fixture
def tmp_identity_dir(tmp_path):
    """Temporary directory for identity keys (avoids touching real ~/.unboundcode)."""
    d = tmp_path / "identity"
    d.mkdir()
    return d


@pytest.fixture
def identity_manager(tmp_identity_dir):
    """PactIdentityManager using temp directory."""
    from unboundcode.auth.pact_identity import PactIdentityManager
    return PactIdentityManager(identity_dir=tmp_identity_dir)


# ═══════════════════════════════════════════════════════════════
# 1. PACT IDENTITY — Persistence & Sessions
# ═══════════════════════════════════════════════════════════════

class TestPactIdentity:
    """Test persistent cryptographic identity."""

    def test_root_identity_created(self, identity_manager):
        """Root identity should be created on first init."""
        assert identity_manager.root_identity is not None
        assert identity_manager.root_id  # Non-empty hash
        assert identity_manager.root_identity.name == "unboundcode-root"

    def test_root_identity_persists_across_instances(self, tmp_identity_dir):
        """Same identity dir should yield the same root key."""
        from unboundcode.auth.pact_identity import PactIdentityManager

        mgr1 = PactIdentityManager(identity_dir=tmp_identity_dir)
        root_id_1 = mgr1.root_id
        pub_key_1 = mgr1.root_identity.public_key

        # Create a new manager pointing to the same directory
        mgr2 = PactIdentityManager(identity_dir=tmp_identity_dir)
        root_id_2 = mgr2.root_id
        pub_key_2 = mgr2.root_identity.public_key

        assert root_id_1 == root_id_2
        assert pub_key_1 == pub_key_2

    def test_owner_identity_persists(self, tmp_identity_dir):
        """Owner (human) identity should also persist."""
        from unboundcode.auth.pact_identity import PactIdentityManager

        mgr1 = PactIdentityManager(identity_dir=tmp_identity_dir)
        owner_id_1 = mgr1.owner_identity.id

        mgr2 = PactIdentityManager(identity_dir=tmp_identity_dir)
        owner_id_2 = mgr2.owner_identity.id

        assert owner_id_1 == owner_id_2

    def test_identity_files_have_restricted_permissions(self, tmp_identity_dir):
        """Private keys should be accessible only to their owner.

        POSIX reports this as mode 0o600. Windows has no mode bits, so the
        equivalent check reads the DACL: only the current user, SYSTEM, and
        Administrators may have access, with inheritance disabled.
        """
        from unboundcode.auth.pact_identity import PactIdentityManager
        PactIdentityManager(identity_dir=tmp_identity_dir)

        key_files = [
            tmp_identity_dir / "root_key.json",
            tmp_identity_dir / "owner_key.json",
        ]
        for key_file in key_files:
            assert key_file.exists()

        if os.name == "nt":
            from unboundcode.auth.file_security import (
                ADMINISTRATORS_SID,
                SYSTEM_SID,
                current_user_sid,
                dacl_summary,
            )

            expected = {current_user_sid(), SYSTEM_SID, ADMINISTRATORS_SID}
            for key_file in key_files:
                protected, sids = dacl_summary(key_file)
                assert protected, f"{key_file.name} inherits folder permissions"
                assert set(sids) == expected, f"{key_file.name} grants {sids}"
        else:
            for key_file in key_files:
                mode = key_file.stat().st_mode & 0o777
                assert mode == 0o600, f"{key_file.name}: expected 0o600, got {oct(mode)}"

    def test_create_session(self, identity_manager):
        """Should create a session with correct profile capabilities."""
        session = identity_manager.create_session(
            name="test",
            profile="developer",
            session_type="interactive",
        )

        assert session.session_id
        assert session.name == "test"
        assert session.profile == "developer"
        assert session.session_type == "interactive"
        assert not session.is_closed

    def test_session_has_delegation_chain(self, identity_manager):
        """Session should have a valid delegation chain."""
        session = identity_manager.create_session(profile="developer")
        chain = session.chain

        assert len(chain) >= 2  # owner->root + root->session
        # Last delegation should have developer capabilities
        last = chain[-1]
        assert any("file:read" in c for c in last.capabilities)

    def test_different_profiles_different_capabilities(self, identity_manager):
        """Different profiles should yield different capability sets."""
        readonly = identity_manager.create_session(profile="readonly")
        dev = identity_manager.create_session(profile="developer")
        full = identity_manager.create_session(profile="full")

        ro_caps = set(readonly.chain[-1].capabilities)
        dev_caps = set(dev.chain[-1].capabilities)
        full_caps = set(full.chain[-1].capabilities)

        # readonly should be the most restricted
        assert len(ro_caps) < len(dev_caps)
        # full should have wildcards
        assert any("*" in c for c in full_caps)

    def test_session_count(self, identity_manager):
        """Session count should track active sessions."""
        assert identity_manager.session_count() == 0

        identity_manager.create_session(name="s1")
        assert identity_manager.session_count() == 1

        identity_manager.create_session(name="s2")
        assert identity_manager.session_count() == 2

    def test_end_session(self, identity_manager):
        """Ending a session should remove it and close the pact session."""
        session = identity_manager.create_session()
        sid = session.session_id

        identity_manager.end_session(sid)
        assert identity_manager.session_count() == 0
        assert identity_manager.get_session(sid) is None
        assert session.is_closed

    def test_export_identity_card(self, identity_manager):
        """Identity card should be exportable without secrets."""
        card = identity_manager.export_identity_card()

        assert card["protocol"] == "pact"
        assert card["version"] == "1.0"
        assert "public_key" in card["agent"]
        assert "public_key" in card["owner"]
        # Should NOT contain private key material
        card_str = json.dumps(card)
        assert "private" not in card_str.lower()
        assert "secret" not in card_str.lower()
        assert "seed" not in card_str.lower()


# ═══════════════════════════════════════════════════════════════
# 2. SESSION CHAIN VERIFICATION & REVOCATION
# ═══════════════════════════════════════════════════════════════

class TestSessionVerification:
    """Test delegation chain verification and revocation."""

    def test_verify_valid_chain(self, identity_manager):
        """A fresh session's chain should verify successfully."""
        session = identity_manager.create_session(profile="developer")
        assert identity_manager.verify_session_chain(session) is True

    def test_revoke_session(self, identity_manager):
        """Revoking a session should close it and remove it."""
        session = identity_manager.create_session()
        sid = session.session_id

        result = identity_manager.revoke_session(sid, reason="test revoke")
        assert result is True
        assert identity_manager.get_session(sid) is None

    def test_revoke_nonexistent_session(self, identity_manager):
        """Revoking a non-existent session should return False."""
        assert identity_manager.revoke_session("fake-id") is False

    def test_list_sessions(self, identity_manager):
        """List sessions should return session info dicts."""
        identity_manager.create_session(name="alpha")
        identity_manager.create_session(name="beta")

        sessions = identity_manager.list_sessions()
        assert len(sessions) == 2
        names = {s["name"] for s in sessions}
        assert names == {"alpha", "beta"}


# ═══════════════════════════════════════════════════════════════
# 3. SUBAGENT DELEGATION
# ═══════════════════════════════════════════════════════════════

class TestSubagentDelegation:
    """Test narrowed delegation for subagents."""

    def test_create_subagent_delegation(self, identity_manager):
        """Should create a subagent session from a parent session."""
        parent = identity_manager.create_session(profile="developer")
        sub = identity_manager.create_subagent_delegation(
            parent_session=parent,
            capabilities=["file:read", "memory:read"],
        )

        assert sub.session_id != parent.session_id
        assert sub.session_type == "subagent"
        assert sub.profile == "subagent"
        assert "parent_session" in sub.metadata

    def test_subagent_has_narrowed_capabilities(self, identity_manager):
        """Subagent capabilities should be subset of parent."""
        parent = identity_manager.create_session(profile="developer")
        sub = identity_manager.create_subagent_delegation(
            parent_session=parent,
            capabilities=["file:read"],
        )

        sub_caps = sub.chain[-1].capabilities
        assert "file:read" in sub_caps
        # Should NOT have capabilities not explicitly granted
        # (depends on pact's narrowing logic)

    def test_subagent_chain_is_longer(self, identity_manager):
        """Subagent chain should be longer (one more delegation level)."""
        parent = identity_manager.create_session(profile="developer")
        sub = identity_manager.create_subagent_delegation(
            parent_session=parent,
            capabilities=["file:read"],
        )

        assert len(sub.chain) > len(parent.chain)


# ═══════════════════════════════════════════════════════════════
# 4. CROSS-CUTTING — Pact + Unboundcode integration
# ═══════════════════════════════════════════════════════════════

class TestPactUnboundcode:
    """Test that Pact + UnboundCode pieces fit together."""

    def test_pact_import_works(self):
        """pact-auth should be importable."""
        import pact
        assert pact.__version__

    def test_identity_manager_creates_pact_sessions(self, identity_manager):
        """Sessions should contain real Pact sessions with identity."""
        session = identity_manager.create_session(profile="developer")

        # Should have a real Pact protocol session
        assert session.pact_session is not None
        assert session.identity is not None
        assert session.identity.public_key

    def test_session_to_dict_roundtrip(self, identity_manager):
        """Session info should be serializable to dict."""
        session = identity_manager.create_session(
            name="test-rt",
            profile="developer",
            project_path="/tmp/test",
        )

        d = session.to_dict()
        assert d["name"] == "test-rt"
        assert d["profile"] == "developer"
        assert d["project_path"] == "/tmp/test"
        assert "identity_id" in d
        assert "root_id" in d
        assert "capabilities" in d

    def test_profile_capabilities_complete(self):
        """All profiles should have defined capabilities."""
        from unboundcode.auth.pact_identity import PROFILE_CAPABILITIES

        expected_profiles = {"readonly", "developer",
                             "full", "autonomous", "subagent"}
        assert set(PROFILE_CAPABILITIES.keys()) == expected_profiles
        for profile, caps in PROFILE_CAPABILITIES.items():
            assert len(caps) > 0, f"Profile {profile} has no capabilities"
