"""Tests for the decision-model integration (decision-model plan P1-P4)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

from unboundcode.cli import app
from unboundcode.config import MemoryConfig, Settings
from unboundcode.memstore import MemoryService, extract, rerank
from unboundcode.memstore.decision import (
    Answer,
    ChoiceQ,
    DecisionError,
    GeminiDecisions,
    NoulQ,
    OpenRouterDecisions,
    build_decision_client,
    probability_bands,
)
from unboundcode.memstore.extract import Candidate


@pytest.fixture
def config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(
        db_path=tmp_path / "memory_decision.db",
        storage="hybrid",
        embedder="none",
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    (path / "src").mkdir(parents=True)
    (path / "src" / "checks.py").write_text("CHECKS = []\n", encoding="utf-8")
    return path


@pytest.fixture
def service(config: MemoryConfig, project: Path):
    instance = MemoryService(config, project_path=project, worktree_path=project)
    yield instance
    instance.close()


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = Settings(memory=MemoryConfig())
    monkeypatch.setattr("unboundcode.config._settings", settings)
    return {"runner": CliRunner(), "settings": settings}


class FakeClient:
    name = "openrouter:test"
    billing_model = "openrouter/test"

    def __init__(self, factory=None, *, error: Exception | None = None):
        self.factory = factory
        self.error = error
        self.calls: list[tuple[dict, dict, float]] = []

    def decide(self, state, questions, *, timeout):
        self.calls.append((state, questions, timeout))
        if self.error is not None:
            raise self.error
        assert self.factory is not None
        return self.factory(state, questions)


def _answer(value: float | str, probabilities: dict[str, float], confidence: float) -> Answer:
    return Answer(value=value, probabilities=probabilities, confidence=confidence)


def _relation_factory(
    relation: str,
    probability: float,
    *,
    target: str = "n1",
    target_probability: float = 0.95,
):
    def factory(_state, _questions):
        return {
            "c1_relation": _answer(
                relation,
                {relation: probability, "new": 1.0 - probability},
                probability,
            ),
            "c1_target": _answer(
                target,
                {target: target_probability, "none": 1.0 - target_probability},
                target_probability,
            ),
        }

    return factory


def _pending_neighbour(service: MemoryService) -> int:
    saved = service.save(
        "The native extension needs --forked so the test suite can isolate it.",
        type="gotcha",
        subject="test suite",
        sources=["src/checks.py"],
        storage="user",
        status="pending",
        session_id="session-1",
    )
    return saved.fact.id


def _candidate() -> Candidate:
    return Candidate(
        type="gotcha",
        scope="project",
        subject="test suite",
        content="Run the tests with --forked because the native extension needs isolation.",
    )


def test_probability_bands_fall_back_on_unusable_thresholds() -> None:
    default = SimpleNamespace()
    assert probability_bands(default) == (0.55, 0.85)
    broken = SimpleNamespace(
        decision_review_threshold=float("nan"),
        decision_act_threshold=float("inf"),
    )
    assert probability_bands(broken) == (0.55, 0.85)
    reversed_bands = SimpleNamespace(
        decision_review_threshold=0.9,
        decision_act_threshold=0.2,
    )
    assert probability_bands(reversed_bands) == (0.2, 0.9)


# ── Mapping table (plan 4.4) ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("relation", "probability", "action"),
    [
        ("new", 0.95, "ADD"),
        ("same", 0.95, "NOOP"),
        ("refines", 0.95, "UPDATE"),
        ("replaces", 0.95, "SUPERSEDE"),
    ],
)
def test_act_band_mapping(
    service: MemoryService,
    relation: str,
    probability: float,
    action: str,
) -> None:
    target_id = _pending_neighbour(service)
    client = FakeClient(_relation_factory(relation, probability))
    outcome = extract.decide_with_decision_model(
        service,
        [_candidate()],
        client,
        act=0.85,
        review=0.55,
    )
    mapped = outcome.decisions[0]
    assert mapped["action"] == action
    assert (mapped["target_id"] == target_id) is (action != "ADD")


def test_review_band_adds_related_link(service: MemoryService) -> None:
    target_id = _pending_neighbour(service)
    # p * t = 0.7 * 0.9 = 0.63, inside [0.55, 0.85).
    client = FakeClient(
        _relation_factory("same", 0.7, target_probability=0.9)
    )
    outcome = extract.decide_with_decision_model(
        service, [_candidate()], client, act=0.85, review=0.55
    )
    mapped = outcome.decisions[0]
    assert mapped["action"] == "ADD"
    assert mapped["target_id"] is None
    assert mapped["related_to"] == target_id


def test_below_review_keeps_a_plain_add(service: MemoryService) -> None:
    _pending_neighbour(service)
    client = FakeClient(
        _relation_factory("replaces", 0.4, target_probability=0.9)
    )
    outcome = extract.decide_with_decision_model(
        service, [_candidate()], client, act=0.85, review=0.55
    )
    mapped = outcome.decisions[0]
    assert mapped["action"] == "ADD"
    assert mapped["target_id"] is None
    assert "related_to" not in mapped


def test_target_none_cannot_act(service: MemoryService) -> None:
    _pending_neighbour(service)
    client = FakeClient(_relation_factory("same", 0.99, target="none"))
    outcome = extract.decide_with_decision_model(
        service, [_candidate()], client, act=0.85, review=0.55
    )
    assert outcome.decisions[0]["action"] == "ADD"
    assert outcome.decisions[0]["target_id"] is None


def test_review_link_is_saved_on_the_pending_row(service: MemoryService) -> None:
    target_id = _pending_neighbour(service)
    client = FakeClient(
        _relation_factory("refines", 0.7, target_probability=0.9)
    )
    outcome = extract.decide_with_decision_model(
        service, [_candidate()], client, act=0.85, review=0.55
    )
    saved = extract.save_candidates(
        service,
        [_candidate()],
        session_id="session-2",
        decisions=outcome.decisions,
    )
    assert len(saved) == 1
    links = service.links(saved[0])
    assert any(
        int(link["target_id"]) == target_id and link["rel"] == "related_to"
        for link in links
    )


# ── Triage and fallback ─────────────────────────────────────────────────


def test_triage_drops_below_review_and_replaces_type_only_at_act(
    service: MemoryService,
) -> None:
    candidates = [
        Candidate(type="fact", scope="project", subject="noise", content="One off."),
        Candidate(type="fact", scope="project", subject="rule", content="Durable rule."),
        Candidate(type="fact", scope="project", subject="weak", content="Weak type."),
    ]

    def factory(_state, _questions):
        return {
            "c1_durable": _answer(0.2, {"yes": 0.2, "no": 0.8}, 0.8),
            "c1_type": _answer("convention", {"convention": 0.9}, 0.9),
            "c1_scope": _answer("global", {"global": 0.9}, 0.9),
            "c2_durable": _answer(0.9, {"yes": 0.9, "no": 0.1}, 0.9),
            "c2_type": _answer("convention", {"convention": 0.95}, 0.95),
            "c2_scope": _answer("global", {"global": 0.95}, 0.95),
            "c3_durable": _answer(0.9, {"yes": 0.9, "no": 0.1}, 0.9),
            "c3_type": _answer("preference", {"preference": 0.6}, 0.6),
            "c3_scope": _answer("file", {"file": 0.6}, 0.6),
        }

    outcome = extract.decide_with_decision_model(
        service,
        candidates,
        FakeClient(factory),
        act=0.85,
        review=0.55,
        triage=True,
        decide=False,
    )
    assert outcome.dropped == 1
    assert [candidate.subject for candidate in outcome.candidates] == ["rule", "weak"]
    assert outcome.candidates[0].type == "convention"
    assert outcome.candidates[0].scope == "global"
    # Below act the regex guess stays.
    assert outcome.candidates[1].type == "fact"
    assert outcome.candidates[1].scope == "project"
    assert outcome.decisions == {}


def test_failed_chunk_retries_singly_then_stops_at_the_call_ceiling(
    service: MemoryService,
) -> None:
    candidates = [
        Candidate(type="fact", scope="project", subject=f"s{i}", content=f"f{i}")
        for i in range(3)
    ]
    client = FakeClient(error=DecisionError("timeout", "decision call timed out"))
    outcome = extract.decide_with_decision_model(
        service,
        candidates,
        client,
        act=0.85,
        review=0.55,
        max_calls=2,
    )
    assert outcome.calls == 2
    assert outcome.fallback
    assert outcome.decisions == {}
    # Nothing is lost: every candidate stays for the deterministic ADD path.
    assert [candidate.subject for candidate in outcome.candidates or candidates] == [
        "s0",
        "s1",
        "s2",
    ]


def test_recovered_chunk_retry_is_not_a_fallback(service: MemoryService) -> None:
    candidates = [
        Candidate(type="fact", scope="project", subject=f"s{i}", content=f"f{i}")
        for i in range(2)
    ]

    class Recovering:
        name = "openrouter:test"

        def __init__(self) -> None:
            self.calls: list[int] = []

        def decide(self, state, questions, *, timeout):
            self.calls.append(len(state["candidates"]))
            if len(state["candidates"]) > 1:
                raise DecisionError("timeout", "decision call timed out")
            return _relation_factory("new", 0.95)(state, questions)

    client = Recovering()
    outcome = extract.decide_with_decision_model(
        service,
        candidates,
        client,
        act=0.85,
        review=0.55,
        max_calls=3,
    )
    assert client.calls == [2, 1, 1]
    assert outcome.calls == 3
    # The chunk failed, but both candidates got a decision on retry. Reporting
    # a fallback here would make the triage eval reject a clean pass.
    assert outcome.fallback is None
    assert sorted(outcome.decisions) == [0, 1]
    assert all(
        decision["action"] == "ADD" for decision in outcome.decisions.values()
    )


def test_triage_failure_keeps_the_regex_candidates(service: MemoryService) -> None:
    candidates = [Candidate(type="fact", scope="project", subject="s", content="c")]
    client = FakeClient(error=DecisionError("rate", "rate limited"))
    outcome = extract.decide_with_decision_model(
        service,
        candidates,
        client,
        act=0.85,
        review=0.55,
        triage=True,
    )
    assert outcome.candidates == candidates
    assert outcome.dropped == 0
    assert outcome.decisions == {}
    assert outcome.fallback == "rate limited"


# ── Reranking (plan 6) ──────────────────────────────────────────────────


def _hits(count: int = 6):
    return [
        SimpleNamespace(
            fact=SimpleNamespace(subject=f"s{index}", content=f"c{index}"),
            rank=index + 1,
        )
        for index in range(count)
    ]


def test_decision_reranker_orders_and_keeps_the_tail() -> None:
    utilities = [0.50, 0.51, 0.9, 0.05, 0.8, 0.3]

    def factory(_state, questions):
        return {
            key: _answer(value, {"yes": value, "no": 1 - value}, value)
            for key, value in zip(sorted(questions), utilities)
        }

    hits = _hits(8)
    reranker = rerank.DecisionReranker(FakeClient(factory), candidates=6)
    ordered = reranker.rerank("query", "context", hits)

    assert ordered is not None
    # 0.50 and 0.51 are a near tie and keep their fused order; 0.05 is weak
    # and moves behind every other scored memory, not out of the list.
    assert [hit.fact.subject for hit in ordered[:6]] == [
        "s2",
        "s4",
        "s0",
        "s1",
        "s5",
        "s3",
    ]
    assert [hit.fact.subject for hit in ordered[6:]] == ["s6", "s7"]


def test_decision_order_groups_near_ties_against_the_group_anchor() -> None:
    # 0.55 and 0.53 are within one tie width; 0.50 is not within it of the
    # group anchor, so it sorts after both even though it came first in fused
    # order. A pairwise comparator would let the chain reorder them.
    utilities = [0.55, 0.50, 0.53, 0.9, 0.9, 0.9]

    def factory(_state, questions):
        return {
            key: _answer(value, {"yes": value, "no": 1 - value}, value)
            for key, value in zip(sorted(questions), utilities)
        }

    reranker = rerank.DecisionReranker(FakeClient(factory), candidates=6)
    ordered = reranker.rerank("query", "", _hits(6))

    assert ordered is not None
    assert [hit.fact.subject for hit in ordered] == [
        "s3",
        "s4",
        "s5",
        "s0",
        "s2",
        "s1",
    ]


def test_onnx_reranker_keeps_the_fused_search_query() -> None:
    seen: list[str] = []

    class FakeOnnx:
        def score(self, query, passage):
            seen.append(query)
            return 1.0

    hits = _hits(6)
    ordered = rerank.rerank_with_fallback(
        None,
        FakeOnnx(),
        "current message old topic",
        "old topic",
        hits,
        rerank_query="current message",
    )

    # Plan R1: the ONNX reranker keeps scoring the fused text it always saw;
    # only the decision reranker gets the current message alone.
    assert seen == ["current message old topic"] * 6
    assert len(ordered) == 6


def test_decision_reranker_skips_few_hits_without_a_call() -> None:
    client = FakeClient(lambda _state, _questions: {})
    reranker = rerank.DecisionReranker(client)
    hits = _hits(2)
    assert reranker.rerank("query", "", hits) is hits
    assert client.calls == []


def test_search_passes_the_current_message_and_history_separately(
    service: MemoryService,
) -> None:
    for index in range(6):
        service.save(
            f"Alpha fact number {index} is durable.",
            subject=f"fact {index}",
            storage="user",
        )
    seen: dict = {}

    def factory(state, questions):
        seen.update(state)
        return {
            key: _answer(0.5, {"yes": 0.5, "no": 0.5}, 0.5)
            for key in questions
        }

    service._decision_reranker = rerank.DecisionReranker(FakeClient(factory))
    hits = service.search(
        "alpha fact",
        context="old topic",
        rerank_query="current topic",
    )

    assert len(hits) == 6
    assert seen["query"] == "current topic"
    assert seen["context"] == "old topic"


def test_invalid_rerank_answer_falls_back_instead_of_raising() -> None:
    client = FakeClient(lambda _state, _questions: {})
    reranker = rerank.DecisionReranker(client)
    assert reranker.rerank("query", "", _hits(6)) is None


def test_three_timeouts_pause_the_decision_reranker() -> None:
    client = FakeClient(error=DecisionError("timeout", "timed out"))
    reranker = rerank.DecisionReranker(client)
    hits = _hits(6)
    for _ in range(3):
        assert reranker.rerank("query", "", hits) is None
    calls = len(client.calls)
    assert reranker.rerank("query", "", hits) is None
    assert len(client.calls) == calls


def test_transport_failure_does_not_start_the_timeout_cooldown() -> None:
    client = FakeClient(error=DecisionError("transport", "connection refused"))
    reranker = rerank.DecisionReranker(client)
    hits = _hits(6)
    for _ in range(3):
        assert reranker.rerank("query", "", hits) is None
    calls = len(client.calls)
    assert reranker.rerank("query", "", hits) is None
    # Plan 6.4 pauses only after three timeouts in a row; a transport failure
    # is a different kind and must not put recall on a 10-minute cooldown.
    assert len(client.calls) == calls + 1


def test_decision_success_never_calls_onnx() -> None:
    class BoomOnnx:
        def score(self, query, passage):
            raise AssertionError("ONNX must not run after a decision success")

    def factory(_state, questions):
        return {
            key: _answer(0.9, {"yes": 0.9, "no": 0.1}, 0.9)
            for key in questions
        }

    ordered = rerank.rerank_with_fallback(
        rerank.DecisionReranker(FakeClient(factory)),
        BoomOnnx(),
        "query",
        "",
        _hits(6),
    )
    assert len(ordered) == 6


def test_decision_failure_falls_back_to_onnx() -> None:
    class FakeOnnx:
        def score(self, query, passage):
            return 1.0 if "s0" in passage else 0.0

    hits = _hits(6)
    ordered = rerank.rerank_with_fallback(
        rerank.DecisionReranker(FakeClient(error=DecisionError("http", "500"))),
        FakeOnnx(),
        "query",
        "",
        hits,
    )
    assert ordered[0].fact.subject == "s0"
    assert [hit.rank for hit in ordered] == list(range(1, 7))


# ── Clients ─────────────────────────────────────────────────────────────


@pytest.fixture
def no_budget(monkeypatch):
    calls = {"reserve": 0, "release": 0, "reconcile": 0}
    monkeypatch.setattr(
        "unboundcode.memstore.budget.reserve",
        lambda model, tokens, output_tokens=0: calls.__setitem__(
            "reserve", calls["reserve"] + 1
        )
        or 1,
    )
    monkeypatch.setattr(
        "unboundcode.memstore.budget.release",
        lambda token: calls.__setitem__("release", calls["release"] + 1),
    )
    monkeypatch.setattr(
        "unboundcode.memstore.budget.reconcile",
        lambda *args, **kwargs: calls.__setitem__(
            "reconcile", calls["reconcile"] + 1
        ),
    )
    return calls


def test_openrouter_request_and_response(no_budget) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "gen-dec-test",
                "answers": {
                    "is_rule": {"type": "noul", "noul": 0.87},
                    "kind": {
                        "type": "choice",
                        "choice": "convention",
                        "probabilities": {"convention": 0.8, "fact": 0.2},
                        "confidence": 0.8,
                    },
                },
                "usage": {"input_tokens": 120, "output_tokens": 0},
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenRouterDecisions("secret", "typesafe/jev-1.14", http=http)
    answers = client.decide(
        {"example": "Use pnpm."},
        {
            "is_rule": NoulQ("Is this a rule?"),
            "kind": ChoiceQ("Which kind?", {"convention": "How.", "fact": "What."}),
        },
        timeout=2,
    )

    assert seen["url"] == "https://openrouter.ai/api/alpha/decisions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "typesafe/jev-1.14"
    assert seen["body"]["questions"]["kind"]["criteria"]["convention"] == "How."
    assert answers["is_rule"].value == pytest.approx(0.87)
    assert answers["kind"].value == "convention"
    assert answers["kind"].probabilities["convention"] == pytest.approx(0.8)
    assert client.last_usage["input_tokens"] == 120
    assert no_budget == {"reserve": 1, "release": 1, "reconcile": 1}
    http.close()


def test_gemini_uses_its_own_field_and_header(no_budget) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers["x-goog-api-key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "answers": {"is_rule": {"type": "noul", "noul": 0.91}},
                "usage": {"total_input_tokens": 80, "total_output_tokens": 0},
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = GeminiDecisions("g-key", "gemini-decision-1", http=http)
    answers = client.decide(
        {"example": "Use pnpm."},
        {"is_rule": NoulQ("Is this a rule?")},
        timeout=2,
    )

    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert seen["key"] == "g-key"
    assert json.loads(seen["body"]["input"]) == {"example": "Use pnpm."}
    assert "state" not in seen["body"]
    assert answers["is_rule"].value == pytest.approx(0.91)
    assert client.last_usage["input_tokens"] == 80
    http.close()


def test_client_redacts_state_and_never_logs_the_secret(no_budget, caplog) -> None:
    seen: dict = {}
    secret = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0"

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"answers": {"is_rule": {"type": "noul", "noul": 0.5}}},
        )

    caplog.set_level("INFO", logger="unboundcode.memstore.decision")
    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenRouterDecisions("secret", "typesafe/jev-1.14", http=http)
    client.decide(
        {"example": f"Use this key {secret} in the config."},
        {"is_rule": NoulQ("Is this a rule?")},
        timeout=2,
    )

    body = json.dumps(seen["body"])
    assert secret not in body
    assert "[REDACTED]" in body
    assert secret not in caplog.text
    http.close()


@pytest.mark.parametrize(
    ("status", "kind"),
    [(401, "auth"), (429, "rate"), (500, "http")],
)
def test_client_http_errors_fall_back(no_budget, status: int, kind: str) -> None:
    http = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(status))
    )
    client = OpenRouterDecisions("secret", "typesafe/jev-1.14", http=http)
    with pytest.raises(DecisionError) as caught:
        client.decide(
            {"example": "x"},
            {"is_rule": NoulQ("Is this a rule?")},
            timeout=2,
        )
    assert caught.value.kind == kind
    http.close()


def test_client_timeout_and_unknown_option(no_budget) -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    http = httpx.Client(transport=httpx.MockTransport(timeout_handler))
    client = OpenRouterDecisions("secret", "typesafe/jev-1.14", http=http)
    with pytest.raises(DecisionError) as caught:
        client.decide({"example": "x"}, {"q": NoulQ("?")}, timeout=0.1)
    assert caught.value.kind == "timeout"
    http.close()

    bad = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "answers": {
                        "kind": {
                            "type": "choice",
                            "choice": "unknown",
                            "probabilities": {"unknown": 1.0},
                        }
                    }
                },
            )
        )
    )
    client = OpenRouterDecisions("secret", "typesafe/jev-1.14", http=bad)
    with pytest.raises(DecisionError) as caught:
        client.decide({"example": "x"}, {"kind": ChoiceQ("?", {"a": "A"})}, timeout=2)
    assert caught.value.kind == "invalid"
    bad.close()


def test_triage_scope_correction_drops_the_old_scope_target(
    service: MemoryService,
) -> None:
    _pending_neighbour(service)

    def factory(_state, _questions):
        return {
            "c1_durable": _answer(0.9, {"yes": 0.9, "no": 0.1}, 0.9),
            "c1_type": _answer("convention", {"convention": 0.9}, 0.9),
            "c1_scope": _answer("global", {"global": 0.95}, 0.95),
            "c1_relation": _answer("same", {"same": 0.95}, 0.95),
            "c1_target": _answer("n1", {"n1": 0.95}, 0.95),
        }

    outcome = extract.decide_with_decision_model(
        service,
        [_candidate()],
        FakeClient(factory),
        act=0.85,
        review=0.55,
        triage=True,
    )
    assert outcome.candidates is not None
    assert outcome.candidates[0].scope == "global"
    # The neighbour was found under the regex scope, so acting on it would
    # link a global fact to a project neighbour.
    assert outcome.decisions == {}


def test_noop_with_a_vanished_target_saves_the_candidate(
    service: MemoryService,
) -> None:
    saved = extract.save_candidates(
        service,
        [_candidate()],
        session_id="session-2",
        decisions={
            0: {"action": "NOOP", "target_id": 999_999, "confidence": 0.95}
        },
    )
    assert len(saved) == 1
    fact = service.store.get(saved[0])
    assert fact is not None
    assert fact.content.startswith("Run the tests with --forked")
    assert not any(link["rel"] == "supersedes" for link in service.links(saved[0]))


def test_supersede_with_a_vanished_target_saves_the_candidate(
    service: MemoryService,
) -> None:
    saved = extract.save_candidates(
        service,
        [_candidate()],
        session_id="session-2",
        decisions={
            0: {"action": "SUPERSEDE", "target_id": 999_999, "confidence": 0.95}
        },
    )
    assert len(saved) == 1
    assert not any(link["rel"] == "supersedes" for link in service.links(saved[0]))


def test_review_link_with_a_vanished_target_keeps_the_candidate(
    service: MemoryService,
) -> None:
    saved = extract.save_candidates(
        service,
        [_candidate()],
        session_id="session-2",
        decisions={
            0: {
                "action": "ADD",
                "target_id": None,
                "confidence": 0.63,
                "related_to": 999_999,
            }
        },
    )
    assert len(saved) == 1


def test_zero_call_ceiling_makes_no_calls_and_keeps_candidates(
    service: MemoryService,
) -> None:
    from unboundcode.memstore import worker

    service.config.decision_stages = ["candidate"]
    service.config.decision_max_calls_per_pass = 0
    client = FakeClient(_relation_factory("new", 0.95))
    service.decision_client = client
    candidates = [_candidate()]
    kept, decisions, meta = worker._decision_pass(
        service, candidates, triage=False
    )
    assert client.calls == []
    assert kept == candidates
    assert decisions == {}
    assert meta["decision_calls"] == 0
    assert meta["fallback"]


def test_client_counts_failed_attempts(no_budget) -> None:
    http = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(500))
    )
    client = OpenRouterDecisions("secret", "typesafe/jev-1.14", http=http)
    with pytest.raises(DecisionError):
        client.decide(
            {"example": "x"},
            {"is_rule": NoulQ("Is this a rule?")},
            timeout=2,
        )
    assert client.calls == 1
    http.close()


def test_client_estimates_cost_when_the_provider_omits_it(no_budget) -> None:
    http = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "answers": {"is_rule": {"type": "noul", "noul": 0.5}},
                    "usage": {"input_tokens": 1_000, "output_tokens": 0},
                },
            )
        )
    )
    client = OpenRouterDecisions("secret", "typesafe/jev-1.14", http=http)
    client.decide(
        {"example": "x"},
        {"is_rule": NoulQ("Is this a rule?")},
        timeout=2,
    )
    # The price table has $0.042 per million input tokens.
    assert client.last_usage["cost"] == pytest.approx(0.000042)
    assert client.total_cost == pytest.approx(0.000042)
    assert client.calls == 1
    http.close()


def test_client_rejects_an_unknown_probability_option(no_budget) -> None:
    http = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "answers": {
                        "kind": {
                            "type": "choice",
                            "choice": "convention",
                            "probabilities": {
                                "convention": 0.6,
                                "bogus": 0.4,
                            },
                            "confidence": 0.6,
                        }
                    },
                    "usage": {"input_tokens": 100, "output_tokens": 0},
                },
            )
        )
    )
    client = OpenRouterDecisions("secret", "typesafe/jev-1.14", http=http)
    with pytest.raises(DecisionError) as caught:
        client.decide(
            {"example": "x"},
            {"kind": ChoiceQ("?", {"convention": "How."})},
            timeout=2,
        )
    assert caught.value.kind == "invalid"
    # The rejected answer still spent provider tokens; the ledger keeps them.
    assert client.last_usage["input_tokens"] == 100
    http.close()


def test_client_rejects_out_of_range_choice_confidence(no_budget) -> None:
    http = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "answers": {
                        "kind": {
                            "type": "choice",
                            "choice": "convention",
                            "confidence": 1.5,
                        }
                    }
                },
            )
        )
    )
    client = OpenRouterDecisions("secret", "typesafe/jev-1.14", http=http)
    with pytest.raises(DecisionError) as caught:
        client.decide(
            {"example": "x"},
            {"kind": ChoiceQ("?", {"convention": "How."})},
            timeout=2,
        )
    # Plan 7: an out-of-range confidence is invalid, not a 1.0 answer.
    assert caught.value.kind == "invalid"
    http.close()


def test_decision_pass_keeps_candidates_when_the_mapping_fails(
    service: MemoryService,
) -> None:
    from unboundcode.memstore import worker

    class BadClient:
        name = "openrouter:bad"

        def decide(self, state, questions, *, timeout):
            return {
                key: Answer("not-a-number", {}, 0.9)
                for key in questions
                if key.endswith("_durable")
            }

    service.config.decision_stages = ["triage"]
    service.decision_client = BadClient()
    candidates = [_candidate()]
    kept, decisions, meta = worker._decision_pass(
        service, candidates, triage=True
    )
    assert kept == candidates
    assert decisions is None
    assert meta["fallback"]


def test_local_extraction_triages_with_one_call(config, project, monkeypatch) -> None:
    from unboundcode.memstore import worker
    from unboundcode.sessions.manager import SessionMessage, SessionStore

    config.decision_stages = ["triage"]
    service = MemoryService(config, project_path=project, worktree_path=project)
    store = SessionStore(sessions_dir=project / "sessions")
    session = store.create(
        agent_id="unboundcode", session_id="triage", project_path=str(project)
    )
    store.append(
        session.key,
        SessionMessage(
            role="user",
            content=(
                "Always run the tests before committing. "
                "Remember that the API uses JWT refresh tokens."
            ),
        ),
    )

    def factory(state, _questions):
        answers = {}
        for key, payload in state["candidates"].items():
            durable = 0.2 if "JWT" in payload["content"] else 0.9
            answers[f"{key}_durable"] = _answer(
                durable, {"yes": durable, "no": 1 - durable}, 0.9
            )
        return answers

    service.decision_client = FakeClient(factory)
    result = worker.extract_session_locally(
        service,
        str(session.key),
        session_store=store,
        session=store.load(session.key),
    )

    assert result["decision_calls"] == 1
    assert result["triage_dropped"] == 1
    assert len(result["saved"]) == 1
    facts = service.list_facts(status="pending")
    assert len(facts) == 1
    assert "JWT" not in facts[0].content
    service.close()


def test_hosted_path_uses_decision_model_and_never_the_light_decision(
    config, project, monkeypatch
) -> None:
    from unboundcode.memstore import jobs, worker
    from unboundcode.sessions.manager import SessionMessage, SessionStore

    config.decision_stages = ["candidate"]
    config.decision_model = "openrouter:test"
    config.extraction = "light-model"
    config.light_model = "openrouter/test"
    service = MemoryService(config, project_path=project, worktree_path=project)
    service.decision_client = FakeClient(
        _relation_factory("new", 0.95)
    )
    store = SessionStore(sessions_dir=project / "sessions")
    session = store.create(
        agent_id="unboundcode", session_id="hosted", project_path=str(project)
    )
    evidence = "Remember that the API uses JWT refresh tokens."
    store.append(session.key, SessionMessage(role="user", content=evidence))

    async def caller(_model, _prompt):
        return json.dumps(
            {
                "candidates": [
                    {
                        "type": "gotcha",
                        "scope": "project",
                        "subject": "tokens",
                        "content": "The API uses JWT refresh tokens.",
                        "confidence": 0.6,
                        "evidence": evidence,
                    }
                ]
            }
        )

    def forbid_light_decisions(*_args, **_kwargs):
        raise AssertionError("the light model must not decide")

    monkeypatch.setattr(
        "unboundcode.memstore.budget.reserve", lambda *args, **kwargs: 1
    )
    monkeypatch.setattr("unboundcode.memstore.budget.release", lambda token: None)
    monkeypatch.setattr(
        extract, "decide_with_light_model", forbid_light_decisions
    )
    worker.enqueue_session_extraction(service, str(session.key))
    result = worker.JobWorker(
        service,
        session_store=store,
        extraction="light-model",
        light_model="openrouter/test",
        caller=caller,
    ).run_once()

    assert result is not None and result.ok is True
    assert result.detail["decision_model"] == "openrouter:test"
    assert result.detail["decision_calls"] == 1
    assert result.detail["saved"]
    assert jobs.list_jobs(service.store, status="done")
    service.close()


def test_hosted_decision_failure_keeps_pending_adds(config, project, monkeypatch) -> None:
    from unboundcode.memstore import worker
    from unboundcode.sessions.manager import SessionMessage, SessionStore

    config.decision_stages = ["candidate"]
    config.extraction = "light-model"
    config.light_model = "openrouter/test"
    service = MemoryService(config, project_path=project, worktree_path=project)
    store = SessionStore(sessions_dir=project / "sessions")
    session = store.create(
        agent_id="unboundcode", session_id="failed", project_path=str(project)
    )
    evidence = "Remember that the API uses JWT refresh tokens."
    store.append(session.key, SessionMessage(role="user", content=evidence))

    async def caller(_model, _prompt):
        return json.dumps(
            {
                "candidates": [
                    {
                        "type": "gotcha",
                        "scope": "project",
                        "subject": "tokens",
                        "content": "The API uses JWT refresh tokens.",
                        "evidence": evidence,
                    }
                ]
            }
        )

    monkeypatch.setattr(
        "unboundcode.memstore.budget.reserve", lambda *args, **kwargs: 1
    )
    monkeypatch.setattr("unboundcode.memstore.budget.release", lambda token: None)
    service.decision_client = FakeClient(error=DecisionError("timeout", "timed out"))

    worker.enqueue_session_extraction(service, str(session.key))
    result = worker.JobWorker(
        service,
        session_store=store,
        extraction="light-model",
        light_model="openrouter/test",
        caller=caller,
    ).run_once()

    assert result is not None and result.ok is True
    assert result.detail["fallback"]
    assert result.detail["saved"]
    assert len(service.list_facts(status="pending")) == 1
    service.close()


def test_hosted_path_without_a_key_bypasses_the_light_decision(
    config, project, monkeypatch
) -> None:
    from unboundcode.memstore import worker
    from unboundcode.sessions.manager import SessionMessage, SessionStore

    config.decision_stages = ["candidate"]
    config.decision_model = "openrouter:typesafe/jev-1.14"
    config.extraction = "light-model"
    config.light_model = "openrouter/test"
    # Isolate from the developer's real credentials: without this patch the
    # machine's stored OpenRouter key makes build_decision_client succeed.
    monkeypatch.setattr(
        "unboundcode.onboarding.get_provider_api_key", lambda provider: None
    )
    service = MemoryService(config, project_path=project, worktree_path=project)
    assert service.decision_client is None
    store = SessionStore(sessions_dir=project / "sessions")
    session = store.create(
        agent_id="unboundcode", session_id="nokey", project_path=str(project)
    )
    evidence = "Remember that the API uses JWT refresh tokens."
    store.append(session.key, SessionMessage(role="user", content=evidence))

    async def caller(_model, _prompt):
        return json.dumps(
            {
                "candidates": [
                    {
                        "type": "gotcha",
                        "scope": "project",
                        "subject": "tokens",
                        "content": "The API uses JWT refresh tokens.",
                        "evidence": evidence,
                    }
                ]
            }
        )

    def forbid_light_decisions(*_args, **_kwargs):
        raise AssertionError("the light model must not decide")

    monkeypatch.setattr(
        "unboundcode.memstore.budget.reserve", lambda *args, **kwargs: 1
    )
    monkeypatch.setattr("unboundcode.memstore.budget.release", lambda token: None)
    monkeypatch.setattr(extract, "decide_with_light_model", forbid_light_decisions)
    worker.enqueue_session_extraction(service, str(session.key))
    result = worker.JobWorker(
        service,
        session_store=store,
        extraction="light-model",
        light_model="openrouter/test",
        caller=caller,
    ).run_once()

    assert result is not None and result.ok is True
    assert "missing key" in str(result.detail["fallback"])
    assert result.detail["saved"]
    service.close()


def test_decide_status_and_test_command(cli, monkeypatch) -> None:
    status = cli["runner"].invoke(app, ["memory", "decide", "--json"])
    assert status.exit_code == 0, status.output
    payload = json.loads(status.stdout)
    assert payload["configured"] is False

    settings = cli["settings"]
    settings.memory.decision_model = "openrouter:typesafe/jev-1.14"
    monkeypatch.setattr(
        "unboundcode.onboarding.get_provider_api_key", lambda provider: None
    )
    # ``view`` asks the credential store directly; a real local key must not
    # decide whether the missing-key branch is exercised.
    monkeypatch.setattr(
        "unboundcode.onboarding.load_credential", lambda provider: None
    )
    failed = cli["runner"].invoke(
        app, ["memory", "decide", "test", "--json"]
    )
    assert failed.exit_code == 1
    failed_payload = json.loads(failed.stdout)
    assert failed_payload["ok"] is False
    assert "no API key" in failed_payload["error"]
    assert failed_payload["fallback"]["candidate"]


def test_decide_test_success_prints_probability(cli, monkeypatch) -> None:
    cli["settings"].memory.decision_model = "openrouter:typesafe/jev-1.14"
    # The CLI checks availability before calling the (stubbed) client builder.
    monkeypatch.setattr(
        "unboundcode.onboarding.load_credential", lambda provider: "test-key"
    )
    client = FakeClient(
        lambda _state, _questions: {
            "durable": _answer(0.91, {"yes": 0.91, "no": 0.09}, 0.91)
        }
    )
    monkeypatch.setattr(
        "unboundcode.memstore.decision.build_decision_client",
        lambda config: client,
    )
    result = cli["runner"].invoke(
        app, ["memory", "decide", "test", "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["probability"] == pytest.approx(0.91)
    assert payload["stages"] == ["candidate", "triage"]


def test_doctor_reports_decision_status(service: MemoryService) -> None:
    from unboundcode.memstore.doctor import doctor

    report = doctor(service)
    assert report["decision"]["configured"] is False
    assert report["decision"]["available"] is False


def test_budget_refusal_is_a_fallback(no_budget, monkeypatch) -> None:
    from unboundcode.memstore.budget import BudgetRefused

    def refuse(*_args, **_kwargs):
        raise BudgetRefused("hosted memory call would exceed the budget")

    monkeypatch.setattr("unboundcode.memstore.budget.reserve", refuse)
    http = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"answers": {"is_rule": {"type": "noul", "noul": 0.5}}}
            )
        )
    )
    client = OpenRouterDecisions("secret", "typesafe/jev-1.14", http=http)
    with pytest.raises(DecisionError) as caught:
        client.decide(
            {"example": "x"},
            {"is_rule": NoulQ("Is this a rule?")},
            timeout=2,
        )
    assert caught.value.kind == "budget"
    http.close()


def test_build_client_respects_empty_unknown_and_missing_key(monkeypatch) -> None:
    assert build_decision_client(MemoryConfig()) is None
    assert build_decision_client(MemoryConfig(decision_model="nope:x")) is None

    monkeypatch.setattr(
        "unboundcode.onboarding.get_provider_api_key", lambda provider: None
    )
    assert (
        build_decision_client(
            MemoryConfig(decision_model="openrouter:typesafe/jev-1.14")
        )
        is None
    )

    monkeypatch.setattr(
        "unboundcode.onboarding.get_provider_api_key", lambda provider: "key"
    )
    client = build_decision_client(
        MemoryConfig(decision_model="openrouter:typesafe/jev-1.14")
    )
    assert isinstance(client, OpenRouterDecisions)
    assert client is not None
    assert client.close is not None
    client.close()
