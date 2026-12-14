"""Decision, triage, and rerank eval reports (decision-model plan 8)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from unboundcode.cli import app
from unboundcode.config import MemoryConfig, Settings
from unboundcode.memstore import MemoryService
from unboundcode.memstore.decision import Answer, DecisionError
from unboundcode.memstore.eval import (
    DecisionCase,
    DecisionNeighbour,
    EvalPair,
    ExtractCase,
    load_decision_cases,
    run_decision_eval,
    run_rerank_eval,
    run_triage_eval,
)
from unboundcode.memstore.extract import Candidate, compress_session, detect_candidates
from unboundcode.sessions.manager import (
    ConversationSession,
    SessionKey,
    SessionMessage,
)


class DecisionFake:
    name = "openrouter:test"
    billing_model = "openrouter/test"
    calls = 0
    total_cost = 0.0

    def decide(self, state, questions, *, timeout):
        self.calls += 1
        assert "c1_relation" in questions
        return {
            "c1_relation": Answer(
                "replaces",
                {"new": 0.02, "same": 0.01, "refines": 0.02, "replaces": 0.95},
                0.95,
            ),
            "c1_target": Answer("n2", {"n1": 0.05, "n2": 0.95}, 0.95),
        }


def _case() -> DecisionCase:
    return DecisionCase(
        candidate=Candidate(
            type="fact",
            scope="project",
            subject="deploy",
            predicate="strategy",
            content="Deploy only on Tuesdays.",
        ),
        neighbours=(
            DecisionNeighbour(
                content="Deploy on Fridays.",
                subject="deploy",
                predicate="strategy",
            ),
            DecisionNeighbour(
                content="Deploy on Mondays.",
                subject="deploy",
                predicate="strategy",
            ),
        ),
        relation="replaces",
        target=1,
    )


def test_decision_eval_scores_relation_target_and_calibration() -> None:
    report = run_decision_eval([_case()], client=DecisionFake())
    assert report["cases"] == 1
    decision = report["methods"]["decision_model"]
    assert decision["relation_accuracy"] == 1.0
    assert decision["target_accuracy"] == 1.0
    assert decision["target_accuracy_targeted"] == 1.0
    deterministic = report["methods"]["deterministic"]
    assert deterministic["relation_accuracy"] == 1.0
    assert deterministic["target_accuracy"] == 0.0
    assert report["calibration"][0]["band"] == "0.9-1.0"
    assert report["calibration"][0]["error_rate"] == 0.0
    assert report["bands"]["act"]["cases"] == 1
    assert report["details"][0]["predictions"]["decision_model"]["target"] == 1


def test_calibration_counts_a_wrong_target_as_an_act_band_error() -> None:
    # The fake returns the correct relation (replaces) but targets n2; the row
    # expects n1. Confidence is p x t = 0.9025, so this answer would act on the
    # wrong neighbour and belongs in the act band's error rate.
    report = run_decision_eval([replace(_case(), target=0)], client=DecisionFake())
    decision = report["methods"]["decision_model"]
    assert decision["relation_accuracy"] == 1.0
    assert decision["target_accuracy"] == 0.0
    assert report["calibration"][0]["error_rate"] == 1.0
    assert report["bands"]["act"]["cases"] == 1
    assert report["bands"]["act"]["error_rate"] == 1.0


def test_decision_eval_survives_a_missing_or_failing_call() -> None:
    class Failing:
        name = "openrouter:test"
        billing_model = "openrouter/test"
        calls = 0

        def decide(self, state, questions, *, timeout):
            self.calls += 1
            raise RuntimeError("provider down")

    report = run_decision_eval([_case()], client=Failing())
    assert report["methods"]["decision_model"]["cases"] == 1
    assert report["methods"]["decision_model"]["relation_accuracy"] == 0.0
    assert report["details"][0]["predictions"]["decision_model"] == {
        "error": "no usable answer"
    }
    assert report["ok"] is True
    # A provider failure has no probability to calibrate; counting it as 0.0
    # would widen the bottom band and make a working model look miscalibrated.
    assert report["calibration"] == []
    assert report["bands"]["act"]["cases"] == 0


def test_decision_eval_ignores_a_target_for_a_new_relation() -> None:
    class NewFake:
        name = "openrouter:test"
        billing_model = "openrouter/test"
        calls = 0

        def decide(self, state, questions, *, timeout):
            self.calls += 1
            return {
                "c1_relation": Answer("new", {"new": 0.9, "same": 0.1}, 0.9),
                "c1_target": Answer("n1", {"n1": 0.8, "none": 0.2}, 0.8),
            }

    case = DecisionCase(
        candidate=Candidate(
            type="fact",
            scope="project",
            subject="deploy",
            content="Deploy only on Tuesdays.",
        ),
        neighbours=(DecisionNeighbour(content="Deploy on Fridays."),),
        relation="new",
        target=None,
    )
    report = run_decision_eval([case], client=NewFake())
    decision = report["methods"]["decision_model"]
    assert decision["relation_accuracy"] == 1.0
    # A target picked alongside "new" is meaningless; production maps that
    # answer to a plain ADD, so the eval must not credit a target there.
    assert decision["target_accuracy"] == 1.0
    assert report["details"][0]["predictions"]["decision_model"]["target"] is None


def test_load_decision_cases_rejects_bad_rows(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            [
                {
                    "candidate": {"content": "Use pnpm.", "subject": "pm"},
                    "neighbours": [{"content": "Use npm."}],
                    "relation": "replaces",
                    "target": 0,
                },
                {"candidate": {"content": "ignored"}, "relation": "nonsense"},
                {
                    "candidate": {"content": "Out of range"},
                    "neighbours": [],
                    "relation": "new",
                    "target": 5,
                },
            ]
        ),
        encoding="utf-8",
    )
    cases = load_decision_cases(path)
    assert [case.candidate.content for case in cases] == ["Use pnpm.", "Out of range"]
    assert cases[0].target == 0
    assert cases[1].target is None


class TriageFake:
    name = "openrouter:test"
    billing_model = "openrouter/test"
    calls = 0

    def decide(self, state, questions, *, timeout):
        self.calls += 1
        answers = {}
        for key in questions:
            if key.endswith("_durable"):
                answers[key] = Answer(0.95, {"yes": 0.95, "no": 0.05}, 0.95)
            elif key.endswith("_type"):
                answers[key] = Answer("convention", {"convention": 0.95}, 0.95)
            else:
                answers[key] = Answer("project", {"project": 0.95}, 0.95)
        return answers


def test_triage_eval_reports_precision_and_recall() -> None:
    message = {
        "role": "user",
        "content": "Always run the unit tests before committing changes.",
    }
    session = ConversationSession(
        key=SessionKey(session_id="eval"),
        messages=[SessionMessage.from_dict(message)],
    )
    digest = compress_session(session)
    candidates = detect_candidates(digest.user_text)
    assert candidates
    cases = [
        ExtractCase(
            messages=(message,),
            facts=({"content": candidates[0].content, "type": "convention"},),
        )
    ]
    report = run_triage_eval(cases, client=TriageFake())
    assert report["expected"] == 1
    assert report["recall"] == 1.0
    assert report["precision"] == 1.0
    assert report["fallback_cases"] == 0
    assert report["calibration"][0]["band"] == "0.9-1.0"
    assert report["calibration"][0]["error_rate"] == 0.0
    assert report["bands"]["act"]["cases"] == 1
    assert report["ok"] is True


def test_triage_calibration_counts_a_kept_non_durable_candidate() -> None:
    message = {
        "role": "user",
        "content": "Always run the unit tests before committing changes.",
    }
    session = ConversationSession(
        key=SessionKey(session_id="eval"),
        messages=[SessionMessage.from_dict(message)],
    )
    digest = compress_session(session)
    assert detect_candidates(digest.user_text)
    cases = [
        ExtractCase(
            messages=(message,),
            facts=({"content": "Use pnpm for dependency installs.", "type": "fact"},),
        )
    ]
    report = run_triage_eval(cases, client=TriageFake())
    # TriageFake keeps every candidate at durable=0.95, but this row's labeled
    # fact is unrelated. The high-confidence false positive is an act-band error.
    assert report["recall"] == 0.0
    assert report["calibration"][0]["band"] == "0.9-1.0"
    assert report["calibration"][0]["error_rate"] == 1.0
    assert report["bands"]["act"]["cases"] == 1
    assert report["bands"]["act"]["error_rate"] == 1.0


def test_triage_eval_does_not_pass_on_fallback_cases() -> None:
    class Failing:
        name = "openrouter:test"
        billing_model = "openrouter/test"
        calls = 0

        def decide(self, state, questions, *, timeout):
            self.calls += 1
            raise DecisionError("timeout", "timed out")

    message = {
        "role": "user",
        "content": "Always run the unit tests before committing changes.",
    }
    session = ConversationSession(
        key=SessionKey(session_id="eval"),
        messages=[SessionMessage.from_dict(message)],
    )
    digest = compress_session(session)
    candidates = detect_candidates(digest.user_text)
    assert candidates
    cases = [
        ExtractCase(
            messages=(message,),
            facts=({"content": candidates[0].content, "type": "convention"},),
        )
    ]
    report = run_triage_eval(cases, client=Failing())
    # Keeping every regex candidate after a failed call must not look like a
    # clean perfect-recall measurement (plan R6, 8).
    assert report["fallback_cases"] == 1
    assert report["ok"] is False


def test_rerank_eval_reports_metrics_and_gate(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    service = MemoryService(
        MemoryConfig(
            db_path=tmp_path / "rerank.db", storage="hybrid", embedder="none"
        ),
        project_path=project,
        worktree_path=project,
    )
    try:
        service.save(
            "The deploy pipeline uses blue-green releases.",
            subject="deploy",
        )
        pairs = [
            EvalPair(
                query="How does the deploy pipeline release?",
                fact="The deploy pipeline uses blue-green releases.",
            )
        ]
        report = run_rerank_eval(service, pairs, limit=5)
    finally:
        service.close()
    assert report["cases"] == 1
    assert report["limit"] == 5
    assert report["baseline"]["recall_at_k"] >= 0
    assert isinstance(report["p95_added_ms"], float)
    assert set(report["gate"]) == {
        "recall_gain_at_least_0_03",
        "p95_added_at_most_300_ms",
    }
    assert isinstance(report["p50_added_ms"], float)
    assert report["decision_reranker_active"] is False
    assert report["ok"] is True


def test_rerank_eval_measures_the_stage_before_it_is_enabled(tmp_path: Path) -> None:
    class RerankFake:
        name = "openrouter:test"
        billing_model = "openrouter/test"

        def __init__(self):
            self.calls = 0
            self.total_cost = 0.0

        def decide(self, state, questions, *, timeout):
            self.calls += 1
            return {
                key: Answer(0.9, {"yes": 0.9, "no": 0.1}, 0.9)
                for key in questions
            }

    project = tmp_path / "project"
    project.mkdir()
    service = MemoryService(
        MemoryConfig(
            db_path=tmp_path / "rerank_stage.db", storage="hybrid", embedder="none"
        ),
        project_path=project,
        worktree_path=project,
    )
    fake = RerankFake()
    service.decision_client = fake
    try:
        contents = [
            "The deploy pipeline uses blue-green releases for the api service.",
            "Deploy pipeline credentials rotate every Monday morning.",
            "A failed deploy pipeline run pages the on-call engineer.",
            "The deploy pipeline caches dependencies between stages.",
            "Deploy pipeline logs are retained for thirty days.",
            "The deploy pipeline requires two approvals before production.",
        ]
        for index, content in enumerate(contents):
            service.save(content, subject=f"deploy {index}")
        pairs = [EvalPair(query="deploy pipeline", fact=contents[0])]
        # The config has no rerank stage; the eval still measures the stage.
        assert service._decision_reranker is None
        report = run_rerank_eval(service, pairs, limit=10)
        assert report["decision_reranker_active"] is True
        assert report["decision_calls"] >= 1
        assert service._decision_reranker is None
    finally:
        service.close()


def test_rerank_eval_restores_the_service_after_a_baseline_failure(
    tmp_path: Path, monkeypatch
) -> None:
    from unboundcode.memstore import eval as eval_mod

    project = tmp_path / "project"
    project.mkdir()
    service = MemoryService(
        MemoryConfig(
            db_path=tmp_path / "rerank_failure.db", storage="hybrid", embedder="none"
        ),
        project_path=project,
        worktree_path=project,
    )
    marker = object()
    service._decision_reranker = marker

    def boom(*_args, **_kwargs):
        raise RuntimeError("measurement failed")

    monkeypatch.setattr(eval_mod, "_measure_pairs", boom)
    try:
        with pytest.raises(RuntimeError):
            run_rerank_eval(
                service,
                [EvalPair(query="q", fact="f")],
            )
        assert service._decision_reranker is marker
    finally:
        service.close()


def test_eval_cli_prints_a_decision_report(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.config._settings", Settings(memory=MemoryConfig())
    )
    path = tmp_path / "decisions.json"
    path.write_text(
        json.dumps(
            [
                {
                    "candidate": {
                        "content": "Deploy only on Tuesdays.",
                        "subject": "deploy",
                        "predicate": "strategy",
                    },
                    "neighbours": [{"content": "Deploy on Fridays."}],
                    "relation": "new",
                }
            ]
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app, ["memory", "eval", "--decisions", str(path), "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["decisions"]["cases"] == 1
    assert "deterministic" in payload["decisions"]["methods"]
