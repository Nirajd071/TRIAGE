"""Tests for two-phase benchmark execution, Phase-1 generation caching, and skip logs."""

from __future__ import annotations

import json
import logging

import pytest

from src.config import ARM_LABELS
from src.evaluation.base_paper_evaluator import BasePaperEvaluator
from src.evaluation.run_base_paper_benchmark import (
    SCORE_DIMS,
    BenchmarkArm,
    _completed_questions_from_checkpoint,
    _hcad_config_id,
    _question_set_id,
    run_benchmark,
)


class _RecordingJudge:
    judge_names = ["fake:judge"]

    def __init__(self, events, fail_on_score_q=None):
        self.events = events
        self.fail_on_score_q = fail_on_score_q
        self.calls = {"fake:judge": 0}
        self.failures = {"fake:judge": 0}

    def check_ready(self):
        return None

    def failure_rate(self, name):
        calls = self.calls.get(name, 0)
        return self.failures.get(name, 0) / calls if calls else 0.0

    def manifest(self):
        return [{"name": "fake:judge", "provider": "fake", "model": "judge"}]

    def evaluate_scoring(self, question, answer, reference_document, answer_evidence=""):
        self.events.append(("score", question))
        if self.fail_on_score_q and question == self.fail_on_score_q:
            raise RuntimeError("simulated mid-judging kill")
        self.calls["fake:judge"] += 1
        vals = {d: 82.0 for d in SCORE_DIMS}
        return {
            "per_judge": {"fake:judge": vals},
            "consensus": vals,
            "n_valid_judges": 1,
            "num_judges": 1,
        }

    def evaluate_selection(
        self,
        question,
        answer_a,
        answer_b,
        reference_document,
        label_a="A",
        label_b="B",
        evidence_a="",
        evidence_b="",
    ):
        self.events.append(("select", question, label_a, label_b))
        self.calls["fake:judge"] += 1
        verdict = {
            "criteria_winners": {c: label_a for c in BasePaperEvaluator.CRITERIA_LIST},
            "overall_winner": label_a,
            "order_consistent": True,
        }
        return {
            "system_a": label_a,
            "system_b": label_b,
            "per_judge": {"fake:judge": verdict},
            "consensus": verdict,
            "n_valid_judges": 1,
            "num_judges": 1,
            "overall_winner": label_a,
            "criteria_winners": verdict["criteria_winners"],
            "agreement": {"type": "none", "kappa": 1.0},
        }


def _make_arms():
    return {
        "closed_book": BenchmarkArm(
            arm_id="closed_book",
            label=ARM_LABELS["closed_book"],
            retrieve=None,
            build_messages=lambda q, ctx: [{"role": "user", "content": q}],
        ),
        "hcad": BenchmarkArm(
            arm_id="hcad",
            label=ARM_LABELS["hcad"],
            retrieve=lambda q: [{"document": f"Evidence for {q}", "metadata": {"title": "T"}}],
            build_messages=lambda q, ctx: [{"role": "user", "content": q}],
        ),
    }


def _make_samples():
    return [
        {
            "question": "What does drug A treat?",
            "reference": "Drug A treats condition X [Doc 1].",
            "source": "paper_protocol",
            "difficulty_tier": 1,
        },
        {
            "question": "How does gene B interact with drug C?",
            "reference": "Gene B inhibits drug C metabolism.",
            "source": "paper_protocol",
            "difficulty_tier": 2,
        },
    ]


def test_two_phase_batching_runs_all_generation_before_judging(tmp_path, monkeypatch):
    import src.evaluation.run_base_paper_benchmark as runner

    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    monkeypatch.delenv("BENCHMARK_CHECKPOINT", raising=False)

    events = []

    def fake_generate(arm, q, contexts):
        events.append(("gen", q, arm.arm_id))
        return f"Answer by {arm.arm_id} [Doc 1]", {"t_generation": 0.01}

    monkeypatch.setattr(runner, "generate_answer", fake_generate)

    judge = _RecordingJudge(events)
    res = run_benchmark(
        num_samples=2,
        output_path=tmp_path / "out.json",
        question_pool="test",
        arms=["closed_book", "hcad"],
        include_ablations=False,
        judge=judge,
        latency_runs=1,
        built_arms=_make_arms(),
        samples=_make_samples(),
    )

    gen_indices = [i for i, e in enumerate(events) if e[0] == "gen"]
    judge_indices = [i for i, e in enumerate(events) if e[0] in ("score", "select")]
    assert len(gen_indices) == 4
    assert max(gen_indices) < min(judge_indices)
    assert res["num_samples"] == 2
    assert (tmp_path / "base_paper_checkpoint_gen_cache.jsonl").exists()
    assert len((tmp_path / "base_paper_checkpoint.jsonl").read_text().splitlines()) == 2


def test_gen_cache_resumes_without_regenerating_after_mid_judging_crash(tmp_path, monkeypatch):
    import src.evaluation.run_base_paper_benchmark as runner

    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    monkeypatch.delenv("BENCHMARK_CHECKPOINT", raising=False)

    samples = _make_samples()
    gen_calls_run1 = []

    def fake_generate_run1(arm, q, contexts):
        gen_calls_run1.append((q, arm.arm_id))
        return f"Cached {arm.arm_id}", {"t_generation": 0.01}

    monkeypatch.setattr(runner, "generate_answer", fake_generate_run1)

    with pytest.raises(RuntimeError, match="simulated mid-judging kill"):
        run_benchmark(
            num_samples=2,
            output_path=tmp_path / "out.json",
            question_pool="test",
            arms=["closed_book", "hcad"],
            include_ablations=False,
            judge=_RecordingJudge([], fail_on_score_q=samples[1]["question"]),
            latency_runs=1,
            built_arms=_make_arms(),
            samples=samples,
        )

    assert len(gen_calls_run1) == 4
    assert len((tmp_path / "base_paper_checkpoint_gen_cache.jsonl").read_text().splitlines()) == 2
    assert len((tmp_path / "base_paper_checkpoint.jsonl").read_text().splitlines()) == 1

    # Resume after kill: sample 1 comes from checkpoint, sample 2 hits gen_cache.
    gen_calls_run2 = []
    monkeypatch.setattr(
        runner,
        "generate_answer",
        lambda arm, q, ctx: gen_calls_run2.append((q, arm.arm_id)) or ("unused", {"t_generation": 0.0}),
    )
    events_run2 = []
    res2 = run_benchmark(
        num_samples=2,
        output_path=tmp_path / "out.json",
        question_pool="test",
        arms=["closed_book", "hcad"],
        include_ablations=False,
        judge=_RecordingJudge(events_run2),
        latency_runs=1,
        built_arms=_make_arms(),
        samples=samples,
    )

    assert gen_calls_run2 == []
    assert all(e[1] == samples[1]["question"] for e in events_run2)
    assert res2["num_samples"] == 2
    assert len((tmp_path / "base_paper_checkpoint.jsonl").read_text().splitlines()) == 2


def test_variant_checkpoint_isolates_gen_cache(tmp_path, monkeypatch):
    import src.evaluation.run_base_paper_benchmark as runner

    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    monkeypatch.setenv("BENCHMARK_CHECKPOINT", "base_paper_checkpoint_learned.jsonl")
    monkeypatch.setattr(
        runner,
        "generate_answer",
        lambda arm, q, ctx: (f"Resp {arm.arm_id}", {"t_generation": 0.01}),
    )

    run_benchmark(
        num_samples=1,
        output_path=tmp_path / "base_paper_benchmark_results_learned.json",
        question_pool="test",
        arms=["closed_book", "hcad"],
        include_ablations=False,
        judge=_RecordingJudge([]),
        latency_runs=1,
        built_arms=_make_arms(),
        samples=_make_samples()[:1],
    )

    assert (tmp_path / "base_paper_checkpoint_learned_gen_cache.jsonl").exists()
    assert not (tmp_path / "base_paper_checkpoint_gen_cache.jsonl").exists()


def test_completed_questions_logs_diagnostic_skip_reasons(tmp_path, caplog):
    samples = _make_samples()
    set_id = _question_set_id(samples)
    ckpt = tmp_path / "base_paper_checkpoint.jsonl"
    arms = ["closed_book", "hcad"]
    judges = ["fake:judge"]
    valid_row = {
        "schema": 2,
        "question": samples[0]["question"],
        "question_pool": "test",
        "question_set_id": set_id,
        "arms": {a: ARM_LABELS[a] for a in arms},
        "judges": judges,
        "hcad_config_id": _hcad_config_id(),
        "scores": {ARM_LABELS["hcad"]: {"n_valid_judges": 1}},
    }
    stale_row = {**valid_row, "question": samples[1]["question"], "hcad_config_id": "evidence-v4|tau=0.0"}
    ckpt.write_text(
        json.dumps(valid_row) + "\n" + json.dumps(stale_row) + "\n{truncated\n",
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        done = _completed_questions_from_checkpoint(
            ckpt, "test", set_id, required_arms=arms, required_judges=judges,
        )

    assert done == {samples[0]["question"]}
    assert "wrong_hcad_config" in caplog.text
    assert "bad_json" in caplog.text
