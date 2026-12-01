"""Tests for the generator registry, config resolution, polarity & MIRAGE fixes, and cross-generator comparison."""
import importlib
import json
from unittest.mock import MagicMock, patch

import pytest

import src.generator_models as gm
from src.core.polarity_scorer import extract_exclusion_terms, polarity_adjustments


def test_generator_registry_has_four_small_cross_vendor_models():
    assert len(gm.GENERATOR_MODELS) == 4
    tags = [m.ollama_tag for m in gm.GENERATOR_MODELS]
    assert tags == [
        "llama3.1:8b-instruct-q4_K_M",
        "gemma2:9b-instruct-q4_K_M",
        "mistral:7b-instruct-v0.3-q4_K_M",
        "granite3.3:8b",
    ]
    # Zero family overlap with Qwen3 judge
    assert all(not tag.startswith("qwen") for tag in tags)
    assert all(0 < m.size_gb < 7.0 for m in gm.GENERATOR_MODELS)


def test_generator_index_validation_and_labels(monkeypatch):
    for i in range(4):
        assert gm.parse_generator_index(i) == i
        assert gm.parse_generator_index(str(i)) == i
    for bad in (True, False, -1, 4, "abc"):
        with pytest.raises(ValueError):
            gm.parse_generator_index(bad)

    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("GENERATOR_OLLAMA_MODEL", raising=False)
    monkeypatch.setenv("GENERATOR_MODEL_INDEX", "1")
    assert gm.resolve_generator_ollama_model() == "gemma2:9b-instruct-q4_K_M"
    lbl, short = gm.baseline_labels("gemma2:9b-instruct-q4_K_M")
    assert lbl == "Gemma-2-9B-Instruct (Zero-Retrieval / Closed-Book)"
    assert short == "Gemma-2-9B (Closed-Book)"


def test_config_resolves_generator_index_and_reloads_cleanly(monkeypatch):
    import src.config as cfg

    try:
        with monkeypatch.context() as mp:
            mp.delenv("LLM_MODEL", raising=False)
            mp.delenv("GENERATOR_OLLAMA_MODEL", raising=False)
            mp.setenv("GENERATOR_MODEL_INDEX", "2")
            importlib.reload(cfg)
            assert cfg.LLM_MODEL == "mistral:7b-instruct-v0.3-q4_K_M"
            assert cfg.BASELINE_LABEL == "Mistral-7B-Instruct-v0.3 (Zero-Retrieval / Closed-Book)"
            assert cfg.MAX_EVIDENCE_ITEMS == 5
    finally:
        # Reload after monkeypatch restores the caller's original env vars
        # so global LEGACY_SYSTEM_LABELS / BASELINE_LABEL stay in sync.
        importlib.reload(cfg)


def test_polarity_scorer_no_false_penalties_on_q18_and_q25():
    # Q18: neutral yes/no question against PrimeKG disease_phenotype_negative edge
    q18 = "What is the phenotype associated with MOMO syndrome, and specifically, is it related to the thyroid gland?"
    doc18 = "MOMO syndrome lacks phenotype Abnormality of the thyroid gland."
    adj18 = polarity_adjustments(q18, [doc18], [{"relation": "disease_phenotype_negative"}])
    assert float(adj18[0]) >= 0.0

    # Q25: comparative "but not in those with typical Rett syndrome" must not exclude "rett"/"syndrome"
    q25 = (
        "What is the characteristic ophthalmological feature that is typically present in "
        "individuals with atypical Rett syndrome, but not in those with typical Rett syndrome?"
    )
    excl = extract_exclusion_terms(q25)
    assert "rett" not in excl and "syndrome" not in excl
    doc25 = "atypical Rett syndrome lacks phenotype Total ophthalmoplegia."
    adj25 = polarity_adjustments(q25, [doc25], [{"relation": "disease_phenotype_negative"}])
    assert float(adj25[0]) >= 0.0


def test_mirage_uses_mcq_prompt_when_options_present(tmp_path):
    from src.evaluation.external_benchmarks import run_mirage_benchmark
    from src.evaluation.run_base_paper_benchmark import BenchmarkArm

    samples = [
        {
            "id": "medqa_1",
            "dataset": "MedQA-USMLE",
            "question": "A patient has fever.\n\nOptions:\nA. Sepsis\nB. Fracture",
            "retrieval_query": "A patient has fever.",
            "options": {"A": "Sepsis", "B": "Fracture"},
            "gold_letter": "A",
        }
    ]
    arm = BenchmarkArm(
        arm_id="hcad",
        label="HCAD-RAG",
        retrieve=lambda q: [{"document": "Fever can indicate sepsis.", "score": 0.9}],
        build_messages=MagicMock(side_effect=AssertionError("should use MCQ prompt, not essay prompt")),
    )
    fake_llm = MagicMock()
    fake_llm.chat.return_value = "A"

    with patch("src.evaluation.external_benchmarks._load_mirage_samples", return_value=samples), \
         patch("src.evaluation.run_base_paper_benchmark.build_arms", return_value={"hcad": arm}):
        res = run_mirage_benchmark(
            n_per_dataset=1,
            arms=("hcad",),
            llm_client=fake_llm,
            output_path=tmp_path / "mirage.json",
            checkpoint_path=tmp_path / "mirage_ckpt.jsonl",
        )
    assert res["arms"]["hcad"]["overall_accuracy"]["mean"] == 1.0
    sent_messages = fake_llm.chat.call_args[0][0]
    assert "Executive Clinical Summary" not in sent_messages[-1]["content"]
    assert "Therefore, the correct answer is" in sent_messages[-1]["content"]

    from src.core.prompt_builder import PromptBuilder
    direct_msgs = PromptBuilder().build_mcq_prompt("Q?", {"A": "X", "B": "Y"}, few_shot=False)
    assert "ONLY the letter" in direct_msgs[-1]["content"]


def test_compare_generators_aggregates_per_generator_runs(tmp_path):
    from src.evaluation.compare_generators import compare_generator_sources

    for idx, (tag, cb, dense, hcad) in enumerate([
        ("llama3.1:8b-instruct-q4_K_M", 63.5, 72.0, 77.5),
        ("gemma2:9b-instruct-q4_K_M", 68.0, 74.0, 79.2),
    ]):
        d = tmp_path / f"gen_{idx}"
        d.mkdir()
        (d / "base_paper_benchmark_results.json").write_text(json.dumps({
            "run_manifest": {
                "generator": {"model": tag, "label": f"{tag} (Zero-Retrieval / Closed-Book)"},
                "arms": {
                    "closed_book": f"{tag} (Zero-Retrieval / Closed-Book)",
                    "dense": "Dense RAG (S-PubMedBERT, top-5)",
                    "hcad": "HCAD-RAG",
                },
                "judges": [{"name": "ollama:qwen3:14b-q4_K_M"}],
            },
            "scoring_based_assessment": {
                f"{tag} (Zero-Retrieval / Closed-Book)": {
                    "comprehensiveness": cb, "diversity": cb - 10, "empowerment": cb,
                    "logical": cb + 5, "readability": cb + 5, "overall_score": cb,
                },
                "Dense RAG (S-PubMedBERT, top-5)": {
                    "comprehensiveness": dense, "diversity": dense - 8, "empowerment": dense,
                    "logical": dense + 4, "readability": dense + 4, "overall_score": dense,
                },
                "HCAD-RAG": {
                    "comprehensiveness": hcad, "diversity": hcad - 5, "empowerment": hcad,
                    "logical": hcad + 3, "readability": hcad + 3, "overall_score": hcad,
                },
            },
            "selection_based_assessment": {
                "hcad_vs_dense": {"decisive_win_rate_pct": 60.0},
            },
        }), encoding="utf-8")

    # Add full extended + ablation + mirage + medhallu test coverage
    for idx, (tag, cb, dense, hcad) in enumerate([
        ("llama3.1:8b-instruct-q4_K_M", 63.5, 72.0, 77.5),
        ("gemma2:9b-instruct-q4_K_M", 68.0, 74.0, 79.2),
    ]):
        d = tmp_path / f"gen_{idx}"
        data = json.loads((d / "base_paper_benchmark_results.json").read_text(encoding="utf-8"))
        data["run_manifest"]["arms"].update({
            "reranker": "Cross-Encoder Rerank RAG (MedCPT, top-5)",
            "graphrag": "GraphRAG (PrimeKG 2-hop + Dense, top-5)",
            "hcad_no_decoupling": "HCAD-RAG w/o Decoupling",
        })
        data["scoring_based_assessment"]["Cross-Encoder Rerank RAG (MedCPT, top-5)"] = {
            "comprehensiveness": dense + 1, "diversity": dense - 6, "empowerment": dense + 1,
            "logical": dense + 3, "readability": dense + 3, "overall_score": dense + 1,
        }
        data["scoring_based_assessment"]["GraphRAG (PrimeKG 2-hop + Dense, top-5)"] = {
            "comprehensiveness": dense + 1.5, "diversity": dense - 5, "empowerment": dense + 1,
            "logical": dense + 3, "readability": dense + 3, "overall_score": dense + 1.5,
        }
        data["scoring_based_assessment"]["HCAD-RAG w/o Decoupling"] = {
            "comprehensiveness": hcad - 3, "diversity": hcad - 7, "empowerment": hcad - 2,
            "logical": hcad - 1, "readability": hcad, "overall_score": hcad - 2.5,
        }
        (d / "base_paper_benchmark_results.json").write_text(json.dumps(data), encoding="utf-8")
        (d / "mirage_benchmark.json").write_text(json.dumps({
            "arms": {"closed_book": {"overall_accuracy": {"mean": 0.5}},
                     "hcad": {"overall_accuracy": {"mean": 0.65}}}
        }), encoding="utf-8")
        (d / "hallucination").mkdir(exist_ok=True)
        (d / "hallucination" / "medhallu_hcad-rag.json").write_text(
            json.dumps({"overall": {"hallucination_rate": 0.12}}), encoding="utf-8"
        )

    rows = compare_generator_sources(
        [tmp_path / "gen_0", tmp_path / "gen_1"],
        output_dir=tmp_path / "out",
        figures_dir=tmp_path / "figs",
    )
    assert len(rows) == 2
    assert rows[0]["delta_vs_dense"] == pytest.approx(5.5)
    assert rows[1]["delta_vs_dense"] == pytest.approx(5.2)
    assert rows[0]["graphrag"] == pytest.approx(73.5)
    assert (tmp_path / "out" / "table_generators_comparison.md").exists()
    assert (tmp_path / "figs" / "multi_generator_dimensions.png").exists()
    assert (tmp_path / "figs" / "multi_generator_overall.png").exists()
    assert (tmp_path / "figs" / "multi_generator_ablations.png").exists()
    assert (tmp_path / "figs" / "multi_generator_external.png").exists()


def test_frozen_question_sets_are_valid_disjoint_and_wired_in_notebook():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    fq_dir = root / "src" / "evaluation" / "frozen_questions"
    test_qs = json.loads((fq_dir / "paper_questions_n30_seed42_test.json").read_text(encoding="utf-8"))
    dev_qs = json.loads((fq_dir / "paper_questions_n60_seed42_dev.json").read_text(encoding="utf-8"))

    assert len(test_qs) == 30 and all(q.get("pool") == "test" for q in test_qs)
    assert len(dev_qs) == 60 and all(q.get("pool") == "dev" for q in dev_qs)
    test_ids = {q["source_chunk_id"] for q in test_qs}
    dev_ids = {q["source_chunk_id"] for q in dev_qs}
    assert test_ids.isdisjoint(dev_ids)

    nb = json.loads((root / "deploy" / "kaggle_triage.ipynb").read_text(encoding="utf-8"))
    env_cell = "".join(nb["cells"][6]["source"])
    assert "src/evaluation/frozen_questions/paper_questions_*.json" in env_cell
