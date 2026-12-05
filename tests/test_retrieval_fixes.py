"""Unit tests for pre-Gen1 retrieval, OOD abstention, checkpoint, and ablation fixes."""
from __future__ import annotations

import json
from types import SimpleNamespace

import networkx as nx
import numpy as np


def test_prose_anchor_selected_when_k_ge_2(monkeypatch):
    from src.core.hcad_retriever import HCADRetriever

    monkeypatch.setenv("HCAD_DENSE_ANCHOR_K", "2")
    monkeypatch.setenv("HCAD_DENSE_ANCHOR_MIN", "0.58")

    cands = [
        {"document": "Metformin is indicated for diabetes.", "source": "vector", "metadata": {"relation": "indication"}},
        {"document": "Metformin is contraindicated in renal failure.", "source": "vector", "metadata": {"relation": "contraindication"}},
        {"document": "Clinical guideline prose paragraph on metformin.", "source": "vector", "metadata": {"doc_type": "clinical_text", "source": "textbooks"}},
    ]
    dense = np.array([0.91, 0.88, 0.72], dtype=np.float32)
    phi = np.array([0.85, 0.80, 0.65], dtype=np.float32)

    anchors = HCADRetriever._dense_anchors(cands, dense, phi)
    assert len(anchors) == 2
    assert any((a.get("metadata") or {}).get("doc_type") == "clinical_text" for a in anchors)
    assert anchors[0]["document"] == "Metformin is indicated for diabetes."


def test_prose_filtered_vector_query_and_two_hop_expansion():
    from src.core.hcad_retriever import HCADRetriever
    from src.core.hypergraph_builder import HypergraphBuilder

    g = nx.MultiDiGraph()
    g.add_node("A", name="DrugA", node_type="drug")
    g.add_node("B", name="BridgeB", node_type="protein")
    g.add_node("C", name="DiseaseC", node_type="disease")
    g.add_edge("A", "B", relation="drug_protein", weight=0.9)
    g.add_edge("B", "C", relation="disease_protein", weight=0.9)
    g.name_to_node = {"DrugA": "A", "BridgeB": "B", "DiseaseC": "C"}

    class _FakeCollection:
        def query(self, query_embeddings, n_results=5, where=None):
            if where == {"doc_type": "clinical_text"}:
                return {
                    "documents": [["Detailed clinical prose about DrugA and DiseaseC."]],
                    "metadatas": [[{"doc_type": "clinical_text", "source": "textbooks"}]],
                    "distances": [[0.22]],
                }
            return {
                "documents": [["DrugA targets or binds protein BridgeB."]],
                "metadatas": [[{"head_name": "DrugA", "relation": "drug_protein", "tail_name": "BridgeB"}]],
                "distances": [[0.10]],
            }

    r = HCADRetriever(
        graph=SimpleNamespace(graph=g, name_to_node=g.name_to_node),
        collection=_FakeCollection(),
    )
    r._decoupler = SimpleNamespace(_model=SimpleNamespace(encode=lambda texts, **_kw: np.ones((len(texts), 8), dtype=np.float32)))
    r._hypergraph = HypergraphBuilder(g)
    r._fact_index = None

    cands = r._get_candidate_contexts(
        "How does DrugA relate to DiseaseC?",
        {"Chemical": [{"text": "DrugA"}]},
        n_vector=5,
        relations=[],
    )
    docs = [c["document"] for c in cands]
    assert "Detailed clinical prose about DrugA and DiseaseC." in docs
    assert any("BridgeB" in d and "DiseaseC" in d for d in docs)


def test_pre_gate_headroom_and_calibrated_ood_guard(monkeypatch):
    from src.core.anisotropic_transformer import AnisotropicTransformer
    from src.core.decision_gate import DecisionGate
    from src.core.hcad_retriever import HCADRetriever
    from src.core.statistical_filter import StatisticalFilter
    from src.data.triple_text import triple_to_sentence

    dim = 16
    q_vec = np.ones(dim, dtype=np.float32) / np.sqrt(dim)

    def _mock_retriever(cands, logits, doc_scale=0.78, k=0.0):
        r = HCADRetriever(graph=nx.Graph(), collection=None, k=k)
        r._ner = SimpleNamespace(extract_entities=lambda _t: {})
        r._relation_extractor = SimpleNamespace(extract_rules=lambda _q, _e: [])
        r._decoupler = SimpleNamespace(
            decouple=lambda _t, **_kw: (np.stack([q_vec, q_vec, q_vec]), np.array([True, False, False])),
            decouple_batch=lambda d, **_kw: (
                np.tile(np.stack([q_vec, q_vec, q_vec]), (len(d), 1, 1)),
                np.tile([True, False, False], (len(d), 1)),
            ),
            encode_texts=lambda texts: np.asarray(
                [q_vec if len(texts) == 1 else q_vec * doc_scale for _ in texts],
                dtype=np.float32,
            ),
        )
        r._transformer = AnisotropicTransformer(dim=dim)
        r._filter = StatisticalFilter(k=0.0)
        r._decision_gate = DecisionGate(use_jev=False, min_relevance_score=0.25)
        r._cross_encoder = SimpleNamespace(
            score_pairs=lambda _q, sub_docs: np.array([logits[d] for d in sub_docs], dtype=np.float32)
        )
        r._get_candidate_contexts = lambda *_a, **_kw: list(cands)
        return r

    # 1. Calibrated OOD guard abstains even when dense cosine is 0.78 (< 0.82)
    ood_cands = [
        {"id": str(i), "document": f"Off-corpus PubMed study {i}", "metadata": {}, "source": "vector"}
        for i in range(12)
    ]
    r_ood = _mock_retriever(ood_cands, {c["document"]: -3.0 for c in ood_cands}, doc_scale=0.78)
    r_ood._transformer.compute_masked_similarities = lambda *a, **kw: (
        np.full(len(ood_cands), 0.35, dtype=np.float32),
        np.full((len(ood_cands), 3), 0.35, dtype=np.float32),
    )
    assert r_ood.retrieve("Specific study finding not in store") == []

    # 2. Grouping 5 shared-(head, relation) triples does not starve the prompt below 5 items
    grouped_cands = [
        {
            "document": triple_to_sentence("DrugA", "indication", f"Cond{i}"),
            "metadata": {"head_name": "DrugA", "relation": "indication", "tail_name": f"Cond{i}"},
            "source": "graph_hyperedge",
        }
        for i in range(5)
    ] + [
        {
            "document": f"Supporting passage {i}.",
            "metadata": {"doc_type": "clinical_text", "source": "pmc"},
            "source": "vector",
        }
        for i in range(4)
    ]
    monkeypatch.setenv("HCAD_GROUP_FACTS", "1")
    monkeypatch.setenv("HCAD_DENSE_ANCHOR_K", "0")
    r_grp = _mock_retriever(grouped_cands, {c["document"]: 1.5 for c in grouped_cands}, doc_scale=0.70, k=-2.0)
    r_grp._transformer.compute_masked_similarities = lambda *a, **kw: (
        np.linspace(0.90, 0.60, len(grouped_cands), dtype=np.float32),
        np.full((len(grouped_cands), 3), 0.75, dtype=np.float32),
    )
    out = r_grp.retrieve("What does DrugA treat?", k=-2.0)
    assert len(out) == 5
    assert len(out[0]["metadata"]["grouped_tails"]) == 5


def test_ablation_and_config_fingerprint_and_compare_generators(tmp_path):
    from src.config import ABLATION_ENV
    from src.evaluation.compare_generators import summarize_generator_run
    from src.evaluation.run_base_paper_benchmark import _hcad_config_id

    assert ABLATION_ENV["hcad_no_aniso"]["HCAD_TENSOR_MODE"] == "static"
    assert _hcad_config_id().startswith("evidence-v4|")

    run_dir = tmp_path / "run"
    (run_dir / "hallucination").mkdir(parents=True)
    (run_dir / "base_paper_benchmark_results.json").write_text(json.dumps({
        "run_manifest": {"generator": {"model": "llama3.1:8b-instruct-q4_K_M"}, "judges": [{"name": "qwen3"}]},
        "scoring_based_assessment": {"HCAD-RAG": {"overall_score": 77.0}},
    }), encoding="utf-8")
    (run_dir / "hallucination" / "medhallu_hcad-rag.json").write_text(
        json.dumps({"overall": {"hallucination_rate": 0.795}}), encoding="utf-8"
    )
    (run_dir / "hallucination" / "medhallu_dense_rag_s-pubmedbert_top-5.json").write_text(
        json.dumps({"overall": {"hallucination_rate": 0.83}}), encoding="utf-8"
    )
    summary, _ = summarize_generator_run(run_dir)
    assert summary["medhallu_hal_rate"] == 0.795
    assert summary["medhallu_dense_hal_rate"] == 0.83


def test_mirage_checkpoint_prunes_out_of_sample_ids(tmp_path, monkeypatch):
    from src.evaluation import external_benchmarks
    from src.evaluation.run_base_paper_benchmark import _hcad_config_id

    samples = [
        {
            "id": "pubmedqa_1",
            "dataset": "PubMedQA",
            "question": "Q1?",
            "retrieval_query": "Q1?",
            "options": {"A": "yes", "B": "no", "C": "maybe"},
            "gold_letter": "A",
        }
    ]
    ckpt = tmp_path / "mirage_checkpoint.jsonl"
    out = tmp_path / "mirage_benchmark.json"
    cfg_id = _hcad_config_id()
    rec_keep = {
        "id": "pubmedqa_1", "dataset": "PubMedQA", "gold_letter": "A",
        "arms": ["closed_book"], "model": "m", "n_per_dataset": 1,
        "hcad_config_id": cfg_id, "prompt_style": "mcq_cot_yesno_v2",
        "results": {"closed_book": {"pred": "A", "correct": 1, "abstained": 0, "retrieval_abstained": 0}},
    }
    rec_stale_id = {**rec_keep, "id": "pubmedqa_999"}
    ckpt.write_text(json.dumps(rec_keep) + "\n" + json.dumps(rec_stale_id) + "\n", encoding="utf-8")

    monkeypatch.setattr(external_benchmarks, "_load_mirage_samples", lambda n_per_dataset=50: samples)
    monkeypatch.setattr(external_benchmarks, "LLM_MODEL", "m")
    res = external_benchmarks.run_mirage_benchmark(
        n_per_dataset=1,
        arms=("closed_book",),
        output_path=out,
        checkpoint_path=ckpt,
        llm_client=SimpleNamespace(chat=lambda *_a, **_kw: "A"),
    )
    assert res["n_total"] == 1
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 1
