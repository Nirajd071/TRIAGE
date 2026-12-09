"""Unit tests for MIRAGE clinical retrieval, vignette polarity, and corpus ingestion fixes."""
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import networkx as nx
import numpy as np


def test_sparse_candidates_toggle_and_config_id(monkeypatch):
    import src.config as cfg
    from src.evaluation.run_base_paper_benchmark import _hcad_config_id

    assert cfg.SPARSE_CANDIDATES == 15
    assert cfg.sparse_candidates() == 15

    monkeypatch.setenv("HCAD_SPARSE_CANDIDATES", "0")
    assert cfg.sparse_candidates() == 0
    cid0 = _hcad_config_id()
    assert cid0.startswith("evidence-v4|")
    assert "|sc=0|temp=" in cid0

    monkeypatch.setenv("HCAD_SPARSE_CANDIDATES", "25")
    assert cfg.sparse_candidates() == 25
    assert "|sc=25|temp=" in _hcad_config_id()

    monkeypatch.setenv("HCAD_SPARSE_CANDIDATES", "bad-int")
    assert cfg.sparse_candidates() == cfg.SPARSE_CANDIDATES


def test_build_mcq_retrieval_query_appends_options_for_medqa_and_skips_yesno():
    from src.core.prompt_builder import PromptBuilder

    vignette = "A 55-year-old man presents with acute substernal chest pain."
    medqa_opts = {
        "D": "Proton pump inhibitor",
        "A": "Aspirin",
        "C": "Furosemide",
        "B": "Warfarin",
    }
    q_medqa = PromptBuilder.build_mcq_retrieval_query(vignette, medqa_opts)
    assert q_medqa.startswith(vignette)
    assert "Options: Aspirin; Warfarin; Furosemide; Proton pump inhibitor" in q_medqa

    ynm_opts = {"A": "yes", "B": "no", "C": "maybe"}
    assert PromptBuilder.build_mcq_retrieval_query("Does aspirin prevent MI?", ynm_opts) == "Does aspirin prevent MI?"

    yn_opts = {"A": "yes", "B": "no"}
    assert PromptBuilder.build_mcq_retrieval_query("Is gene X upregulated?", yn_opts) == "Is gene X upregulated?"


def test_hcad_retriever_injects_global_bm25_clinical_text_candidates(monkeypatch):
    from src.baselines.sparse_retrievers import BM25Index
    from src.core.hcad_retriever import HCADRetriever
    from src.core.hypergraph_builder import HypergraphBuilder

    monkeypatch.setenv("HCAD_SPARSE_CANDIDATES", "5")
    g = nx.MultiDiGraph()
    g.add_node("D", name="Wegener", node_type="disease")
    g.name_to_node = {"Wegener": "D"}

    dense_kg = "Wegener is a disease entity in PrimeKG."
    bm25_prose = "Granulomatosis with polyangiitis shows necrotizing vasculitis and PR3-ANCA positivity."
    bm25_kg = "Cyclophosphamide is indicated for Granulomatosis with polyangiitis."

    class _CollectionWithCount:
        def query(self, query_embeddings, n_results=5, where=None):
            if where == {"doc_type": "clinical_text"}:
                return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
            return {
                "documents": [[dense_kg]],
                "metadatas": [[{"head_name": "Wegener", "relation": "disease_disease", "tail_name": "Wegener"}]],
                "distances": [[0.20]],
            }

    bm25 = BM25Index(
        documents=[dense_kg, bm25_prose, bm25_kg],
        ids=["kg1", "sp1", "kg2"],
        metadatas=[
            {"doc_type": "kg_triple", "source": "primekg"},
            {"doc_type": "clinical_text", "source": "statpearls"},
            {"head_name": "Cyclophosphamide", "relation": "indication", "tail_name": "Granulomatosis with polyangiitis"},
        ],
    )

    r = HCADRetriever(
        graph=SimpleNamespace(graph=g, name_to_node=g.name_to_node),
        collection=_CollectionWithCount(),
        bm25_index=bm25,
    )
    r._decoupler = SimpleNamespace(
        _model=SimpleNamespace(encode=lambda texts, **_kw: np.ones((len(texts), 8), dtype=np.float32))
    )
    r._hypergraph = HypergraphBuilder(g)
    r._fact_index = None

    cands = r._get_candidate_contexts(
        "necrotizing vasculitis PR3-ANCA Cyclophosphamide",
        {},
        n_vector=5,
        relations=[],
    )
    docs = [c["document"] for c in cands]
    assert bm25_prose in docs
    assert bm25_kg in docs
    # BM25 prose chunk comes ahead of non-prose KG triples so it survives pool truncation
    assert docs.index(bm25_prose) < docs.index(dense_kg)
    # BM25 hits leave dense_score unset so _dense_similarities encodes real cosine (never BM25 score)
    prose_hit = next(c for c in cands if c["document"] == bm25_prose)
    assert prose_hit["source"] == "vector"
    assert "dense_score" not in prose_hit

    # Lightweight mocks without .get/.count never fail in lazy BM25 lookup
    r_mock = HCADRetriever(
        graph=SimpleNamespace(graph=g, name_to_node=g.name_to_node),
        collection=_CollectionWithCount(),
    )
    assert r_mock._get_bm25_index() is None


def test_dense_anchors_boost_prose_only_on_clinical_vignettes(monkeypatch):
    from src.core.hcad_retriever import HCADRetriever

    monkeypatch.setenv("HCAD_DENSE_ANCHOR_K", "1")
    monkeypatch.setenv("HCAD_DENSE_ANCHOR_MIN", "0.58")

    cands = [
        {"document": "DrugA is a drug.", "source": "vector", "metadata": {"relation": "indication"}},
        {"document": "StatPearls management guideline 1.", "source": "vector", "metadata": {"doc_type": "clinical_text", "source": "statpearls"}},
        {"document": "StatPearls pathophysiology guideline 2.", "source": "vector", "metadata": {"doc_type": "clinical_text", "source": "statpearls"}},
        {"document": "Conflicting contraindication text.", "source": "vector", "metadata": {"doc_type": "clinical_text", "source": "textbooks"}},
        {"document": "Unrelated low-score prose.", "source": "vector", "metadata": {"doc_type": "clinical_text", "source": "textbooks"}},
        {"document": "Hyperedge triple not from vector.", "source": "graph_hyperedge", "metadata": {}},
    ]
    dense = np.array([0.82, 0.56, 0.53, 0.79, 0.35, 0.90], dtype=np.float32)
    phi = np.array([0.75, 0.62, 0.60, 0.40, 0.30, 0.70], dtype=np.float32)
    pol_adj = np.array([0.0, 0.0, 0.0, -0.35, 0.0, 0.0], dtype=np.float32)

    short_anchors = HCADRetriever._dense_anchors(
        cands, dense, phi, pol_adj=pol_adj, query="What drug treats condition X?"
    )
    assert len(short_anchors) == 1
    assert short_anchors[0]["document"] == "DrugA is a drug."

    long_vignette = " ".join(["clinical vignette detail"] * 25)  # 75 words > 40
    vignette_anchors = HCADRetriever._dense_anchors(
        cands, dense, phi, pol_adj=pol_adj, query=long_vignette
    )
    anchor_docs = [a["document"] for a in vignette_anchors]
    assert len(vignette_anchors) == 3
    assert "DrugA is a drug." in anchor_docs
    assert "StatPearls management guideline 1." in anchor_docs
    assert "StatPearls pathophysiology guideline 2." in anchor_docs
    assert "Conflicting contraindication text." not in anchor_docs
    assert "Unrelated low-score prose." not in anchor_docs
    assert "Hyperedge triple not from vector." not in anchor_docs


def test_polarity_adjustments_vignette_guard_preserves_nevir_and_excluir():
    from src.core.polarity_scorer import (
        EXCLUSION_CONFLICT_PENALTY,
        NEG_CONFLICT_PENALTY,
        polarity_adjustments,
    )

    # 1. Pairwise NevIR (n=2 <= 10) still penalizes mismatched negation even if > 40 words
    long_neg_pair_q = " ".join(["patient"] * 45) + " does not have beta blockers prescribed"
    pos_pair_doc = "Patient has beta blockers prescribed."
    neg_pair_doc = "Patient does not have beta blockers prescribed."
    adj_pair = polarity_adjustments(long_neg_pair_q, [neg_pair_doc, pos_pair_doc])
    assert float(adj_pair[0]) > 0.0
    assert float(adj_pair[1]) <= NEG_CONFLICT_PENALTY

    # 2. ExcluIR short query in >10-doc store still penalizes excluded term
    adj_excl = polarity_adjustments(
        "What manages severe asthma without corticosteroids?",
        ["Oral corticosteroids treat severe asthma."] + ["Neutral spacer doc"] * 12,
    )
    assert float(adj_excl[0]) == EXCLUSION_CONFLICT_PENALTY

    # 3. Full-store (>10 docs) USMLE vignette (>40 words) with pertinent negatives
    #    never falsely penalizes positive StatPearls / textbook passages
    usmle_vignette = (
        "A 62-year-old man presents with progressive dyspnea and pleuritic chest pain. "
        "He has calf swelling after a long flight, without fever, chills, or hemoptysis. "
        "He has no history of coronary disease and does not smoke tobacco or drink alcohol. "
        "Vital signs show tachycardia and mild hypoxemia on room air during examination."
    )
    assert len(usmle_vignette.split()) > 40
    docs = [
        "Pulmonary embolism commonly presents with dyspnea, tachycardia, calf swelling, and occasional low-grade fever.",
        "Anticoagulation with heparin prevents clot propagation in acute pulmonary embolism.",
    ] + [f"Background filler clinical passage {i}." for i in range(12)]
    adj_vig = polarity_adjustments(usmle_vignette, docs)
    assert float(adj_vig[0]) >= 0.0
    assert float(adj_vig[1]) >= 0.0


def test_pubmedqa_exemplars_balanced_and_evidence_source_labels():
    from src.core.prompt_builder import PUBMEDQA_COT_EXEMPLARS, _evidence_source

    letters = [ex["answer_letter"] for ex in PUBMEDQA_COT_EXEMPLARS]
    assert len(letters) == 4
    assert letters[0] == "B"
    assert letters.count("B") >= 2
    assert "A" in letters and "C" in letters

    assert _evidence_source({"source": "vector", "metadata": {"source": "statpearls"}}) == "StatPearls clinical reference"
    assert _evidence_source({"source": "vector", "metadata": {"source": "pubmed"}}) == "PubMed abstract"
    assert _evidence_source({"source": "vector", "metadata": {"source": "textbooks"}}) == "Medical textbook"


def test_mirage_benchmark_option_aware_retrieval_and_checkpoint_invalidation(tmp_path):
    from src.config import LLM_MODEL
    from src.evaluation.external_benchmarks import run_mirage_benchmark
    from src.evaluation.run_base_paper_benchmark import BenchmarkArm, _hcad_config_id

    samples = [
        {
            "id": "medqa_0",
            "dataset": "MedQA-USMLE",
            "question": "A 40-year-old presents with weight gain and purple striae.\n\nOptions:\nA. Cushing syndrome\nB. Addison disease",
            "retrieval_query": "A 40-year-old presents with weight gain and purple striae.",
            "retrieval_context_query": (
                "A 40-year-old presents with weight gain and purple striae.\n"
                "Options: Cushing syndrome; Addison disease"
            ),
            "options": {"A": "Cushing syndrome", "B": "Addison disease"},
            "gold_letter": "A",
        },
        {
            "id": "pubmedqa_0",
            "dataset": "PubMedQA",
            "question": "Does drug X improve survival?\n\nOptions:\nA. yes\nB. no\nC. maybe",
            "retrieval_query": "Does drug X improve survival?",
            "retrieval_context_query": "Does drug X improve survival?",
            "options": {"A": "yes", "B": "no", "C": "maybe"},
            "gold_letter": "B",
        },
    ]

    # Seed legacy checkpoint lacking retrieval_style="option_aware_v2"
    ckpt = tmp_path / "mirage_ckpt.jsonl"
    legacy_row = {
        "id": "medqa_0",
        "dataset": "MedQA-USMLE",
        "gold_letter": "A",
        "arms": ["hcad"],
        "model": LLM_MODEL,
        "n_per_dataset": 1,
        "hcad_config_id": _hcad_config_id(),
        "prompt_style": "mcq_cot",
        "results": {"hcad": {"pred": "B", "correct": 0, "abstained": 0}},
    }
    ckpt.write_text(json.dumps(legacy_row) + "\n", encoding="utf-8")

    seen_queries = []
    arm = BenchmarkArm(
        arm_id="hcad",
        label="HCAD-RAG",
        retrieve=lambda q: seen_queries.append(q) or [{"document": "Supporting text.", "score": 0.9, "source": "vector", "metadata": {"source": "statpearls"}}],
        build_messages=lambda q, ctx: [{"role": "user", "content": q}],
        env={},
    )
    seen_prompts = []

    def _fake_chat(msgs, **_kw):
        seen_prompts.append(msgs[-1]["content"])
        return "Therefore, the correct answer is A." if len(seen_prompts) == 1 else "Therefore, the correct answer is B."

    fake_llm = MagicMock()
    fake_llm.chat.side_effect = _fake_chat

    with patch("src.evaluation.external_benchmarks._load_mirage_samples", return_value=samples), \
         patch("src.evaluation.run_base_paper_benchmark.build_arms", return_value={"hcad": arm}):
        res = run_mirage_benchmark(
            n_per_dataset=1,
            arms=("hcad",),
            llm_client=fake_llm,
            output_path=tmp_path / "mirage.json",
            checkpoint_path=ckpt,
        )

    # Legacy checkpoint row was invalidated and re-evaluated with option-aware retrieval
    assert res["arms"]["hcad"]["overall_accuracy"]["mean"] == 1.0
    assert "Options: Cushing syndrome; Addison disease" in seen_queries[0]
    assert seen_queries[1] == "Does drug X improve survival?"
    # Clean stem appears in prompt without duplicating options inside the stem before Options: block
    assert seen_prompts[0].count("Cushing syndrome") == 1

    saved_rows = [json.loads(ln) for ln in ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all(r.get("retrieval_style") == "option_aware_v2" for r in saved_rows)


def test_download_statpearls_fallback_pubmed_unlabeled_and_vector_id_prefixes(tmp_path):
    from src.data.build_vector_store import ingest_clinical_chunks
    from src.data.download_datasets import download_pubmed_unlabeled, download_statpearls

    fake_sp_rows = [
        {"id": "art\\1", "title": "Pneumonia", "contents": "Community-acquired pneumonia presentation and treatment."},
    ]
    fake_pm_rows = [
        {
            "pubid": 9991,
            "question": "DO NOT INDEX THIS QUESTION",
            "long_answer": "DO NOT INDEX THIS ANSWER",
            "final_decision": "no",
            "context": {"contexts": ["First abstract sentence about trial outcomes.", "Second abstract sentence showing no difference."]},
        }
    ]

    called = []

    def _fake_load_dataset(ds_id, config_name=None, split="train"):
        called.append((ds_id, config_name, split))
        if ds_id == "pankajrajdeo/statpearls":
            raise RuntimeError("mirror unavailable")
        if ds_id == "MilyaShams/MedRAG_statpearls":
            return fake_sp_rows
        if ds_id == "qiaojin/PubMedQA" and config_name == "pqa_unlabeled":
            return fake_pm_rows
        raise AssertionError(f"Unexpected dataset call: {ds_id}")

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = _fake_load_dataset

    with patch("src.data.download_datasets.PROCESSED_DATA_DIR", tmp_path), \
         patch.dict(sys.modules, {"datasets": fake_datasets_mod}):
        sp_path = download_statpearls(force=True)
        pm_path = download_pubmed_unlabeled(force=True)

    sp_rec = json.loads(sp_path.read_text(encoding="utf-8").strip())
    assert sp_rec["source"] == "statpearls"
    assert "\\" not in sp_rec["doc_id"]

    pm_raw = pm_path.read_text(encoding="utf-8").strip()
    pm_rec = json.loads(pm_raw)
    assert pm_rec["source"] == "pubmed"
    assert "DO NOT INDEX" not in pm_raw
    assert "First abstract sentence" in pm_rec["text"]

    # Verify unique ID prefixes in build_vector_store.ingest_clinical_chunks
    upserted_ids = []
    mock_col = MagicMock()
    mock_col.count.return_value = 2
    mock_col.upsert.side_effect = lambda **kw: upserted_ids.extend(kw["ids"])
    fake_model = SimpleNamespace(encode=lambda texts, **_kw: np.ones((len(texts), 4), dtype=np.float32))

    with patch("src.data.build_vector_store._get_shared_model", return_value=fake_model):
        ingest_clinical_chunks(collection=mock_col, chunks_path=sp_path, batch_size=10, source_tag="statpearls")
        ingest_clinical_chunks(collection=mock_col, chunks_path=pm_path, batch_size=10, source_tag="pubmed")

    assert any(i.startswith("sp_") for i in upserted_ids)
    assert any(i.startswith("pm_") for i in upserted_ids)


def test_cmd_prepare_incremental_skips_present_corpora():
    from src.main import cmd_prepare

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "data" / "vectordb").mkdir(parents=True)
        (root / "data" / "vectordb" / "chroma.sqlite3").write_bytes(b"sqlite")
        (root / "data" / "processed").mkdir(parents=True)
        (root / "data" / "processed" / "primekg_graph.gpickle").write_bytes(b"gpickle")
        (root / "data" / "processed" / "chunks.jsonl").write_text("", encoding="utf-8")
        (root / "data" / "processed" / "textbook_chunks.jsonl").write_text("", encoding="utf-8")
        (root / "data" / "processed" / "statpearls_chunks.jsonl").write_text("", encoding="utf-8")
        (root / "data" / "processed" / "pubmed_unlabeled_chunks.jsonl").write_text("", encoding="utf-8")

        class _FakeIncrementalCol:
            def count(self):
                return 100

            def get(self, where=None, limit=1):
                src = (where or {}).get("source")
                # pmc + textbooks already exist; statpearls + pubmed do not
                return {"ids": [f"{src}_1"]} if src in ("pmc", "textbooks") else {"ids": []}

        download_module = types.ModuleType("src.data.download_datasets")
        download_module.download_all = MagicMock(return_value={})
        graph_module = types.ModuleType("src.data.build_knowledge_graph")
        graph_module.load_knowledge_graph = MagicMock(return_value=SimpleNamespace(graph=nx.MultiDiGraph()))
        vector_module = types.ModuleType("src.data.build_vector_store")
        vector_module.load_vector_store = MagicMock(return_value=_FakeIncrementalCol())
        vector_module.build_vector_store = MagicMock()
        vector_module.ingest_clinical_chunks = MagicMock(return_value=10)
        linker_module = types.ModuleType("src.core.entity_linker")
        linker_module.SapBERTLinker = lambda: SimpleNamespace(node_names=[], build_index=lambda _g: None)

        with (
            patch.dict(sys.modules, {
                "src.data.download_datasets": download_module,
                "src.data.build_knowledge_graph": graph_module,
                "src.data.build_vector_store": vector_module,
                "src.core.entity_linker": linker_module,
            }),
            patch("src.config.PROJECT_ROOT", root),
            patch("src.config.VECTORDB_DIR", root / "data" / "vectordb"),
            patch("src.config.PROCESSED_DATA_DIR", root / "data" / "processed"),
            patch("src.config.BM25_INDEX_PATH", root / "data" / "bm25" / "bm25_index.pkl"),
            patch("src.main.print"),
        ):
            cmd_prepare(SimpleNamespace(
                rebuild=False,
                max_rows=None,
                include_textbooks=True,
                include_statpearls=True,
                include_pubmed_abstracts=True,
                include_mirage_corpus=False,
            ))

    only_calls = [c.kwargs.get("only") for c in download_module.download_all.call_args_list]
    assert "primekg" not in only_calls
    assert "pmc" not in only_calls
    assert "textbooks" not in only_calls
    assert "statpearls" in only_calls
    assert "pubmed_unlabeled" in only_calls
    ingested_tags = [c.kwargs.get("source_tag") for c in vector_module.ingest_clinical_chunks.call_args_list]
    assert ingested_tags == ["statpearls", "pubmed"]
