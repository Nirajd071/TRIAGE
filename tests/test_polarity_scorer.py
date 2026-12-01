"""Unit tests for polarity/negation/exclusion scoring and lexical hybrid fusion."""

import numpy as np
import pytest

from src.core.polarity_scorer import (
    classify_clinical_polarity,
    extract_exclusion_terms,
    polarity_adjustments,
    pool_bm25_normalized,
    strip_exclusion_terms,
)
from src.evaluation.polarity_benchmark import build_corpus, build_queries


def test_clinical_polarity_covers_all_curated_minimal_pairs():
    corpus = build_corpus()
    queries = build_queries()
    by_id = {d["id"]: d for d in corpus}

    for q in queries:
        gold = by_id[q["gold_id"]]
        opp = by_id[q["opposite_id"]]
        adj = polarity_adjustments(q["query"], [gold["text"], opp["text"]])
        assert adj[0] > adj[1], (
            f"Polarity scorer failed on {q['pair']} ({q['polarity_type']}/{q['phrasing']}): "
            f"gold={adj[0]:.3f} vs opp={adj[1]:.3f}"
        )


def test_metadata_polarity_overrides_ambiguous_text():
    assert classify_clinical_polarity("Drug X and Disease Y.", {"relation": "contraindication"}) == -1
    assert classify_clinical_polarity("Drug X and Disease Y.", {"relation": "indication"}) == 1
    assert classify_clinical_polarity("Metformin is not recommended for severe CKD.") == -1
    assert classify_clinical_polarity("Metformin is indicated for type 2 diabetes.") == 1


def test_exclusion_query_penalizes_affirmative_excluded_entity():
    q = "What therapy manages severe asthma without corticosteroids?"
    assert extract_exclusion_terms(q) == ["corticosteroids"]

    doc_pos = "Biologic therapy manages severe eosinophilic asthma in refractory patients."
    doc_neg = "Systemic corticosteroids manage severe asthma exacerbations."
    doc_explicit_neg = "Inhaled bronchodilators manage mild asthma without corticosteroids."
    adj = polarity_adjustments(q, [doc_pos, doc_neg, doc_explicit_neg])
    assert adj[0] > adj[1]
    assert adj[2] > adj[1]

    for broader in (
        "Asthma options other than corticosteroids",
        "Asthma regimens rather than steroids",
        "Therapies that do not involve chemotherapy",
    ):
        terms = extract_exclusion_terms(broader)
        assert terms
        stripped = strip_exclusion_terms(broader, terms)
        for t in terms:
            assert t not in stripped.lower()


def test_clause_level_negation_separates_both_negated_twins():
    q = "Which therapy does not lower blood pressure?"
    doc_gold = "Drug A elevates glucose, and it does not lower blood pressure."
    doc_opp = "Drug A does not elevate glucose, while it lowers blood pressure strongly."
    adj = polarity_adjustments(q, [doc_gold, doc_opp])
    assert adj[0] > adj[1]


def test_short_claim_negation_alignment_ignores_long_prose():
    q_neg = "Aspirin does not prevent this viral complication."
    c_neg = "Aspirin should not be given because it fails to prevent this complication."
    c_pos = "Aspirin is effective and prevents this viral complication."
    long_prose = " ".join(["clinical evidence sentence"] * 65 + ["without"] + ["details"] * 5)

    adj = polarity_adjustments(q_neg, [c_neg, c_pos, long_prose])
    assert adj[0] > 0
    assert adj[1] < 0
    assert adj[2] == 0.0


def test_pool_bm25_normalized_bounds_and_empty_match():
    docs = [
        "Metformin treats type 2 diabetes.",
        "Warfarin prevents thromboembolism.",
        "",
    ]
    scores = pool_bm25_normalized("metformin diabetes", docs)
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == 0.0
    assert scores[2] == 0.0
    assert np.all(pool_bm25_normalized("unseenxyz", docs) == 0.0)


def test_dense_anchors_skip_polarity_conflicting_vector_hit(monkeypatch):
    from src.core.hcad_retriever import HCADRetriever

    monkeypatch.setenv("HCAD_DENSE_ANCHOR_K", "1")
    monkeypatch.setenv("HCAD_DENSE_ANCHOR_MIN", "0.58")

    cands = [
        {"document": "Metformin is contraindicated in renal failure.", "source": "vector"},
        {"document": "Metformin is indicated for type 2 diabetes.", "source": "vector"},
    ]
    dense = np.array([0.92, 0.80], dtype=np.float32)
    phi = np.array([0.50, 0.78], dtype=np.float32)
    pol_adj = np.array([-0.35, 0.08], dtype=np.float32)

    anchors = HCADRetriever._dense_anchors(cands, dense, phi, pol_adj=pol_adj)
    assert [a["document"] for a in anchors] == [
        "Metformin is indicated for type 2 diabetes."
    ]


def test_config_toggles_and_anchor_floor(monkeypatch):
    from src.config import (
        DENSE_ANCHOR_MIN,
        GATE_MIN_RELEVANCE,
        RERANK_WEIGHT,
        cross_encoder_weight,
        gate_min_relevance,
        lex_weight,
        polarity_scoring_enabled,
    )

    monkeypatch.delenv("HCAD_DENSE_ANCHOR_MIN", raising=False)
    monkeypatch.delenv("HCAD_GATE_MIN_SCORE", raising=False)
    monkeypatch.delenv("HCAD_LEX_WEIGHT", raising=False)
    monkeypatch.delenv("HCAD_POLARITY_SCORING", raising=False)
    monkeypatch.delenv("HCAD_RERANK", raising=False)
    monkeypatch.delenv("HCAD_RERANK_WEIGHT", raising=False)
    assert DENSE_ANCHOR_MIN == pytest.approx(0.58)
    assert GATE_MIN_RELEVANCE == pytest.approx(0.52)
    assert RERANK_WEIGHT == pytest.approx(0.20)
    assert gate_min_relevance() == pytest.approx(0.52)
    assert lex_weight() == pytest.approx(0.20)
    assert cross_encoder_weight() == pytest.approx(0.20)
    assert polarity_scoring_enabled() is True

    monkeypatch.setenv("HCAD_LEX_WEIGHT", "0.0")
    monkeypatch.setenv("HCAD_POLARITY_SCORING", "0")
    monkeypatch.setenv("HCAD_RERANK", "0")
    assert lex_weight() == 0.0
    assert cross_encoder_weight() == 0.0
    assert polarity_scoring_enabled() is False


def test_cross_encoder_blend_and_ood_abstention_guard(monkeypatch):
    from types import SimpleNamespace
    import networkx as nx
    from src.core.anisotropic_transformer import AnisotropicTransformer
    from src.core.decision_gate import DecisionGate
    from src.core.hcad_retriever import HCADRetriever
    from src.core.statistical_filter import StatisticalFilter

    dim = 16
    q_vec = np.ones(dim, dtype=np.float32) / np.sqrt(dim)

    def _build_mock_retriever(docs, logits, doc_scale=0.55):
        r = HCADRetriever(graph=nx.Graph(), collection=None)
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
        r._decision_gate = DecisionGate(use_jev=False, min_relevance_score=0.52)
        r._cross_encoder = SimpleNamespace(
            score_pairs=lambda _q, sub_docs: np.array([logits[d] for d in sub_docs], dtype=np.float32)
        )
        r._get_candidate_contexts = lambda *_a, **_kw: [
            {"id": str(i), "document": d, "metadata": {}, "source": "vector"}
            for i, d in enumerate(docs)
        ]
        return r

    # 1. Cross-encoder rescues negated pair where dense scores are identical
    docs_pair = ["Drug A helps symptom X.", "Drug A never helps symptom X."]
    r_pair = _build_mock_retriever(docs_pair, {docs_pair[0]: -2.0, docs_pair[1]: 2.5})
    monkeypatch.setenv("HCAD_DECISION_GATE", "0")
    r_pair.retrieve("Which drug never helps symptom X?")
    assert r_pair._last_phi_scores[1] > r_pair._last_phi_scores[0]

    # 2. OOD guard abstains when all cross-encoder logits + dense + struct are low (>10 candidates)
    monkeypatch.delenv("HCAD_DECISION_GATE", raising=False)
    docs_ood = [f"Unrelated clinical snippet {i}" for i in range(12)]
    r_ood = _build_mock_retriever(docs_ood, {d: -3.0 for d in docs_ood}, doc_scale=0.50)
    r_ood._transformer.compute_masked_similarities = lambda *a, **kw: (
        np.full(len(docs_ood), 0.35, dtype=np.float32),
        np.full((len(docs_ood), 3), 0.35, dtype=np.float32),
    )
    assert r_ood.retrieve("Specific MedQA clinical vignette with no store support") == []

    # 3. Does NOT abstain when cross-encoder finds relevant doc (ce_prob >= 0.25)
    r_ok = _build_mock_retriever(docs_ood, {d: (1.5 if i == 0 else -3.0) for i, d in enumerate(docs_ood)}, doc_scale=0.65)
    r_ok._transformer.compute_masked_similarities = lambda *a, **kw: (
        np.full(len(docs_ood), 0.40, dtype=np.float32),
        np.full((len(docs_ood), 3), 0.40, dtype=np.float32),
    )
    out = r_ok.retrieve("In-domain query")
    assert len(out) >= 1 and out[0]["document"] == docs_ood[0]


def test_mixed_affirmative_and_negated_clause_nevir_separation():
    q = "Which compound lowered mortality but did not reduce bleeding?"
    doc_match = "Compound A lowered mortality, and it did not reduce bleeding."
    doc_flipped = "Compound B did not lower mortality, and it reduced bleeding."
    adj = polarity_adjustments(q, [doc_match, doc_flipped])
    assert adj[0] > adj[1]
