"""Regression tests for deterministic temperature, active w/o Aniso ablation, and MIRAGE prompts."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch


class TestPostGen2Fixes(unittest.TestCase):
    def test_deterministic_temperature_and_config_id(self):
        import src.config as cfg
        from src.core.llm_client import UnifiedLLMClient
        from src.evaluation.run_base_paper_benchmark import _hcad_config_id

        self.assertEqual(cfg.LLM_TEMPERATURE, 0.0)
        self.assertEqual(UnifiedLLMClient().temperature, 0.0)

        cid_zero = _hcad_config_id()
        self.assertTrue(cid_zero.startswith("evidence-v4|"))
        self.assertIn("|temp=0", cid_zero)
        with patch.object(cfg, "LLM_TEMPERATURE", 0.1):
            self.assertNotEqual(_hcad_config_id(), cid_zero)

    def test_aniso_channel_weighting_differs_for_w_o_aniso_ablation(self):
        import numpy as np
        from src.config import (
            ABLATION_ENV,
            SCORE_WEIGHT_ENTITY,
            SCORE_WEIGHT_MODIFIER,
            SCORE_WEIGHT_RELATION,
        )
        from src.core.hcad_retriever import HCADRetriever

        env_no_aniso = ABLATION_ENV["hcad_no_aniso"]
        self.assertEqual(env_no_aniso["HCAD_TENSOR_MODE"], "static")
        self.assertEqual(env_no_aniso["HCAD_ANISO_CHANNEL_WEIGHTING"], "0")

        retriever = HCADRetriever.__new__(HCADRetriever)
        retriever.enable_decoupling = True
        retriever.enable_aniso = True
        retriever.enable_decision_gate = False
        retriever.top_k = 1
        retriever._tensor = None
        retriever._tensor_override = None
        retriever._last_tensor_inputs = None
        retriever._last_candidate_pool = None
        retriever._last_channel_sims = None
        retriever._last_query_presence = None
        retriever._last_dense_sims = None
        retriever._last_dense_weight = None
        retriever._last_stage_timings = {}
        retriever._last_gate_stats = None
        retriever._loaded = True
        retriever._graph = None
        retriever._hypergraph = None
        retriever._ner = SimpleNamespace(extract_entities=lambda _q: {})
        retriever._entity_linker = None
        retriever._relation_extractor = SimpleNamespace(extract_rules=lambda _q, _e: [])
        retriever._decision_gate = None
        retriever._filter = SimpleNamespace(filter_contexts=lambda cands, _scores, **_kw: list(cands))
        retriever._dense_anchors = lambda *a, **kw: []

        captured_weights = []
        q_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        c_vec = np.ones((1, 3, 3), dtype=np.float32)
        pres = np.ones((1, 3), dtype=bool)
        retriever._decoupler = SimpleNamespace(
            decouple=lambda *a, **kw: (q_vec, np.array([True, True, True], dtype=bool)),
            decouple_batch=lambda *a, **kw: (c_vec, pres),
            encode_texts=lambda docs: np.ones((len(docs), 3), dtype=np.float32),
        )

        def _fake_masked(*_a, **kw):
            captured_weights.append((kw["alpha"], kw["beta"], kw["gamma"]))
            return np.array([0.8], dtype=np.float32), np.array([[0.8, 0.8, 0.8]], dtype=np.float32)

        def _fake_batch(*_a, **kw):
            captured_weights.append((kw["alpha"], kw["beta"], kw["gamma"]))
            return np.array([0.8], dtype=np.float32)

        retriever._transformer = SimpleNamespace(
            compute_masked_similarities=_fake_masked,
            compute_batch_component_similarities=_fake_batch,
            compute_channel_similarities=lambda *a, **kw: np.array([[0.8, 0.8, 0.8]], dtype=np.float32),
        )
        retriever._get_candidate_contexts = lambda *a, **kw: [
            {"document": "Metformin treats T2DM.", "score": 0.9, "metadata": {}}
        ]
        retriever._ensure_components = lambda: None
        retriever._get_tensor = lambda: None
        retriever.get_query_embedding = lambda _q: q_vec

        with patch.dict(
            os.environ,
            {"HCAD_TENSOR_MODE": "static", "HCAD_DENSE_WEIGHT": "0.0"},
            clear=False,
        ):
            os.environ.pop("HCAD_ANISO_CHANNEL_WEIGHTING", None)
            retriever.retrieve("Does metformin treat T2DM?", k=-2.0)

        with patch.dict(
            os.environ,
            {**env_no_aniso, "HCAD_DENSE_WEIGHT": "0.0"},
            clear=False,
        ):
            retriever.retrieve("Does metformin treat T2DM?", k=-2.0)

        self.assertEqual(len(captured_weights), 2)
        self.assertEqual(
            captured_weights[0],
            (SCORE_WEIGHT_ENTITY, SCORE_WEIGHT_RELATION, SCORE_WEIGHT_MODIFIER),
        )
        self.assertEqual(captured_weights[1], (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
        self.assertNotEqual(captured_weights[0], captured_weights[1])

    def test_mirage_prompt_style_and_balanced_pubmedqa_prompt(self):
        from src.core.prompt_builder import PUBMEDQA_COT_EXEMPLARS, PromptBuilder
        from src.evaluation.external_benchmarks import _mirage_prompt_style

        self.assertEqual(
            _mirage_prompt_style("PubMedQA", {"A": "yes", "B": "no", "C": "maybe"}),
            "mcq_cot_yesno_v3",
        )
        self.assertEqual(
            _mirage_prompt_style("MedQA-USMLE", {"A": "X", "B": "Y", "C": "Z", "D": "W"}),
            "mcq_cot",
        )
        self.assertNotEqual(PUBMEDQA_COT_EXEMPLARS[0]["answer_letter"], "C")

        msgs = PromptBuilder().build_mcq_prompt(
            "Does intervention X improve mortality?",
            {"A": "yes", "B": "no", "C": "maybe"},
            contexts=[{"document": "Background monograph on mortality.", "score": 0.7}],
            few_shot=True,
        )
        user_msg = msgs[-1]["content"]
        self.assertIn("Supplementary Biomedical Snippets", user_msg)
        self.assertNotIn("Relevant Context:", user_msg)
        self.assertIn("NEVER merely because the snippets omit this exact study", user_msg)


if __name__ == "__main__":
    unittest.main()
