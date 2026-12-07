import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.evaluation.hallucination_evaluator import HallucinationEvaluator

class TestHallucinationEvaluator(unittest.TestCase):
    def test_scores_faithful_and_hallucinated_answers_as_paired_examples(self):
        evaluator = HallucinationEvaluator()
        evaluator._data = [
            {
                "Question": "What does the evidence show?",
                "Knowledge": ["Evidence one.", "Evidence two."],
                "Ground Truth": "A faithful answer.",
                "Hallucinated Answer": "An unsupported answer.",
                "Difficulty Level": "easy",
            }
        ]
        ollama = types.ModuleType("ollama")
        ollama.chat = MagicMock(
            side_effect=[
                SimpleNamespace(
                    message=SimpleNamespace(content="FAITHFUL")
                ),
                SimpleNamespace(
                    message=SimpleNamespace(content="HALLUCINATED")
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            sys.modules, {"ollama": ollama}
        ), patch(
            "src.evaluation.hallucination_evaluator.TABLES_DIR", Path(temp_dir)
        ), patch(
            "src.evaluation.hallucination_evaluator.HALLU_DIR", Path(temp_dir) / "h"
        ), patch(
            "src.wandb_tracking.WANDB_MODE", "disabled"
        ):
            result = evaluator.evaluate(
                SimpleNamespace(model="test-model"),
                num_samples=None,
                system_name="test",
            )

        self.assertEqual(result["num_samples"], 1)
        self.assertEqual(result["num_classifications"], 2)
        self.assertEqual(
            result["overall"],
            {
                "precision": 1.0,
                "recall": 1.0,
                "specificity": 1.0,
                "f1": 1.0,
                "accuracy": 1.0,
                "tp": 1,
                "fp": 0,
                "tn": 1,
                "fn": 0,
            },
        )
        prompt = ollama.chat.call_args_list[0].kwargs["messages"][1]["content"]
        self.assertIn("Evidence one.\nEvidence two.", prompt)
        self.assertFalse(any(key in result for key in ("context_quality", "hallucination_probability")))

    def test_invalid_model_output_is_not_counted_as_a_prediction(self):
        evaluator = HallucinationEvaluator()
        evaluator._data = [
            {
                "Question": "Question",
                "Knowledge": ["Knowledge"],
                "Ground Truth": "Faithful answer",
                "Hallucinated Answer": "False answer",
                "Difficulty Level": "easy",
            }
        ]
        ollama = types.ModuleType("ollama")
        ollama.chat = MagicMock(
            return_value=SimpleNamespace(
                message=SimpleNamespace(content="uncertain")
            )
        )

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            sys.modules, {"ollama": ollama}
        ), patch(
            "src.evaluation.hallucination_evaluator.TABLES_DIR", Path(temp_dir)
        ), patch(
            "src.evaluation.hallucination_evaluator.HALLU_DIR", Path(temp_dir) / "h"
        ), patch(
            "src.wandb_tracking.WANDB_MODE", "disabled"
        ):
            # An unparseable label must not abort the run (which previously
            # left NO output file); it is counted as invalid, never as a
            # prediction, and the result is still saved.
            result = evaluator.evaluate(SimpleNamespace(model="test-model"), num_samples=None)
            self.assertTrue(Path(result["output_path"]).exists())
        overall = result["overall"]
        self.assertEqual(overall["n_invalid"], 2)
        self.assertEqual((overall["tp"], overall["fp"], overall["tn"], overall["fn"]), (0, 0, 0, 0))

    def test_system_answers_mode_reports_hallucination_rate_not_f1(self):
        evaluator = HallucinationEvaluator()
        evaluator._data = [
            {"Question": f"Q{i}", "Knowledge": ["K"], "Ground Truth": "G",
             "Hallucinated Answer": "H", "Difficulty Level": lvl}
            for i, lvl in enumerate(["easy", "medium", "hard", "hard"])
        ]
        ollama = types.ModuleType("ollama")
        replies = iter(["HALLUCINATED", "FAITHFUL", "Faithful.", "HALLUCINATED"])
        ollama.chat = MagicMock(side_effect=lambda **kw: SimpleNamespace(
            message=SimpleNamespace(content=next(replies))))
        system = SimpleNamespace(retrieve_and_generate=lambda q: f"answer to {q}")
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            sys.modules, {"ollama": ollama}
        ), patch(
            "src.evaluation.hallucination_evaluator.TABLES_DIR", Path(temp_dir)
        ), patch(
            "src.evaluation.hallucination_evaluator.HALLU_DIR", Path(temp_dir) / "h"
        ), patch("src.wandb_tracking.WANDB_MODE", "disabled"):
            result = evaluator.evaluate(system, num_samples=None, system_name="HCAD-RAG",
                                        classifier_model="clf")
        self.assertEqual(result["evaluation_mode"], "system_answers")
        self.assertEqual(result["overall"]["hallucination_rate"], 0.5)
        self.assertNotIn("f1", result["overall"])
        self.assertEqual(result["hard"]["n_hallucinated"], 1)
        self.assertEqual(ollama.chat.call_args.kwargs["model"], "clf")

    def test_closed_book_label_with_slash_sanitizes_filename(self):
        from src.config import ARM_LABELS

        evaluator = HallucinationEvaluator()
        evaluator._data = [
            {"Question": "Q1", "Knowledge": ["K"], "Ground Truth": "G",
             "Hallucinated Answer": "H", "Difficulty Level": "easy"}
        ]
        ollama = types.ModuleType("ollama")
        ollama.chat = MagicMock(return_value={"message": {"content": "FAITHFUL"}})
        system = SimpleNamespace(retrieve_and_generate=lambda q: "answer")
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            sys.modules, {"ollama": ollama}
        ), patch(
            "src.evaluation.hallucination_evaluator.TABLES_DIR", Path(temp_dir)
        ), patch(
            "src.evaluation.hallucination_evaluator.HALLU_DIR", Path(temp_dir) / "h"
        ), patch("src.wandb_tracking.WANDB_MODE", "disabled"):
            result = evaluator.evaluate(
                system, num_samples=None, system_name=ARM_LABELS["closed_book"], classifier_model="clf"
            )
            self.assertTrue(Path(result["output_path"]).exists())
            self.assertNotIn("/_", result["output_path"])

    def test_system_answers_defaults_to_fixed_judge_not_generator(self):
        from src.config import JUDGE_OLLAMA_MODEL

        evaluator = HallucinationEvaluator()
        evaluator._data = [
            {"Question": "Q1", "Knowledge": ["K"], "Ground Truth": "G",
             "Hallucinated Answer": "H", "Difficulty Level": "easy"}
        ]
        ollama = types.ModuleType("ollama")
        ollama.chat = MagicMock(return_value={"message": {"content": "FAITHFUL"}})
        system = SimpleNamespace(
            model="gemma2:9b-instruct-q4_K_M",
            retrieve_and_generate=lambda q: "answer",
        )
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            sys.modules, {"ollama": ollama}
        ), patch(
            "src.evaluation.hallucination_evaluator.TABLES_DIR", Path(temp_dir)
        ), patch(
            "src.evaluation.hallucination_evaluator.HALLU_DIR", Path(temp_dir) / "h"
        ), patch("src.wandb_tracking.WANDB_MODE", "disabled"):
            result = evaluator.evaluate(system, num_samples=None, system_name="HCAD-RAG")
        self.assertEqual(result["classifier_model"], JUDGE_OLLAMA_MODEL)
        self.assertEqual(ollama.chat.call_args.kwargs["model"], JUDGE_OLLAMA_MODEL)

    def test_system_answers_uses_concise_qa_for_retrievers_and_closed_book(self):
        evaluator = HallucinationEvaluator()
        evaluator._data = [
            {"Question": "Does aspirin reduce mortality?", "Knowledge": ["Aspirin reduces mortality."],
             "Ground Truth": "Yes.", "Hallucinated Answer": "No.", "Difficulty Level": "easy"}
        ]
        ollama = types.ModuleType("ollama")
        ollama.chat = MagicMock(return_value={"message": {"content": "FAITHFUL"}})

        class _RetrieverSystem:
            model_name = "llama3.1:8b-instruct-q4_K_M"
            def retrieve(self, q):
                return [{"document": "Aspirin reduces mortality.", "score": 0.9}]
            def retrieve_and_generate(self, q):
                raise AssertionError("concise QA path should bypass 4-section clinical essay generation")

        fake_client = MagicMock()
        fake_client.chat.return_value = "Aspirin reduces mortality in acute coronary settings."

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            sys.modules, {"ollama": ollama}
        ), patch(
            "src.core.llm_client.UnifiedLLMClient", return_value=fake_client
        ) as mock_client_cls, patch(
            "src.evaluation.hallucination_evaluator.TABLES_DIR", Path(temp_dir)
        ), patch(
            "src.evaluation.hallucination_evaluator.HALLU_DIR", Path(temp_dir) / "h"
        ), patch("src.wandb_tracking.WANDB_MODE", "disabled"):
            result = evaluator.evaluate(_RetrieverSystem(), num_samples=None, system_name="HCAD-RAG")

        self.assertEqual(result["overall"]["hallucination_rate"], 0.0)
        self.assertEqual(mock_client_cls.call_args.kwargs["max_tokens"], 256)
        sent_messages = fake_client.chat.call_args[0][0]
        self.assertNotIn("Executive Clinical Summary", sent_messages[-1]["content"])
        self.assertIn("concise 2-3 sentence", sent_messages[-1]["content"])

        # Closed-book wrapper with closed_book_concise=True also uses concise prompt cleanly.
        fake_client.chat.reset_mock()
        closed = SimpleNamespace(
            model="llama3.1:8b-instruct-q4_K_M",
            closed_book_concise=True,
            retrieve_and_generate=MagicMock(side_effect=AssertionError("should use concise QA")),
        )
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            sys.modules, {"ollama": ollama}
        ), patch(
            "src.core.llm_client.UnifiedLLMClient", return_value=fake_client
        ), patch(
            "src.evaluation.hallucination_evaluator.TABLES_DIR", Path(temp_dir)
        ), patch(
            "src.evaluation.hallucination_evaluator.HALLU_DIR", Path(temp_dir) / "h2"
        ), patch("src.wandb_tracking.WANDB_MODE", "disabled"):
            evaluator.evaluate(closed, num_samples=None, system_name="Closed-Book")

        cb_messages = fake_client.chat.call_args[0][0]
        self.assertNotIn("Executive Clinical Summary", cb_messages[-1]["content"])
        self.assertIn("concise 2-3 sentence", cb_messages[-1]["content"])

    def test_system_answers_concise_ignores_stale_essay_checkpoint(self):
        import json
        from src.config import JUDGE_OLLAMA_MODEL, LLM_MODEL

        evaluator = HallucinationEvaluator()
        evaluator._data = [
            {"Question": "Q1", "Knowledge": ["K1"], "Ground Truth": "G1",
             "Hallucinated Answer": "H1", "Difficulty Level": "easy"}
        ]
        ollama = types.ModuleType("ollama")
        ollama.chat = MagicMock(return_value={"message": {"content": "FAITHFUL"}})

        class _RetrieverSystem:
            model_name = LLM_MODEL
            def retrieve(self, q):
                return [{"document": "K1", "score": 0.9}]
            def retrieve_and_generate(self, q):
                raise AssertionError("concise QA path should bypass retrieve_and_generate")

        fake_client = MagicMock()
        fake_client.chat.return_value = "Short grounded answer."

        with tempfile.TemporaryDirectory() as temp_dir:
            hallu_dir = Path(temp_dir) / "h"
            hallu_dir.mkdir(parents=True, exist_ok=True)
            ckpt = hallu_dir / "medhallu_hcad-rag_system_answers_checkpoint.jsonl"
            ckpt.write_text(json.dumps({
                "sample_index": 0, "difficulty": "easy", "predictions": [True],
                "actual": [None], "seed": 42, "n_requested": None,
                "classifier_model": JUDGE_OLLAMA_MODEL, "system_model": LLM_MODEL,
            }) + "\n", encoding="utf-8")

            with patch.dict(sys.modules, {"ollama": ollama}), patch(
                "src.core.llm_client.UnifiedLLMClient", return_value=fake_client
            ), patch(
                "src.evaluation.hallucination_evaluator.TABLES_DIR", Path(temp_dir)
            ), patch(
                "src.evaluation.hallucination_evaluator.HALLU_DIR", hallu_dir
            ), patch("src.wandb_tracking.WANDB_MODE", "disabled"):
                result = evaluator.evaluate(_RetrieverSystem(), num_samples=None, system_name="HCAD-RAG")

            self.assertEqual(fake_client.chat.call_count, 1)
            self.assertEqual(result["overall"]["hallucination_rate"], 0.0)
            written = [json.loads(l) for l in ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(written[-1].get("prompt_style"), "concise_qa")

    def test_system_answers_runs_two_phase_generation_before_classification(self):
        evaluator = HallucinationEvaluator()
        evaluator._data = [
            {"Question": f"Q{i}", "Knowledge": [f"K{i}"], "Ground Truth": f"G{i}",
             "Hallucinated Answer": f"H{i}", "Difficulty Level": "easy"}
            for i in range(3)
        ]
        call_trace = []

        class _RetrieverSystem:
            model_name = "llama3.1:8b-instruct-q4_K_M"
            def retrieve(self, q):
                return [{"document": q, "score": 0.9}]
            def retrieve_and_generate(self, q):
                raise AssertionError("should use concise two-phase generation")

        def _fake_gen(msgs):
            call_trace.append("gen")
            return "concise factual answer"

        fake_client = MagicMock()
        fake_client.chat.side_effect = _fake_gen

        def _fake_clf(**kw):
            call_trace.append("clf")
            return {"message": {"content": "FAITHFUL"}}

        ollama = types.ModuleType("ollama")
        ollama.chat = MagicMock(side_effect=_fake_clf)

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            sys.modules, {"ollama": ollama}
        ), patch(
            "src.core.llm_client.UnifiedLLMClient", return_value=fake_client
        ), patch(
            "src.evaluation.hallucination_evaluator.TABLES_DIR", Path(temp_dir)
        ), patch(
            "src.evaluation.hallucination_evaluator.HALLU_DIR", Path(temp_dir) / "h"
        ), patch("src.wandb_tracking.WANDB_MODE", "disabled"):
            res = evaluator.evaluate(_RetrieverSystem(), num_samples=None, system_name="Dense RAG")

        self.assertEqual(call_trace, ["gen", "gen", "gen", "clf", "clf", "clf"])
        self.assertEqual(res["overall"]["hallucination_rate"], 0.0)

    def test_hallucination_prompt_marks_honest_abstention_faithful(self):
        from src.core.prompt_builder import PromptBuilder

        msgs = PromptBuilder().build_hallucination_prompt(
            "Does Drug X prevent Y?",
            "The retrieved evidence does not provide information on whether Drug X prevents Y.",
            "Drug X prevented Y in 50 patients.",
        )
        self.assertIn("FAITHFUL rather than HALLUCINATED", msgs[-1]["content"])
        self.assertIn("Honest abstention", msgs[0]["content"])

    def test_system_answers_tracks_abstentions_and_invalidates_v1_checkpoint(self):
        import json
        from src.config import JUDGE_OLLAMA_MODEL, LLM_MODEL

        evaluator = HallucinationEvaluator()
        evaluator._data = [
            {"Question": "Q0", "Knowledge": ["K0"], "Ground Truth": "G0",
             "Hallucinated Answer": "H0", "Difficulty Level": "easy"},
            {"Question": "Q1", "Knowledge": ["K1"], "Ground Truth": "G1",
             "Hallucinated Answer": "H1", "Difficulty Level": "hard"},
        ]

        class _RetrieverSystem:
            model_name = LLM_MODEL
            def retrieve(self, q):
                return [{"document": "K", "score": 0.9}]
            def retrieve_and_generate(self, q):
                raise AssertionError("concise QA path should bypass retrieve_and_generate")

        fake_client = MagicMock()

        def _fake_clf(**kw):
            prompt = kw["messages"][-1]["content"]
            label = "FAITHFUL" if "does not provide information" in prompt else "HALLUCINATED"
            return {"message": {"content": label}}

        ollama = types.ModuleType("ollama")
        ollama.chat = MagicMock(side_effect=_fake_clf)

        with tempfile.TemporaryDirectory() as temp_dir:
            hallu_dir = Path(temp_dir) / "h"
            hallu_dir.mkdir(parents=True, exist_ok=True)
            # Pre-populated gen cache (Concise QA) should be reused cleanly without LLM gen calls.
            gen_cache = hallu_dir / "medhallu_hcad-rag_gen_cache.jsonl"
            gen_rows = [
                {
                    "sample_index": 0, "seed": 42, "n_requested": None,
                    "system_model": LLM_MODEL, "prompt_style": "concise_qa",
                    "generated": "The retrieved evidence does not provide information on this question.",
                },
                {
                    "sample_index": 1, "seed": 42, "n_requested": None,
                    "system_model": LLM_MODEL, "prompt_style": "concise_qa",
                    "generated": "Drug X increases risk of myocardial infarction.",
                },
            ]
            gen_cache.write_text("\n".join(json.dumps(r) for r in gen_rows) + "\n", encoding="utf-8")

            # Legacy v1 classifier checkpoint lacks classifier_prompt_version == 2 and must re-classify.
            ckpt = hallu_dir / "medhallu_hcad-rag_system_answers_checkpoint.jsonl"
            ckpt.write_text(json.dumps({
                "sample_index": 0, "difficulty": "easy", "predictions": [True],
                "actual": [None], "seed": 42, "n_requested": None,
                "classifier_model": JUDGE_OLLAMA_MODEL, "system_model": LLM_MODEL,
                "prompt_style": "concise_qa",
            }) + "\n", encoding="utf-8")

            with patch.dict(sys.modules, {"ollama": ollama}), patch(
                "src.core.llm_client.UnifiedLLMClient", return_value=fake_client
            ), patch(
                "src.evaluation.hallucination_evaluator.TABLES_DIR", Path(temp_dir)
            ), patch(
                "src.evaluation.hallucination_evaluator.HALLU_DIR", hallu_dir
            ), patch("src.wandb_tracking.WANDB_MODE", "disabled"):
                res = evaluator.evaluate(_RetrieverSystem(), num_samples=None, system_name="HCAD-RAG")

            self.assertEqual(fake_client.chat.call_count, 0)
            self.assertEqual(ollama.chat.call_count, 2)
            overall = res["overall"]
            self.assertEqual(overall["n"], 2)
            self.assertEqual(overall["n_abstained"], 1)
            self.assertEqual(overall["abstention_rate"], 0.5)
            self.assertEqual(overall["n_grounded_answered"], 1)
            self.assertEqual(overall["n_grounded_hallucinated"], 1)
            self.assertEqual(overall["grounded_hallucination_rate"], 1.0)
            self.assertEqual(overall["hallucination_rate"], 0.5)

            written = [json.loads(l) for l in ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(written[-1].get("classifier_prompt_version"), 2)

if __name__ == "__main__":
    unittest.main()
