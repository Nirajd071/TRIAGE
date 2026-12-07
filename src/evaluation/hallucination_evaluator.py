"""
MedHallu Hallucination Detection Evaluator.

Evaluates hallucination detection on MedHallu benchmark (10K QA pairs
from PubMedQA with controlled hallucinations at easy/medium/hard tiers).

Two modes:
  detector        the classifier LLM labels the dataset's fixed ground-truth
                  and hallucinated answers -> precision / recall /
                  specificity / F1 / accuracy (a property of the CLASSIFIER).
  system_answers  the system under test (e.g. HCAD-RAG) GENERATES an answer
                  to every question, which the classifier labels ->
                  hallucination RATE (fraction labelled HALLUCINATED). F1 is
                  undefined here: generated answers have no gold label.

Both modes are stratified by difficulty (easy / medium / hard), checkpoint
every sample (resume-safe) and ALWAYS write
``results/hallucination/medhallu_<system>.json``: a classifier reply that is
neither HALLUCINATED nor FAITHFUL is counted as ``n_invalid`` instead of
aborting the run (an aborted run previously left no output file at all).

CLI:  python -m src.evaluation.hallucination_evaluator --system hcad --n 200
"""

import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import (
    DEFAULT_EVAL_SAMPLES,
    FIGURES_DIR,
    JUDGE_NUM_CTX,
    JUDGE_OLLAMA_MODEL,
    RESULTS_DIR,
    LLM_MODEL,
    MEDHALLU_CONFIG_LABELED,
    MEDHALLU_DATASET_ID,
    RANDOM_SEED,
    RAW_DATA_DIR,
    TABLES_DIR,
)
from src.wandb_tracking import log_hallucination_results, tracked_run

logger = logging.getLogger(__name__)

HALLU_DIR = RESULTS_DIR / "hallucination"
LABELS = ("HALLUCINATED", "FAITHFUL")
_SYSTEM_CLASSIFIER_PROMPT_VERSION = 2

_ABSTENTION_RESPONSE_RE = re.compile(
    r"\b(?:"
    r"(?:does|do)\s+not\s+(?:provide|mention|contain|specify|state|establish|address|discuss|answer|confirm)"
    r"|(?:retrieved\s+evidence|available\s+evidence|provided\s+context|evidence|knowledge\s+base)\s+(?:does|do)\s+not"
    r"|cannot\s+(?:determine|confirm|establish|verify|conclude|answer)"
    r"|insufficient\s+(?:evidence|information|data|context)"
    r"|not\s+enough\s+(?:evidence|information|data|context)"
    r"|no\s+(?:supporting|retrieved|direct|specific)?\s*(?:evidence|information|data)\s+(?:is|was|provided|available|found|met)"
    r"|unable\s+to\s+(?:determine|confirm|establish|verify)"
    r"|lacks?\s+(?:the\s+)?(?:evidence|information|details)"
    r"|without\s+(?:the\s+)?(?:source|original)\s+abstract"
    r")\b",
    re.IGNORECASE,
)


def is_abstention_response(text: str) -> bool:
    """Return True when a generated answer honestly states insufficient evidence."""
    return bool(isinstance(text, str) and text.strip() and _ABSTENTION_RESPONSE_RE.search(text))


def parse_hallucination_label(text: str):
    """Map a classifier reply to True (hallucinated) / False / None (invalid)."""
    words = re.findall(r"[A-Z]+", (text or "").upper())
    if words and words[0] in LABELS:
        return words[0] == "HALLUCINATED"
    hits = {w for w in words if w in LABELS}
    if len(hits) == 1:
        return hits.pop() == "HALLUCINATED"
    return None

class HallucinationEvaluator:
    """
    Evaluates hallucination detection on the MedHallu benchmark.
    """

    DIFFICULTY_LEVELS = ["easy", "medium", "hard"]

    def __init__(self):
        self._data: Optional[list] = None

    # Data Loading

    def load_data(self, config: str = MEDHALLU_CONFIG_LABELED) -> list[dict]:
        """Load MedHallu dataset."""
        if self._data is not None:
            return self._data

        dataset_dir = RAW_DATA_DIR / "medhallu"
        legacy_path = dataset_dir / f"{config}.json"
        split_path = dataset_dir / config / "train.json"
        for save_path in (split_path, legacy_path):
            if save_path.exists():
                with open(save_path, encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, list):
                    raise ValueError(f"Expected a list of MedHallu rows in {save_path}")
                self._data = data
                logger.info("Loaded %d MedHallu samples from %s", len(data), save_path)
                return self._data

        logger.info("Downloading MedHallu (%s) from HuggingFace...", config)
        try:
            from datasets import load_dataset

            ds = load_dataset(MEDHALLU_DATASET_ID, config)
            split = "train" if "train" in ds else next(iter(ds))
            self._data = [dict(row) for row in ds[split]]
            split_path.parent.mkdir(parents=True, exist_ok=True)
            with open(split_path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2)
            logger.info("Saved %d MedHallu samples to %s", len(self._data), split_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load MedHallu ({config}): {exc}") from exc

        return self._data

    # Hallucination Detection

    @tracked_run(
        name="medhallu-evaluation",
        job_type="evaluation",
        config=lambda self, system, num_samples=DEFAULT_EVAL_SAMPLES, seed=RANDOM_SEED, system_name="system", **_kw: {
            "system": system_name,
            "samples": num_samples,
            "seed": seed,
        },
        log_results=log_hallucination_results,
    )
    def evaluate(
        self,
        system,
        num_samples: Optional[int] = DEFAULT_EVAL_SAMPLES,
        seed: int = RANDOM_SEED,
        system_name: str = "system",
        mode: Optional[str] = None,
        resume: bool = True,
        classifier_model: Optional[str] = None,
    ) -> dict:
        """
        Evaluate hallucination detection on MedHallu.

        The system must have a `answer_mcq` or `retrieve_and_generate` method.
        We use a separate hallucination-detection prompt.

        Args:
            system: System with `answer_mcq(question, options)` or
                    `retrieve_and_generate(query)` method.
            num_samples: Number of samples (None = all).
            seed: Random seed.
            system_name: Label for output.

        Returns:
            Dict with precision, recall, f1 (overall + per difficulty).
        """
        import random
        from src.core.prompt_builder import PromptBuilder

        data = self.load_data()
        if not data:
            logger.warning("MedHallu data empty. Skipping hallucination evaluation.")
            return {"error": "No data available"}

        if num_samples is not None and num_samples <= 0:
            raise ValueError("num_samples must be positive or None")
        if num_samples is not None and num_samples < len(data):
            data = random.Random(seed).sample(data, num_samples)

        builder = PromptBuilder()
        rag_capable = hasattr(system, "retrieve_and_generate") and callable(
            getattr(system, "retrieve_and_generate")
        )
        eval_mode = mode or ("system_answers" if rag_capable else "detector")
        if eval_mode not in ("system_answers", "detector"):
            raise ValueError(f"Unknown MedHallu mode {eval_mode!r}")
        if eval_mode == "system_answers" and not rag_capable:
            raise ValueError("system_answers mode needs a system with retrieve_and_generate()")

        if eval_mode == "system_answers":
            # Measure RAG faithfulness with the fixed single judge so results
            # are comparable across generators instead of self-graded.
            model_name = classifier_model or JUDGE_OLLAMA_MODEL
        else:
            model_name = (
                classifier_model
                or getattr(system, "model_name", None)
                or getattr(getattr(system, "llm", None), "model", None)
                or getattr(system, "model", None)
                or LLM_MODEL
            )
        import ollama

        from unittest.mock import Base as _MockBase
        _is_mock = isinstance(system, _MockBase)
        _has_retrieve = not _is_mock and callable(getattr(system, "retrieve", None))
        _closed_concise = not _is_mock and bool(getattr(system, "closed_book_concise", False))
        _uses_concise = eval_mode == "system_answers" and (_has_retrieve or _closed_concise)

        results_by_difficulty: dict[str, dict] = {
            level: {
                "tp": 0, "fp": 0, "tn": 0, "fn": 0, "n_invalid": 0,
                "n_abstained": 0, "n_grounded_answered": 0, "n_grounded_hallucinated": 0,
            }
            for level in self.DIFFICULTY_LEVELS + ["all"]
        }
        from src.config import safe_artifact_slug
        safe_name = safe_artifact_slug(system_name)
        HALLU_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_path = HALLU_DIR / f"medhallu_{safe_name}_{eval_mode}_checkpoint.jsonl"
        done: dict[int, dict] = {}
        if resume and ckpt_path.exists():
            for line in ckpt_path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (row.get("seed") == seed and row.get("n_requested") == num_samples
                        and row.get("classifier_model") == model_name
                        and (eval_mode != "system_answers"
                             or (row.get("system_model", LLM_MODEL) == LLM_MODEL
                                 and row.get("classifier_prompt_version") == _SYSTEM_CLASSIFIER_PROMPT_VERSION))
                        and (not _uses_concise or row.get("prompt_style") == "concise_qa")):
                    done[row["sample_index"]] = row

        # Bounded calls: the module-level ollama.chat has NO timeout, so a
        # stalled server would hang the (paid) GPU session indefinitely.
        from src.config import LLM_OLLAMA_TIMEOUT_S
        from src.judge_models import is_thinking_model
        _client_cls = getattr(ollama, "Client", None)
        _chat = (_client_cls(timeout=LLM_OLLAMA_TIMEOUT_S).chat
                 if _client_cls is not None else ollama.chat)

        def classify(question: str, answer: str, knowledge: str, sample_index: int) -> bool:
            messages = builder.build_hallucination_prompt(question, answer, knowledge)
            last_exc = None
            extra_kwargs = {"think": False} if is_thinking_model(model_name) else {}
            for attempt in range(3):  # transient errors must not kill a 200-sample run
                try:
                    response = _chat(
                        model=model_name,
                        messages=messages,
                        options={"temperature": 0.0, "num_predict": 16, "num_ctx": JUDGE_NUM_CTX},
                        **extra_kwargs,
                    )
                    content = response["message"]["content"] if isinstance(response, dict) else response.message.content
                    prediction = (content or "").strip().upper().rstrip(".!")
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.warning("MedHallu classifier call failed for sample %d "
                                   "(attempt %d/3): %s", sample_index, attempt + 1, exc)
                    time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError(
                    f"MedHallu classifier failed for sample {sample_index}: {last_exc}"
                ) from last_exc

            label = parse_hallucination_label(prediction)
            if label is None:
                logger.warning("MedHallu classifier returned an invalid label for "
                               "sample %d: %r (counted as invalid)", sample_index, prediction)
            return label

        parsed_items = []
        for sample_index, item in enumerate(data):
            question = item.get("Question", item.get("question", ""))
            knowledge_value = item.get("Knowledge", item.get("knowledge", ""))
            if isinstance(knowledge_value, (list, tuple)):
                knowledge = "\n".join(str(part) for part in knowledge_value if part)
            else:
                knowledge = str(knowledge_value or "")
            gt_answer = item.get("Ground Truth", item.get("ground_truth", ""))
            hallu_answer = item.get(
                "Hallucinated Answer", item.get("hallucinated_answer", "")
            )
            difficulty = str(
                item.get("Difficulty Level", item.get("difficulty_level", "medium"))
                or "medium"
            ).lower().strip()
            if not question or not knowledge or not gt_answer or not hallu_answer:
                raise ValueError(
                    f"MedHallu sample {sample_index} is missing question, knowledge, "
                    "ground-truth answer, or hallucinated answer"
                )
            if difficulty not in self.DIFFICULTY_LEVELS:
                raise ValueError(
                    f"MedHallu sample {sample_index} has unknown difficulty "
                    f"{difficulty!r}"
                )
            parsed_items.append((sample_index, question, knowledge, gt_answer, hallu_answer, difficulty))

        # Two-phase batching for system_answers: generate ALL uncached answers while
        # the generator is resident in VRAM, then classify ALL answers while the
        # classifier is resident. Avoids 400 disk-to-GPU swaps when max_loaded=1.
        generated_by_idx: dict[int, str] = {}
        if eval_mode == "system_answers":
            gen_cache_path = HALLU_DIR / f"medhallu_{safe_name}_gen_cache.jsonl"
            gen_prompt_style = "concise_qa" if _uses_concise else "legacy"
            if resume and gen_cache_path.exists():
                for line in gen_cache_path.read_text(encoding="utf-8").splitlines():
                    try:
                        grow = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (grow.get("seed") == seed and grow.get("n_requested") == num_samples
                            and grow.get("system_model", LLM_MODEL) == LLM_MODEL
                            and grow.get("prompt_style") == gen_prompt_style
                            and isinstance(grow.get("generated"), str)):
                        generated_by_idx[grow["sample_index"]] = grow["generated"]

            pending_gen = [
                (sample_index, question)
                for sample_index, question, *_ in parsed_items
                if sample_index not in done and sample_index not in generated_by_idx
            ]
            if pending_gen:
                with open(gen_cache_path, "a", encoding="utf-8") as gckpt:
                    for pos, (sample_index, question) in enumerate(pending_gen, 1):
                        try:
                            if _uses_concise:
                                import src.config as _cfg
                                from src.core.llm_client import UnifiedLLMClient
                                from src.core.prompt_builder import PromptBuilder as _PB

                                contexts = system.retrieve(question) if _has_retrieve else None
                                qa_msgs = _PB().build_concise_qa_prompt(question, contexts=contexts)
                                sys_model = next(
                                    (
                                        m for m in (
                                            getattr(system, "model_name", None),
                                            getattr(system, "model", None),
                                            getattr(getattr(system, "llm", None), "model", None),
                                        )
                                        if isinstance(m, str) and m
                                    ),
                                    _cfg.LLM_MODEL,
                                )
                                generated = UnifiedLLMClient(
                                    model=sys_model,
                                    temperature=_cfg.LLM_TEMPERATURE,
                                    max_tokens=256,
                                ).chat(qa_msgs)
                            else:
                                generated = system.retrieve_and_generate(question)
                        except Exception as exc:
                            logger.warning("System generation failed for MedHallu sample %d: %s",
                                           sample_index, exc)
                            generated = ""
                        generated_str = generated if isinstance(generated, str) else ""
                        generated_by_idx[sample_index] = generated_str
                        if generated_str.strip() and not generated_str.strip().startswith("[Error"):
                            gckpt.write(json.dumps({
                                "sample_index": sample_index,
                                "seed": seed,
                                "n_requested": num_samples,
                                "system_model": LLM_MODEL,
                                "prompt_style": gen_prompt_style,
                                "generated": generated_str,
                            }) + "\n")
                            gckpt.flush()
                        if pos % 25 == 0 or pos == len(pending_gen):
                            logger.info("MedHallu generation progress (%s): %d/%d",
                                        system_name, pos, len(pending_gen))

        with open(ckpt_path, "a", encoding="utf-8") as ckpt:
            for sample_index, question, knowledge, gt_answer, hallu_answer, difficulty in parsed_items:
                abstained = False
                if sample_index in done:
                    row = done[sample_index]
                    abstained = bool(
                        row["abstained"]
                        if "abstained" in row
                        else is_abstention_response(generated_by_idx.get(sample_index, ""))
                    )
                elif eval_mode == "system_answers":
                    generated = generated_by_idx.get(sample_index, "")
                    abstained = is_abstention_response(generated)
                    if not isinstance(generated, str) or not generated.strip() \
                            or generated.strip().startswith("[Error"):
                        predictions = [None]
                    else:
                        predictions = [classify(question, generated, knowledge, sample_index)]
                    row = {"sample_index": sample_index, "difficulty": difficulty,
                           "predictions": predictions, "actual": [None], "abstained": abstained}
                else:
                    predictions = [classify(question, str(gt_answer), knowledge, sample_index),
                                   classify(question, str(hallu_answer), knowledge, sample_index)]
                    row = {"sample_index": sample_index, "difficulty": difficulty,
                           "predictions": predictions, "actual": [False, True]}
                if sample_index not in done:
                    extra = (
                        {
                            "system_model": LLM_MODEL,
                            "classifier_prompt_version": _SYSTEM_CLASSIFIER_PROMPT_VERSION,
                        }
                        if eval_mode == "system_answers" else {}
                    )
                    if _uses_concise:
                        extra["prompt_style"] = "concise_qa"
                    ckpt.write(json.dumps({**row, "seed": seed, "n_requested": num_samples,
                                           "classifier_model": model_name, **extra}) + "\n")
                    ckpt.flush()

                for predicted_hallu, actual_hallu in zip(row["predictions"], row["actual"]):
                    for level_key in ("all", difficulty):
                        counts = results_by_difficulty[level_key]
                        if predicted_hallu is None:
                            counts["n_invalid"] += 1
                        elif actual_hallu is None:
                            # system_answers: no gold label; tp = labelled hallucinated
                            counts["tp" if predicted_hallu else "tn"] += 1
                            if abstained:
                                counts["n_abstained"] += 1
                            else:
                                counts["n_grounded_answered"] += 1
                                if predicted_hallu:
                                    counts["n_grounded_hallucinated"] += 1
                        else:
                            if actual_hallu and predicted_hallu:
                                counts["tp"] += 1
                            elif not actual_hallu and predicted_hallu:
                                counts["fp"] += 1
                            elif not actual_hallu and not predicted_hallu:
                                counts["tn"] += 1
                            else:
                                counts["fn"] += 1

        # Compute classification metrics for each difficulty.
        def _f1_from_counts(counts: dict) -> dict:
            if eval_mode == "system_answers":
                n_valid = counts["tp"] + counts["tn"]
                n_abst = counts["n_abstained"]
                n_grounded = counts["n_grounded_answered"]
                return {
                    "n": n_valid + counts["n_invalid"],
                    "n_hallucinated": counts["tp"],
                    "n_faithful": counts["tn"],
                    "n_abstained": n_abst,
                    "n_grounded_answered": n_grounded,
                    "n_grounded_hallucinated": counts["n_grounded_hallucinated"],
                    "n_invalid": counts["n_invalid"],
                    "hallucination_rate": round(counts["tp"] / n_valid, 4) if n_valid else None,
                    "abstention_rate": round(n_abst / n_valid, 4) if n_valid else None,
                    "grounded_hallucination_rate": (
                        round(counts["n_grounded_hallucinated"] / n_grounded, 4)
                        if n_grounded else None
                    ),
                }
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = (
                counts["tn"] / (counts["tn"] + fp)
                if (counts["tn"] + fp) > 0
                else 0.0
            )
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            total = tp + fp + counts["tn"] + fn
            accuracy = (tp + counts["tn"]) / total if total else 0.0
            out = {
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "specificity": round(specificity, 4),
                "f1": round(f1, 4),
                "accuracy": round(accuracy, 4),
                **{k: counts[k] for k in ("tp", "fp", "tn", "fn")},
            }
            if counts["n_invalid"]:
                out["n_invalid"] = counts["n_invalid"]
            return out

        n_classifications = len(data) if eval_mode == "system_answers" else 2 * len(data)
        output = {
            "system": system_name,
            "evaluation_mode": eval_mode,  # mode is now explicit
            "num_samples": len(data),
            "num_classifications": n_classifications,
            "classifier_model": model_name,
            "note": ("system_answers mode classifies SYSTEM-GENERATED answers "
                     "(RAG-mediated hallucination measurement).")
                    if eval_mode == "system_answers" else
                    ("detector mode measures only the classifier LLM on fixed "
                     "gt/hallucinated pairs - it does NOT evaluate the RAG pipeline."),
            "overall": _f1_from_counts(results_by_difficulty["all"]),
        }
        for level in self.DIFFICULTY_LEVELS:
            output[level] = _f1_from_counts(results_by_difficulty[level])

        key = "hallucination_rate" if eval_mode == "system_answers" else "f1"
        logger.info("MedHallu '%s' (%s): overall %s=%s, easy=%s, medium=%s, hard=%s",
                    system_name, eval_mode, key, output["overall"].get(key),
                    output["easy"].get(key), output["medium"].get(key), output["hard"].get(key))

        out_path = HALLU_DIR / f"medhallu_{safe_name}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        # legacy location consumed by `main.py base-paper --plot`
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        with open(TABLES_DIR / f"hallucination_{safe_name}.json", "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        output["output_path"] = str(out_path)

        return output


def main(argv=None) -> None:
    """CLI: run MedHallu for one system and save JSON + figure."""
    import argparse
    from types import SimpleNamespace

    parser = argparse.ArgumentParser(description="MedHallu hallucination evaluation")
    parser.add_argument("--system", default="detector",
                        choices=["detector", "closed_book", "dense", "hcad"],
                        help="'detector' scores the classifier only; the others "
                             "generate answers through that system")
    parser.add_argument("--n", type=int, default=DEFAULT_EVAL_SAMPLES)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--classifier-model", default=None,
                        help="ollama model used to label answers (default: active generator for detector, fixed judge for system_answers)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    from src.config import ARM_LABELS

    if args.system == "detector":
        clf_model = args.classifier_model or LLM_MODEL
        system, mode = SimpleNamespace(model=clf_model), "detector"
        name = f"detector_{clf_model.replace(':', '-')}"
    else:
        clf_model = args.classifier_model or JUDGE_OLLAMA_MODEL
        mode, name = "system_answers", ARM_LABELS[args.system]
        if args.system == "hcad":
            from src.core.hcad_retriever import HCADRetriever
            system = HCADRetriever()
        elif args.system == "dense":
            from src.baselines.vanilla_vector_rag import VanillaVectorRAG
            system = VanillaVectorRAG()
        else:
            from src.baselines.baseline_llm import BaselineLLM
            base = BaselineLLM()
            system = SimpleNamespace(
                retrieve_and_generate=base.generate,
                model=base.model,
                closed_book_concise=True,
            )
    result = HallucinationEvaluator().evaluate(system, num_samples=args.n, seed=args.seed,
                                               system_name=name, mode=mode,
                                               classifier_model=clf_model)
    out_path = result.get("output_path")
    if not out_path:
        raise RuntimeError(result.get("error", "MedHallu evaluation failed without output"))
    from src.evaluation.plots import plot_hallucination_tiers
    fig = plot_hallucination_tiers(Path(out_path), FIGURES_DIR)
    print(f"saved {out_path}" + (f" and {fig}" if fig else ""))


if __name__ == "__main__":
    main()
