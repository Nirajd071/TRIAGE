"""Aggregate multi-generator benchmark results & draw cross-generator paper charts.

Reads Kaggle ``results*.zip`` archives or local ``results/`` directories
produced across ``GENERATOR_MODEL_INDEX = 0..3`` and renders:
  - ``table_generators_comparison.{csv,md}`` & ``generators_comparison.json``
  - ``multi_generator_dimensions.png`` (5-panel Hyper-RAG Fig. 3 style chart
    comparing Closed-Book, BM25, Dense, Hybrid, HCAD-RAG across generators)
  - ``multi_generator_overall.png`` (Overall rubric scores + decisive win rates)

Usage:
    python -m src.evaluation.compare_generators results_llama.zip results_gemma.zip ...
"""
from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.config import FIGURES_DIR, RESULTS_DIR
from src.evaluation import plots
from src.generator_models import find_generator_model

DIMS_5 = ("comprehensiveness", "diversity", "empowerment", "logical", "readability")
ARM_KEYS = ("closed_book", "bm25", "dense", "hybrid", "reranker", "graphrag", "hcad")
ABLATION_KEYS = ("hcad_no_decoupling", "hcad_no_gs", "hcad_no_gate", "hcad_no_aniso")
ARM_DISPLAY = {
    "closed_book": "Closed-Book",
    "bm25": "BM25 RAG",
    "dense": "Dense RAG",
    "hybrid": "Hybrid RAG",
    "reranker": "MedCPT-Rerank",
    "graphrag": "GraphRAG",
    "hcad": "HCAD-RAG",
    "hcad_no_decoupling": "w/o Decoupling",
    "hcad_no_gs": "w/o Soft GS",
    "hcad_no_gate": "w/o Gate",
    "hcad_no_aniso": "w/o Aniso",
}
ARM_COLORS = plots.ARM_PALETTE_BY_KEY


def _read_json_from_source(source: Path, rel_path: str) -> Optional[Dict[str, Any]]:
    if source.is_file() and source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            matches = [n for n in zf.namelist() if n.endswith(rel_path) and "quarantine" not in n]
            if not matches:
                return None
            chosen = sorted(matches, key=len)[0]
            return json.loads(zf.read(chosen).decode("utf-8"))
    if source.is_dir():
        for candidate in (
            source / rel_path,
            source / "TRIAGE" / "results" / rel_path,
            source / "results" / rel_path,
            source / Path(rel_path).name,
        ):
            if candidate.exists():
                return json.loads(candidate.read_text(encoding="utf-8"))
    if source.is_file() and rel_path == "base_paper_benchmark_results.json":
        return json.loads(source.read_text(encoding="utf-8"))
    return None


def _short_generator_name(model_tag: str) -> str:
    gm = find_generator_model(model_tag)
    if gm is not None:
        return gm.short_name
    return model_tag.split(":")[0]


def summarize_generator_run(source: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]:
    """Extract summary metrics AND per-arm 5-dimension breakdowns from one run."""
    bp = _read_json_from_source(source, "base_paper_benchmark_results.json")
    if not bp:
        raise FileNotFoundError(f"base_paper_benchmark_results.json not found in {source}")

    rm = bp.get("run_manifest") or {}
    gen_info = rm.get("generator") or {}
    gen_model = gen_info.get("model", "unknown")
    arms_map = dict(rm.get("arms") or {})
    cb_label = arms_map.get("closed_book") or gen_info.get("label") or ""
    scores = bp.get("scoring_based_assessment") or {}

    resolved_labels = {
        "closed_book": cb_label or next((s for s in scores if plots._is_closed_book_label(s)), ""),
        "bm25": arms_map.get("bm25", "BM25 RAG (top-5)"),
        "dense": arms_map.get("dense", "Dense RAG (S-PubMedBERT, top-5)"),
        "hybrid": arms_map.get("hybrid", "Hybrid BM25+Dense RAG (RRF, top-5)"),
        "reranker": arms_map.get("reranker", "Cross-Encoder Rerank RAG (MedCPT, top-5)"),
        "graphrag": arms_map.get("graphrag", "GraphRAG (PrimeKG 2-hop + Dense, top-5)"),
        "hcad": arms_map.get("hcad", "HCAD-RAG"),
        "hcad_no_decoupling": arms_map.get("hcad_no_decoupling", "HCAD-RAG w/o Decoupling"),
        "hcad_no_gs": arms_map.get("hcad_no_gs", "HCAD-RAG w/o Soft Gram-Schmidt"),
        "hcad_no_gate": arms_map.get("hcad_no_gate", "HCAD-RAG w/o Decision Gate"),
        "hcad_no_aniso": arms_map.get("hcad_no_aniso", "HCAD-RAG w/o Anisotropic Weighting"),
    }

    per_arm_dims: Dict[str, Dict[str, float]] = {}
    for arm_key, label in resolved_labels.items():
        entry = scores.get(label)
        if isinstance(entry, dict):
            per_arm_dims[arm_key] = {
                d: round(float(entry[d]), 2)
                for d in (*DIMS_5, "overall_score")
                if entry.get(d) is not None
            }

    def _overall(arm_key: str) -> Optional[float]:
        return per_arm_dims.get(arm_key, {}).get("overall_score")

    cb_score = _overall("closed_book")
    bm25_score = _overall("bm25")
    dense_score = _overall("dense")
    hybrid_score = _overall("hybrid")
    rerank_score = _overall("reranker")
    graphrag_score = _overall("graphrag")
    hcad_score = _overall("hcad")

    sel = bp.get("selection_based_assessment") or {}

    def _decisive(comp: str) -> Optional[float]:
        val = (sel.get(comp) or {}).get("decisive_win_rate_pct")
        return round(float(val), 2) if val is not None else None

    rq = (bp.get("retrieval_quality") or {}).get("systems") or {}
    hcad_rq = rq.get(resolved_labels["hcad"]) or {}
    hcad_recall = (hcad_rq.get("recall_at_k") or {}).get("mean")
    cp = (bp.get("citation_precision") or {}).get(resolved_labels["hcad"]) or {}
    hcad_cit_prec = cp.get("mean_precision")

    mir = _read_json_from_source(source, "mirage_benchmark.json") or {}
    mir_arms = mir.get("arms") or {}
    mir_cb = (mir_arms.get("closed_book") or {}).get("overall_accuracy", {}).get("mean")
    mir_dense = (mir_arms.get("dense") or {}).get("overall_accuracy", {}).get("mean")
    mir_graph = (mir_arms.get("graphrag") or {}).get("overall_accuracy", {}).get("mean")
    mir_hcad = (mir_arms.get("hcad") or {}).get("overall_accuracy", {}).get("mean")
    pol = _read_json_from_source(source, "polarity_benchmark.json") or {}
    pol_hcad = ((pol.get("arms") or {}).get("hcad") or {}).get("pair_accuracy", {}).get("mean")
    med = _read_json_from_source(source, "hallucination/medhallu_hcad-rag.json") or {}
    med_hal = (med.get("overall") or {}).get("hallucination_rate")
    med_dense = _read_json_from_source(source, "hallucination/medhallu_dense_rag_s-pubmedbert_top-5.json") or {}
    med_dense_hal = (med_dense.get("overall") or {}).get("hallucination_rate")
    from src.config import safe_artifact_slug
    det_slug = safe_artifact_slug(gen_model.replace(":", "-"))
    det_slug_legacy = safe_artifact_slug(gen_model)
    med_det = (
        _read_json_from_source(source, f"hallucination/medhallu_detector_{det_slug}.json")
        or _read_json_from_source(source, f"hallucination/medhallu_detector_{det_slug_legacy}.json")
        or {}
    )
    med_det_acc = (med_det.get("overall") or {}).get("accuracy")

    judges = [j.get("name") for j in (rm.get("judges") or []) if isinstance(j, dict)]
    summary = {
        "source": str(source.name),
        "generator": gen_model,
        "generator_short": _short_generator_name(gen_model),
        "judge": ",".join(judges) or str(bp.get("judge") or "unknown"),
        "closed_book": cb_score,
        "bm25": bm25_score,
        "dense": dense_score,
        "hybrid": hybrid_score,
        "reranker": rerank_score,
        "graphrag": graphrag_score,
        "hcad": hcad_score,
        "hcad_no_decoupling": _overall("hcad_no_decoupling"),
        "hcad_no_gs": _overall("hcad_no_gs"),
        "hcad_no_gate": _overall("hcad_no_gate"),
        "hcad_no_aniso": _overall("hcad_no_aniso"),
        "delta_vs_closed_book": round(hcad_score - cb_score, 2) if (hcad_score is not None and cb_score is not None) else None,
        "delta_vs_dense": round(hcad_score - dense_score, 2) if (hcad_score is not None and dense_score is not None) else None,
        "delta_vs_graphrag": round(hcad_score - graphrag_score, 2) if (hcad_score is not None and graphrag_score is not None) else None,
        "win_decisive_vs_cb_pct": _decisive("hcad_vs_closed_book"),
        "win_decisive_vs_dense_pct": _decisive("hcad_vs_dense"),
        "hcad_recall_at_5": round(float(hcad_recall), 3) if hcad_recall is not None else None,
        "hcad_cit_prec": round(float(hcad_cit_prec), 3) if hcad_cit_prec is not None else None,
        "polarity_pair_acc": round(float(pol_hcad), 3) if pol_hcad is not None else None,
        "mirage_cb_acc": round(float(mir_cb), 3) if mir_cb is not None else None,
        "mirage_dense_acc": round(float(mir_dense), 3) if mir_dense is not None else None,
        "mirage_graphrag_acc": round(float(mir_graph), 3) if mir_graph is not None else None,
        "mirage_hcad_acc": round(float(mir_hcad), 3) if mir_hcad is not None else None,
        "medhallu_hal_rate": round(float(med_hal), 3) if med_hal is not None else None,
        "medhallu_dense_hal_rate": round(float(med_dense_hal), 3) if med_dense_hal is not None else None,
        "medhallu_det_acc": round(float(med_det_acc), 3) if med_det_acc is not None else None,
        "_timestamp": str(bp.get("timestamp") or ""),
    }
    return summary, per_arm_dims


def plot_multi_generator_dimensions(
    entries: Sequence[Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]],
    figures_dir: Path,
) -> Optional[Path]:
    """5-panel Hyper-RAG Fig. 3 style bar chart across generators."""
    if not entries:
        return None
    present_arms = [
        a for a in ARM_KEYS
        if any(any(d in (dims.get(a) or {}) for d in DIMS_5) for _, dims in entries)
    ]
    if not present_arms:
        return None

    plt = plots.plt
    n_gen = len(entries)
    n_arms = len(present_arms)
    fig, axes = plt.subplots(
        len(DIMS_5), 1,
        figsize=(max(9.6, 2.3 * n_gen + 2.8), 14.0),
        sharex=True,
    )
    width = 0.80 / n_arms
    gen_labels = [s["generator_short"] for s, _ in entries]

    for row_idx, dim in enumerate(DIMS_5):
        ax = axes[row_idx]
        vals_all: List[float] = []
        for arm_idx, arm_key in enumerate(present_arms):
            xs = [g + (arm_idx - (n_arms - 1) / 2) * width for g in range(n_gen)]
            ys = [float((dims.get(arm_key) or {}).get(dim, 0.0)) for _, dims in entries]
            vals_all.extend(y for y in ys if y > 0)
            is_hcad = arm_key == "hcad"
            bars = ax.bar(
                xs, ys, width=width * 0.94,
                label=ARM_DISPLAY[arm_key] if row_idx == 0 else None,
                color=ARM_COLORS[arm_key],
                **plots.bar_edge_kwargs(is_hcad),
            )
            ax.bar_label(
                bars,
                fmt="%.1f",
                fontsize=7.2 if is_hcad else 6.1,
                fontweight="bold" if is_hcad else "normal",
                color=plots.TEXT_DARK if is_hcad else plots.TEXT_MUTED,
                padding=2.2,
            )
        lo = max(0.0, min(vals_all) - 10.0) if vals_all else 0.0
        hi = min(106.0, max(vals_all) + 7.0) if vals_all else 100.0
        ax.set_ylim(lo, hi)
        ax.set_ylabel("Score (%)", fontsize=9.5)
        ax.set_title(dim.capitalize(), fontsize=10.5, fontweight="bold", pad=5)

    axes[-1].set_xticks(range(n_gen))
    axes[-1].set_xticklabels(gen_labels, fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(7, len(present_arms)),
               bbox_to_anchor=(0.5, 0.988), frameon=False, fontsize=9)
    fig.suptitle(
        f"Multi-Generator Evaluation Across 5 Rubric Dimensions (Judge: {entries[0][0]['judge']})",
        fontsize=12.5, fontweight="bold", y=1.015,
    )
    return plots._save(fig, "multi_generator_dimensions.png", figures_dir)


def plot_multi_generator_overall(
    entries: Sequence[Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]],
    figures_dir: Path,
) -> Optional[Path]:
    """Side-by-side overall score + HCAD vs Dense/Closed-Book gains per generator."""
    if not entries:
        return None
    present_arms = [
        a for a in ARM_KEYS
        if any(s.get(a) is not None for s, _ in entries)
    ]
    if not present_arms:
        return None

    plt = plots.plt
    n_gen = len(entries)
    n_arms = len(present_arms)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(11.6, 2.5 * n_gen + 5.2), 5.0))
    gen_labels = [s["generator_short"] for s, _ in entries]
    width = 0.80 / n_arms

    all_ys: List[float] = []
    for arm_idx, arm_key in enumerate(present_arms):
        xs = [g + (arm_idx - (n_arms - 1) / 2) * width for g in range(n_gen)]
        ys = [float(s.get(arm_key) or 0.0) for s, _ in entries]
        all_ys.extend(y for y in ys if y > 0)
        is_hcad = arm_key == "hcad"
        bars = ax1.bar(
            xs, ys, width=width * 0.94, label=ARM_DISPLAY[arm_key],
            color=ARM_COLORS[arm_key],
            **plots.bar_edge_kwargs(is_hcad),
        )
        ax1.bar_label(
            bars, fmt="%.1f", fontsize=6.4 if n_arms > 5 else 6.8,
            fontweight="bold" if is_hcad else "normal",
            color=plots.TEXT_DARK if is_hcad else plots.TEXT_MUTED,
            padding=2.2,
        )

    ax1.set_xticks(range(n_gen))
    ax1.set_xticklabels(gen_labels, fontsize=9.2, fontweight="bold")
    lo = max(0.0, min(all_ys) - 10.0) if all_ys else 0.0
    hi = min(105.0, max(all_ys) + 8.0) if all_ys else 105.0
    ax1.set_ylim(lo, hi)
    ax1.set_ylabel("Overall Rubric Score (0–100)")
    ax1.set_title("Overall Score by Generator")
    ax1.legend(
        fontsize=7.8, ncol=min(4, n_arms), loc="upper center",
        bbox_to_anchor=(0.5, -0.14), frameon=False,
    )

    xs_g = list(range(n_gen))
    has_graph = any(s.get("delta_vs_graphrag") is not None for s, _ in entries)
    d_cb = [float(s.get("delta_vs_closed_book") or 0.0) for s, _ in entries]
    d_den = [float(s.get("delta_vs_dense") or 0.0) for s, _ in entries]
    delta_vals = d_cb + d_den
    if has_graph:
        d_gr = [float(s.get("delta_vs_graphrag") or 0.0) for s, _ in entries]
        delta_vals += d_gr
        w2 = 0.25
        b_cb = ax2.bar([x - w2 for x in xs_g], d_cb, width=w2, label="HCAD − Closed-Book",
                       color=ARM_COLORS["hcad"], edgecolor="white", linewidth=0.6)
        b_dn = ax2.bar(xs_g, d_den, width=w2, label="HCAD − Dense RAG",
                       color=ARM_COLORS["dense"], edgecolor="white", linewidth=0.6)
        b_gr = ax2.bar([x + w2 for x in xs_g], d_gr, width=w2, label="HCAD − GraphRAG",
                       color=ARM_COLORS["graphrag"], edgecolor="white", linewidth=0.6)
        ax2.bar_label(b_gr, fmt="%+.1f", fontsize=7.2, padding=2.5)
    else:
        w2 = 0.34
        b_cb = ax2.bar([x - w2 / 2 for x in xs_g], d_cb, width=w2, label="HCAD − Closed-Book",
                       color=ARM_COLORS["hcad"], edgecolor="white", linewidth=0.6)
        b_dn = ax2.bar([x + w2 / 2 for x in xs_g], d_den, width=w2, label="HCAD − Dense RAG",
                       color=ARM_COLORS["dense"], edgecolor="white", linewidth=0.6)
    ax2.axhline(0.0, color="#334155", linewidth=0.95)
    ax2.bar_label(b_cb, fmt="%+.1f", fontsize=7.2 if has_graph else 7.8, fontweight="bold", padding=2.5)
    ax2.bar_label(b_dn, fmt="%+.1f", fontsize=7.2 if has_graph else 7.8, padding=2.5)
    if delta_vals:
        d_lo = min(0.0, min(delta_vals) - 2.0)
        d_hi = max(delta_vals) + max(3.5, 0.24 * abs(max(delta_vals)))
        ax2.set_ylim(d_lo, d_hi)
    ax2.set_xticks(xs_g)
    ax2.set_xticklabels(gen_labels, fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Rubric Score Gain (Points)")
    ax2.set_title("HCAD-RAG Advantage Over Baselines")
    ax2.legend(fontsize=8.0, loc="upper right")

    return plots._save(fig, "multi_generator_overall.png", figures_dir)


def plot_multi_generator_ablations(
    entries: Sequence[Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]],
    figures_dir: Path,
) -> Optional[Path]:
    """Compare Full HCAD-RAG against component ablations across generators."""
    abl_present = [
        k for k in ABLATION_KEYS
        if any(s.get(k) is not None for s, _ in entries)
    ]
    if not entries or not abl_present:
        return None
    arms_show = ["hcad", *abl_present]
    plt = plots.plt
    n_gen = len(entries)
    n_arms = len(arms_show)
    fig, ax = plt.subplots(figsize=(max(9.0, 2.4 * n_gen + 3.2), 5.0))
    width = 0.78 / n_arms
    gen_labels = [s["generator_short"] for s, _ in entries]
    vals: List[float] = []
    for idx, arm_key in enumerate(arms_show):
        xs = [g + (idx - (n_arms - 1) / 2) * width for g in range(n_gen)]
        ys = [float(s.get(arm_key) or 0.0) for s, _ in entries]
        vals.extend(y for y in ys if y > 0)
        is_full = arm_key == "hcad"
        bars = ax.bar(
            xs, ys, width=width * 0.94, label=ARM_DISPLAY[arm_key],
            color=ARM_COLORS[arm_key], **plots.bar_edge_kwargs(is_full),
        )
        ax.bar_label(
            bars, fmt="%.1f", fontsize=7.6 if is_full else 6.8,
            fontweight="bold" if is_full else "normal",
            color=plots.TEXT_DARK if is_full else plots.TEXT_MUTED, padding=2.5,
        )
    ax.set_xticks(range(n_gen))
    ax.set_xticklabels(gen_labels, fontsize=9.5, fontweight="bold")
    if vals:
        ax.set_ylim(max(0.0, min(vals) - 10.0), min(105.0, max(vals) + 10.0))
    ax.set_ylabel("Overall Rubric Score (0–100)")
    ax.set_title("HCAD-RAG Component Ablations Across Generators", pad=26)
    ax.legend(fontsize=8.2, ncol=min(5, len(arms_show)), loc="lower center",
              bbox_to_anchor=(0.5, 1.01), frameon=False)
    return plots._save(fig, "multi_generator_ablations.png", figures_dir)


def plot_multi_generator_external(
    entries: Sequence[Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]],
    figures_dir: Path,
) -> Optional[Path]:
    """Compare MIRAGE MCQ accuracy and MedHallu outcomes across generators."""
    has_mir = any(s.get("mirage_hcad_acc") is not None for s, _ in entries)
    has_med = any(s.get("medhallu_hal_rate") is not None or s.get("medhallu_det_acc") is not None for s, _ in entries)
    if not entries or (not has_mir and not has_med):
        return None
    plt = plots.plt
    n_panels = int(has_mir) + int(has_med)
    n_gen = len(entries)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.4 * n_panels, 4.8))
    if n_panels == 1:
        axes = [axes]
    gen_labels = [s["generator_short"] for s, _ in entries]
    xs = list(range(n_gen))
    p_idx = 0
    if has_mir:
        ax = axes[p_idx]
        p_idx += 1
        mir_series = [
            ("mirage_cb_acc", "Closed-Book", ARM_COLORS["closed_book"], False),
            ("mirage_dense_acc", "Dense RAG", ARM_COLORS["dense"], False),
            ("mirage_graphrag_acc", "GraphRAG", ARM_COLORS["graphrag"], False),
            ("mirage_hcad_acc", "HCAD-RAG", ARM_COLORS["hcad"], True),
        ]
        mir_series = [(k, lbl, col, hero) for k, lbl, col, hero in mir_series if any(s.get(k) is not None for s, _ in entries)]
        w = 0.78 / max(1, len(mir_series))
        for i, (k, lbl, col, is_hero) in enumerate(mir_series):
            bars = ax.bar(
                [x + (i - (len(mir_series) - 1) / 2) * w for x in xs],
                [float(s.get(k) or 0.0) * 100.0 for s, _ in entries],
                width=w * 0.94, label=lbl, color=col,
                **plots.bar_edge_kwargs(is_hero),
            )
            ax.bar_label(bars, fmt="%.1f", fontsize=7.2 if is_hero else 6.8,
                         fontweight="bold" if is_hero else "normal", padding=2.2)
        ax.set_xticks(xs)
        ax.set_xticklabels(gen_labels, fontsize=8.8, fontweight="bold")
        ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("MIRAGE (MedQA + PubMedQA)")
        ax.legend(fontsize=7.8, loc="upper right", ncol=2 if len(mir_series) > 2 else 1)
    if has_med:
        ax = axes[p_idx]
        med_series = [
            ("medhallu_dense_hal_rate", "Dense Hallucination Rate (% ↓)", "#64748B"),
            ("medhallu_hal_rate", "HCAD Hallucination Rate (% ↓)", "#D55E00"),
            ("medhallu_det_acc", "Detector Accuracy (% ↑)", "#0072B2"),
        ]
        med_series = [(k, lbl, col) for k, lbl, col in med_series if any(s.get(k) is not None for s, _ in entries)]
        w = 0.64 / max(1, len(med_series))
        for i, (k, lbl, col) in enumerate(med_series):
            bars = ax.bar(
                [x + (i - (len(med_series) - 1) / 2) * w for x in xs],
                [float(s.get(k) or 0.0) * 100.0 for s, _ in entries],
                width=w * 0.94, label=lbl, color=col,
                edgecolor="white", linewidth=0.6,
            )
            ax.bar_label(bars, fmt="%.1f", fontsize=7.6, fontweight="bold", padding=2.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(gen_labels, fontsize=8.8, fontweight="bold")
        ax.set_ylim(0, 108)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("MedHallu Benchmark")
        ax.legend(fontsize=7.8, loc="upper right")
    return plots._save(fig, "multi_generator_external.png", figures_dir)


def _deduplicate_generator_entries(
    entries: Sequence[Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]],
) -> List[Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]]:
    """Keep the newest / most complete run when duplicate (generator, judge) sources exist."""
    best: Dict[Tuple[str, str], Tuple[Tuple[int, str, int], Dict[str, Any], Dict[str, Dict[str, float]]]] = {}
    for idx, (summary, dims) in enumerate(entries):
        cleaned = dict(summary)
        ts = str(cleaned.pop("_timestamp", "") or "")
        arm_count = sum(1 for k in ARM_KEYS if cleaned.get(k) is not None)
        ext_count = sum(
            1 for k in ("polarity_pair_acc", "mirage_hcad_acc", "medhallu_hal_rate", "medhallu_det_acc")
            if cleaned.get(k) is not None
        )
        rank = (arm_count + ext_count, ts, idx)
        key = (str(cleaned.get("generator", "")), str(cleaned.get("judge", "")))
        if key not in best or rank > best[key][0]:
            best[key] = (rank, cleaned, dims)
    return [(s, d) for _, s, d in sorted(best.values(), key=lambda x: x[0][2])]


def compare_generator_sources(
    sources: Sequence[Path],
    output_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    raw_entries = [summarize_generator_run(Path(s)) for s in sources]
    entries = _deduplicate_generator_entries(raw_entries)
    rows = [s for s, _ in entries]
    out_dir = Path(output_dir or (RESULTS_DIR / "tables"))
    fig_dir = Path(figures_dir or FIGURES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return rows

    cols = [c for c in rows[0].keys() if c != "generator_short"
            and any(r.get(c) is not None for r in rows)]
    with open(out_dir / "table_generators_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in rows:
        md_lines.append("| " + " | ".join("-" if row[c] is None else str(row[c]) for c in cols) + " |")
    (out_dir / "table_generators_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "generators_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    plot_multi_generator_dimensions(entries, fig_dir)
    plot_multi_generator_overall(entries, fig_dir)
    plot_multi_generator_ablations(entries, fig_dir)
    plot_multi_generator_external(entries, fig_dir)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare multiple generator runs under one judge.")
    parser.add_argument("sources", nargs="+", type=Path, help="Paths to results*.zip files or directories.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    args = parser.parse_args()
    rows = compare_generator_sources(args.sources, output_dir=args.out_dir, figures_dir=args.figures_dir)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
