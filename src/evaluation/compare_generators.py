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
ARM_KEYS = ("closed_book", "bm25", "dense", "hybrid", "hcad")
ARM_DISPLAY = {
    "closed_book": "Closed-Book",
    "bm25": "BM25 RAG",
    "dense": "Dense RAG",
    "hybrid": "Hybrid RAG",
    "hcad": "HCAD-RAG",
}
ARM_COLORS = {
    "closed_book": "#7f7f7f",
    "bm25": "#E69F00",
    "dense": "#0072B2",
    "hybrid": "#56B4E9",
    "hcad": "#009E73",
}


def _read_json_from_source(source: Path, rel_path: str) -> Optional[Dict[str, Any]]:
    if source.is_file() and source.suffix == ".zip":
        with zipfile.ZipFile(source) as zf:
            matches = [n for n in zf.namelist() if n.endswith(rel_path) and "quarantine" not in n]
            if not matches:
                return None
            chosen = sorted(matches, key=len)[0]
            return json.loads(zf.read(chosen).decode("utf-8"))
    if source.is_dir():
        for candidate in (source / rel_path, source / "TRIAGE" / "results" / rel_path, source / "results" / rel_path):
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
        "hcad": arms_map.get("hcad", "HCAD-RAG"),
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
    hcad_score = _overall("hcad")

    sel = bp.get("selection_based_assessment") or {}

    def _decisive(comp: str) -> Optional[float]:
        val = (sel.get(comp) or {}).get("decisive_win_rate_pct")
        return round(float(val), 2) if val is not None else None

    rq = (bp.get("retrieval_quality") or {}).get("systems") or {}
    hcad_rq = rq.get(resolved_labels["hcad"]) or {}
    hcad_recall = (hcad_rq.get("recall_at_k") or {}).get("mean")

    mir = _read_json_from_source(source, "mirage_benchmark.json") or {}
    mir_hcad = ((mir.get("arms") or {}).get("hcad") or {}).get("overall_accuracy", {}).get("mean")
    pol = _read_json_from_source(source, "polarity_benchmark.json") or {}
    pol_hcad = ((pol.get("arms") or {}).get("hcad") or {}).get("pair_accuracy", {}).get("mean")
    med = _read_json_from_source(source, "hallucination/medhallu_hcad-rag.json") or {}
    med_hal = (med.get("overall") or {}).get("hallucination_rate")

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
        "hcad": hcad_score,
        "delta_vs_closed_book": round(hcad_score - cb_score, 2) if (hcad_score is not None and cb_score is not None) else None,
        "delta_vs_dense": round(hcad_score - dense_score, 2) if (hcad_score is not None and dense_score is not None) else None,
        "win_decisive_vs_cb_pct": _decisive("hcad_vs_closed_book"),
        "win_decisive_vs_dense_pct": _decisive("hcad_vs_dense"),
        "hcad_recall_at_5": round(float(hcad_recall), 3) if hcad_recall is not None else None,
        "polarity_pair_acc": round(float(pol_hcad), 3) if pol_hcad is not None else None,
        "mirage_hcad_acc": round(float(mir_hcad), 3) if mir_hcad is not None else None,
        "medhallu_hal_rate": round(float(med_hal), 3) if med_hal is not None else None,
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
        figsize=(max(9.0, 2.2 * n_gen + 2.5), 13.5),
        sharex=True,
    )
    width = 0.78 / n_arms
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
                edgecolor="#1a1a1a" if is_hcad else "white",
                linewidth=0.9 if is_hcad else 0.5,
            )
            ax.bar_label(
                bars,
                fmt="%.1f",
                fontsize=7 if is_hcad else 6,
                fontweight="bold" if is_hcad else "normal",
                padding=2,
            )
        lo = max(0.0, min(vals_all) - 10.0) if vals_all else 0.0
        hi = min(105.0, max(vals_all) + 6.0) if vals_all else 100.0
        ax.set_ylim(lo, hi)
        ax.set_ylabel("Score (%)", fontsize=9)
        ax.set_title(dim.capitalize(), fontsize=10, fontweight="bold", pad=4)
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    axes[-1].set_xticks(range(n_gen))
    axes[-1].set_xticklabels(gen_labels, fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(present_arms),
               bbox_to_anchor=(0.5, 0.995), frameon=False, fontsize=9)
    fig.suptitle(
        f"Multi-Generator Evaluation Across 5 Rubric Dimensions (Judge: {entries[0][0]['judge']})",
        fontsize=12, fontweight="bold", y=1.015,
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(11.0, 2.5 * n_gen + 5.0), 4.8))
    gen_labels = [s["generator_short"] for s, _ in entries]
    width = 0.78 / n_arms

    for arm_idx, arm_key in enumerate(present_arms):
        xs = [g + (arm_idx - (n_arms - 1) / 2) * width for g in range(n_gen)]
        ys = [float(s.get(arm_key) or 0.0) for s, _ in entries]
        is_hcad = arm_key == "hcad"
        bars = ax1.bar(
            xs, ys, width=width * 0.94, label=ARM_DISPLAY[arm_key],
            color=ARM_COLORS[arm_key],
            edgecolor="#1a1a1a" if is_hcad else "white",
            linewidth=0.9 if is_hcad else 0.5,
        )
        ax1.bar_label(bars, fmt="%.1f", fontsize=6.5, fontweight="bold" if is_hcad else "normal", padding=2)

    ax1.set_xticks(range(n_gen))
    ax1.set_xticklabels(gen_labels, fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Overall rubric score (0-100)")
    ax1.set_title("Overall score by generator")
    ax1.legend(fontsize=7.5, ncol=2)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    xs_g = list(range(n_gen))
    w2 = 0.34
    d_cb = [float(s.get("delta_vs_closed_book") or 0.0) for s, _ in entries]
    d_den = [float(s.get("delta_vs_dense") or 0.0) for s, _ in entries]
    b_cb = ax2.bar([x - w2 / 2 for x in xs_g], d_cb, width=w2, label="HCAD - Closed-Book", color="#009E73")
    b_dn = ax2.bar([x + w2 / 2 for x in xs_g], d_den, width=w2, label="HCAD - Dense RAG", color="#0072B2")
    ax2.axhline(0.0, color="#333333", linewidth=0.9)
    ax2.bar_label(b_cb, fmt="%+.1f", fontsize=7.5, padding=2)
    ax2.bar_label(b_dn, fmt="%+.1f", fontsize=7.5, padding=2)
    ax2.set_xticks(xs_g)
    ax2.set_xticklabels(gen_labels, fontsize=9)
    ax2.set_ylabel("Score delta (points)")
    ax2.set_title("HCAD-RAG gain over baselines")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    return plots._save(fig, "multi_generator_overall.png", figures_dir)


def compare_generator_sources(
    sources: Sequence[Path],
    output_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    entries = [summarize_generator_run(Path(s)) for s in sources]
    rows = [s for s, _ in entries]
    out_dir = Path(output_dir or (RESULTS_DIR / "tables"))
    fig_dir = Path(figures_dir or FIGURES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return rows

    cols = [c for c in rows[0].keys() if c != "generator_short"]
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
