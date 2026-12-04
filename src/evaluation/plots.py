"""Result figures derived ONLY from the results JSON.

Rules (reviewer R3 / meta-review: Table 4 vs Figure 4 disagreed):
  - Every figure is drawn from the same row objects that the tables in
    ``generate_figures.py`` are written from - never recomputed here.
  - Win-rate figures draw complete win / tie / loss stacks for exactly the
    comparisons present in the JSON. No hard-coded panel list, so no
    ghost series (e.g. a "vs. Ablation" panel with no data behind it).
  - System names come from the JSON (``config.ARM_LABELS``); the retired
    generic "Baseline LLM" label is mapped to
    "Llama-3.1-8B-Instruct (Zero-Retrieval / Closed-Book)" on load.
  - Core-arm gate: the closed-book baseline, the dense retriever and
    HCAD-RAG must all be present; a figure never silently degrades into
    a two-way comparison.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

# Must be set BEFORE importing matplotlib: the import itself validates
# MPLBACKEND. Notebook kernels export the inline backend here, which crashes
# script-mode runs, so force Agg rather than setdefault.
os.environ["MPLBACKEND"] = "Agg"
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import (  # noqa: E402
    ARM_LABELS,
    ARM_SHORT_LABELS,
    BASELINE_LABEL,
    FIGURES_DIR,
    canonical_system_label,
)

DIMS = ["comprehensiveness", "diversity", "empowerment", "logical", "readability", "overall_score"]

#: Canonical display order of arms (labels).
SYSTEM_ORDER = [ARM_LABELS[a] for a in ("closed_book", "bm25", "dense", "hybrid", "reranker", "graphrag", "hcad",
                                        "hcad_no_decoupling", "hcad_no_gs", "hcad_no_aniso", "hcad_no_gate")]
CORE_SYSTEMS = [ARM_LABELS["closed_book"], ARM_LABELS["dense"], ARM_LABELS["hcad"]]
SHORT = {ARM_LABELS[a]: ARM_SHORT_LABELS[a] for a in ARM_LABELS}

DEFAULT_FIGURE_DPI = 1000


def figure_dpi() -> int:
    """Publication raster DPI (default 1000; override with HCAD_FIGURE_DPI)."""
    raw = os.environ.get("HCAD_FIGURE_DPI", str(DEFAULT_FIGURE_DPI)).strip()
    try:
        return max(72, int(raw))
    except ValueError:
        return DEFAULT_FIGURE_DPI


# Colorblind-safe, print-safe editorial palette (Okabe-Ito + Paul Tol hierarchy):
# neutral slate for closed-book, rich amber/blue/sky/violet/burgundy across baselines,
# deep emerald teal (#008060) reserved exclusively for HCAD-RAG, and readable
# warm-muted accents for component ablations (no faint yellow on white).
ARM_PALETTE_BY_KEY: Dict[str, str] = {
    "closed_book": "#6E7781",
    "bm25": "#E69F00",
    "dense": "#0072B2",
    "hybrid": "#56B4E9",
    "reranker": "#6A3D9A",
    "graphrag": "#882255",
    "hcad": "#008060",
    "hcad_kg": "#0F5E4D",
    "rel_prefix": "#7570B3",
    "hcad_no_decoupling": "#CC79A7",
    "hcad_no_gs": "#D55E00",
    "hcad_no_aniso": "#5D6D9E",
    "hcad_no_gate": "#B7791F",
}

SYSTEM_STYLE = {
    ARM_LABELS["closed_book"]: {"color": ARM_PALETTE_BY_KEY["closed_book"], "marker": "o", "linestyle": "--"},
    ARM_LABELS["bm25"]: {"color": ARM_PALETTE_BY_KEY["bm25"], "marker": "v", "linestyle": ":"},
    ARM_LABELS["dense"]: {"color": ARM_PALETTE_BY_KEY["dense"], "marker": "s", "linestyle": "-."},
    ARM_LABELS["hybrid"]: {"color": ARM_PALETTE_BY_KEY["hybrid"], "marker": "D", "linestyle": ":"},
    ARM_LABELS["reranker"]: {"color": ARM_PALETTE_BY_KEY["reranker"], "marker": "p", "linestyle": "-."},
    ARM_LABELS["graphrag"]: {"color": ARM_PALETTE_BY_KEY["graphrag"], "marker": "h", "linestyle": "--"},
    ARM_LABELS["hcad"]: {"color": ARM_PALETTE_BY_KEY["hcad"], "marker": "^", "linestyle": "-"},
    ARM_LABELS["hcad_no_decoupling"]: {"color": ARM_PALETTE_BY_KEY["hcad_no_decoupling"], "marker": "P", "linestyle": "--"},
    ARM_LABELS["hcad_no_gs"]: {"color": ARM_PALETTE_BY_KEY["hcad_no_gs"], "marker": "X", "linestyle": "-."},
    ARM_LABELS["hcad_no_aniso"]: {"color": ARM_PALETTE_BY_KEY["hcad_no_aniso"], "marker": "d", "linestyle": ":"},
    ARM_LABELS["hcad_no_gate"]: {"color": ARM_PALETTE_BY_KEY["hcad_no_gate"], "marker": "*", "linestyle": "--"},
}
OUTCOME_COLORS = {"win": "#008060", "tie": "#CBD5E1", "loss": "#D55E00"}
TEXT_DARK = "#111827"
TEXT_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"


def apply_publication_theme() -> None:
    """Configure crisp Nature/IEEE-style typography, spines, and background grids."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.85,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT_DARK,
        "axes.titlepad": 8.0,
        "axes.labelsize": 10.0,
        "axes.labelcolor": "#1E293B",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "legend.framealpha": 0.95,
        "figure.titlesize": 12.5,
        "figure.titleweight": "bold",
    })


apply_publication_theme()


# ---------------------------------------------------------------------------
# Loading / normalisation
# ---------------------------------------------------------------------------

def _relabel(d: Dict[str, Any]) -> Dict[str, Any]:
    return {canonical_system_label(k): v for k, v in (d or {}).items()}


def normalize_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Map legacy labels / legacy win-rate entries onto the current schema.

    Legacy win-rate entries only carried criterion WIN percentages (ties
    were never shown in the figure - the root of the Table 4 / Figure 4
    disagreement). For those, the overall stack is rebuilt from
    ``overall_win_rate_pct`` + ``tie_rate_pct`` and per-criterion stacks
    are marked unavailable rather than guessed.
    """
    out = dict(results)
    for key in ("scoring_based_assessment", "retrieval_latency_seconds", "citation_precision",
                "latency_breakdown", "scoring_confidence_intervals"):
        if key in out:
            out[key] = _relabel(out[key])
    if "scoring_by_difficulty_tier" in out:
        out["scoring_by_difficulty_tier"] = {t: _relabel(m) for t, m in
                                             out["scoring_by_difficulty_tier"].items()}
    legacy_keys = {"HCAD_vs_Vanilla": ("hcad", "dense"),
                   "HCAD_vs_Baseline": ("hcad", "closed_book"),
                   "Vanilla_vs_Baseline": ("dense", "closed_book")}
    sel = {}
    for key, entry in (out.get("selection_based_assessment") or {}).items():
        if not entry:
            continue
        entry = dict(entry)
        if key in legacy_keys and "overall" not in entry:
            a, b = legacy_keys[key]
            win = float(entry.get("overall_win_rate_pct", 0.0))
            tie = float(entry.get("tie_rate_pct", 0.0))
            entry = {"system_a": ARM_LABELS[a], "system_b": ARM_LABELS[b],
                     "n": entry.get("n"),
                     "overall": {"win_pct": win, "tie_pct": tie,
                                 "loss_pct": max(0.0, 100.0 - win - tie)},
                     "criteria": None, "legacy": True}
            key = f"{a}_vs_{b}"
        sel[key] = entry
    out["selection_based_assessment"] = sel
    return out


def load_results(path: Path) -> Dict[str, Any]:
    return normalize_results(json.loads(Path(path).read_text(encoding="utf-8")))


def _is_closed_book_label(label: str) -> bool:
    return (
        label == BASELINE_LABEL
        or label.endswith(" (Zero-Retrieval / Closed-Book)")
        or label == "Baseline LLM"
    )


def _systems_present(scores: Dict[str, Any], context: str) -> List[str]:
    """Core-arm gate + canonical ordering of the arms present."""
    has_closed_book = any(_is_closed_book_label(s) for s in scores)
    required = [ARM_LABELS["dense"], ARM_LABELS["hcad"]]
    missing = ([] if has_closed_book else [BASELINE_LABEL]) + [
        s for s in required if s not in scores
    ]
    if missing:
        raise ValueError(
            f"Core-arm protocol violated in {context}: missing systems {missing}. "
            f"Every figure must include {CORE_SYSTEMS}; refusing to draw a "
            "reduced comparison."
        )
    cb_labels = [s for s in scores if _is_closed_book_label(s) and s not in SYSTEM_ORDER]
    ordered = cb_labels + [s for s in SYSTEM_ORDER if s in scores]
    return ordered + [s for s in scores if s not in ordered]


def _style(label: str) -> Dict[str, str]:
    if _is_closed_book_label(label):
        return SYSTEM_STYLE[BASELINE_LABEL]
    return SYSTEM_STYLE.get(label, {"color": "#444444", "marker": "o", "linestyle": "-"})


def _short(label: str) -> str:
    if label in SHORT:
        return SHORT[label]
    if label.endswith(" (Zero-Retrieval / Closed-Book)"):
        return f"{label[: -len(' (Zero-Retrieval / Closed-Book)')]} (Closed-Book)"
    return label


def is_hcad_label(label: str) -> bool:
    return canonical_system_label(label) == ARM_LABELS["hcad"]


def bar_edge_kwargs(highlighted: bool) -> Dict[str, Any]:
    """Subtle dark outline on the hero HCAD bar; crisp white borders elsewhere."""
    return {
        "edgecolor": TEXT_DARK if highlighted else "white",
        "linewidth": 1.05 if highlighted else 0.55,
        "zorder": 3 if highlighted else 2,
    }


def _save(fig, name: str, figures_dir: Optional[Path] = None) -> Path:
    out_dir = Path(figures_dir or FIGURES_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    dpi = figure_dpi()
    if not getattr(fig, "_skip_tight", False):
        fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    if out.suffix.lower() == ".png" and os.environ.get("HCAD_SAVE_PDF", "1") == "1":
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_dimension_scores(results: dict, figures_dir: Optional[Path] = None):
    """Grouped bars: 5 dimensions + Overall per arm, with bootstrap 95% CIs."""
    scores = results.get("scoring_based_assessment", {})
    if not scores:
        return None
    systems = _systems_present(scores, "dimension scores")
    cis = results.get("scoring_confidence_intervals") or {}
    n = len(systems)
    fig, ax = plt.subplots(figsize=(max(11.5, 1.45 * n + 6.5), 5.8))
    width = 0.82 / n
    all_vals: List[float] = []
    for i, sys_name in enumerate(systems):
        xs = [d + (i - (n - 1) / 2) * width for d in range(len(DIMS))]
        ys = [scores[sys_name].get(d, 0) for d in DIMS]
        all_vals.extend(float(y) for y in ys if y)
        yerr = None
        if sys_name in cis:
            lo = [max(0.0, y - (cis[sys_name].get(d, {}).get("ci_low") or y)) for d, y in zip(DIMS, ys)]
            hi = [max(0.0, (cis[sys_name].get(d, {}).get("ci_high") or y) - y) for d, y in zip(DIMS, ys)]
            yerr = [lo, hi]
        is_hero = is_hcad_label(sys_name)
        bars = ax.bar(
            xs, ys, width=width * 0.94, label=_short(sys_name), yerr=yerr,
            capsize=2.2, error_kw={"elinewidth": 0.9, "ecolor": "#334155"},
            color=_style(sys_name)["color"], **bar_edge_kwargs(is_hero),
        )
        ax.bar_label(
            bars, fmt="%.1f", fontsize=6.6 if is_hero else 5.8,
            fontweight="bold" if is_hero else "normal",
            color=TEXT_DARK if is_hero else TEXT_MUTED, padding=2,
        )
    ax.set_xticks(range(len(DIMS)))
    ax.set_xticklabels([d.replace("_score", "").capitalize() for d in DIMS], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Rubric Score (0–100, Judge Consensus)")
    lo_y = max(0.0, min(all_vals) - 14.0) if all_vals and min(all_vals) > 30 else 0.0
    ax.set_ylim(lo_y, 108.0)
    ax.set_title("Rubric Dimension Scores Across Systems (Error Bars: Bootstrap 95% CI)", pad=12)
    ax.legend(
        fontsize=8.3, ncol=min(6, n), loc="upper center",
        bbox_to_anchor=(0.5, -0.10), frameon=False,
    )
    return _save(fig, "dimension_scores.png", figures_dir)


def plot_difficulty_tiers(results: dict, figures_dir: Optional[Path] = None):
    """Overall score vs 1/2/3-stage difficulty per arm (base-paper Fig. 5)."""
    by_tier = results.get("scoring_by_difficulty_tier", {})
    if not by_tier:
        return None
    systems = _systems_present(next(iter(by_tier.values()), {}), "difficulty tiers")
    tiers = sorted(by_tier, key=int)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    vals: List[float] = []
    for sys_name in systems:
        style = _style(sys_name)
        ys = [by_tier.get(t, {}).get(sys_name, 0.0) for t in tiers]
        vals.extend(float(v) for v in ys if v is not None)
        is_hero = is_hcad_label(sys_name)
        ax.plot(
            range(len(tiers)), ys, marker=style["marker"], linestyle=style["linestyle"],
            color=style["color"], label=_short(sys_name),
            linewidth=2.6 if is_hero else 1.85,
            markersize=8.5 if is_hero else 6.8,
            markeredgecolor=TEXT_DARK if is_hero else "white",
            markeredgewidth=0.9, zorder=4 if is_hero else 2,
        )
    ax.set_xticks(range(len(tiers)))
    ax.set_xticklabels([f"{t}-stage" for t in tiers], fontsize=9.5, fontweight="bold")
    if vals:
        ax.set_ylim(max(0.0, min(vals) - 8.0), min(104.0, max(vals) + 8.0))
    ax.set_ylabel("Overall Rubric Score (0–100)")
    ax.set_title("Performance Across Reasoning Difficulty Tiers")
    ax.legend(fontsize=8.2, ncol=2 if len(systems) > 5 else 1, loc="best")
    return _save(fig, "difficulty_tiers.png", figures_dir)


def win_rate_rows(results: dict) -> List[Dict[str, Any]]:
    """Rows for Table 4 AND Figure 4 (single source of truth)."""
    rows = []
    for key, entry in (results.get("selection_based_assessment") or {}).items():
        ov = entry.get("overall")
        if not ov:
            continue
        rows.append({
            "comparison": key,
            "system_a": entry.get("system_a"),
            "system_b": entry.get("system_b"),
            "n": entry.get("n"),
            "win_pct": float(ov["win_pct"]),
            "tie_pct": float(ov["tie_pct"]),
            "loss_pct": float(ov["loss_pct"]),
            "decisive_win_rate_pct": entry.get("decisive_win_rate_pct"),
            "criteria": entry.get("criteria"),
        })
    return rows


def plot_win_rates(results: dict, figures_dir: Optional[Path] = None,
                   rows: Optional[List[Dict[str, Any]]] = None):
    """Figure 4: overall win / tie / loss stacks, one bar per comparison
    present in the results (plus per-criterion stacks when available)."""
    rows = rows if rows is not None else win_rate_rows(results)
    if not rows:
        return None
    with_criteria = [r for r in rows if r.get("criteria")]
    ncols = 1 + (1 if with_criteria else 0)
    fig, axes = plt.subplots(1, ncols, figsize=(7.8 * ncols, max(6.4, 0.75 * len(rows) + 2.8)),
                             squeeze=False)
    ax = axes[0][0]
    labels = [f"{_short(r['system_a'])} vs {_short(r['system_b'])} (n={r['n']})" for r in rows]
    left = [0.0] * len(rows)
    for outcome in ("win", "tie", "loss"):
        vals = [r[f"{outcome}_pct"] for r in rows]
        bars = ax.barh(labels, vals, left=left, color=OUTCOME_COLORS[outcome],
                       label=outcome.capitalize(), edgecolor="white", linewidth=0.7)
        txt_col = TEXT_DARK if outcome == "tie" else "white"
        ax.bar_label(bars, labels=[f"{v:.0f}%" if v >= 7 else "" for v in vals],
                     label_type="center", fontsize=8.2, fontweight="bold", color=txt_col)
        left = [a + b for a, b in zip(left, vals)]
    ax.axvline(50.0, color="#64748B", linestyle=":", linewidth=0.95, zorder=1)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("Percentage of Questions (System A Perspective)")
    ax.set_title("Overall Pairwise Outcomes (Judge Consensus)", pad=10)
    ax.legend(loc="lower right", fontsize=8.2, ncol=3)

    if with_criteria:
        ax2 = axes[0][1]
        crit_names = list(with_criteria[0]["criteria"].keys())
        n_rows = len(with_criteria)
        height = 0.80 / n_rows
        for c in range(len(crit_names) - 1):
            ax2.axhline(c + 0.5, color="#CBD5E1", linestyle="-", linewidth=0.6, zorder=1)
        for i, r in enumerate(with_criteria):
            ys = [c + (i - (n_rows - 1) / 2) * height for c in range(len(crit_names))]
            left = [0.0] * len(crit_names)
            for outcome in ("win", "tie", "loss"):
                vals = [float(r["criteria"][c][f"{outcome}_pct"]) for c in crit_names]
                ax2.barh(ys, vals, left=left, height=height * 0.90,
                         color=OUTCOME_COLORS[outcome], edgecolor="white", linewidth=0.45,
                         alpha=1.0 if i == 0 else 0.78)
                left = [a + b for a, b in zip(left, vals)]
        ax2.axvline(50.0, color="#64748B", linestyle=":", linewidth=0.95, zorder=2)
        ax2.set_yticks(range(len(crit_names)))
        ax2.set_yticklabels([c.capitalize() for c in crit_names], fontsize=9.0, fontweight="bold")
        ax2.invert_yaxis()
        ax2.set_xlim(0, 100)
        ax2.set_xlabel("Percentage of Questions (%) — Top to Bottom Matches Left Panel")
        ax2.set_title(f"Per-Criterion Win / Tie / Loss ({len(with_criteria)} Comparisons)", pad=10)
    return _save(fig, "win_rates.png", figures_dir)


def plot_latency_performance(results: dict, figures_dir: Optional[Path] = None):
    """Retrieval-only latency (mean +- std) vs quality; generation excluded."""
    scores = results.get("scoring_based_assessment", {})
    if not scores:
        return None
    systems = _systems_present(scores, "latency trade-off")
    breakdown = results.get("latency_breakdown") or {}
    lat = dict(results.get("retrieval_latency_seconds", {}))
    cb_label = next((s for s in systems if _is_closed_book_label(s)), BASELINE_LABEL)
    lat.setdefault(cb_label, 0.0)
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    points = []
    for sys_name in systems:
        if sys_name not in lat:
            continue
        x = float(lat[sys_name] or 0.0)
        std = ((breakdown.get(sys_name) or {}).get("retrieval_seconds_per_question") or {}).get("std")
        y = float(scores.get(sys_name, {}).get("overall_score", 0))
        style = _style(sys_name)
        is_hero = is_hcad_label(sys_name)
        is_ablation = "w/o " in sys_name
        eb_alpha = 0.25 if is_ablation else 0.85
        err_art = ax.errorbar(
            x, y, xerr=std if std else None, fmt=style["marker"],
            ms=11.5 if is_hero else 9.0,
            color=style["color"],
            markeredgecolor=TEXT_DARK if is_hero else "white",
            markeredgewidth=1.0,
            elinewidth=0.9 if is_ablation else 1.15,
            capsize=2.5 if is_ablation else 3.2,
            label=_short(sys_name), zorder=5 if is_hero else (2 if is_ablation else 3),
        )
        for line_coll in err_art[2]:
            line_coll.set_alpha(eb_alpha)
        for cap in err_art[1]:
            cap.set_alpha(eb_alpha)
        points.append((x, y, sys_name, is_hero, is_ablation))

    if points:
        ys_all = [p[1] for p in points]
        ax.set_ylim(max(0.0, min(ys_all) - 6.0), min(104.0, max(ys_all) + 7.5))
        # Stagger dense x/y clusters cleanly left/right and vertically so labels never overlap.
        xs_span = max(0.25, max(p[0] for p in points) - min(p[0] for p in points))
        ys_span = max(6.0, max(ys_all) - min(ys_all))
        placed: List[Tuple[float, float]] = []
        candidate_slots = [
            (8, 2, "left", "center"),
            (-9, 2, "right", "center"),
            (-10, 10, "right", "bottom"),
            (10, 10, "left", "bottom"),
            (-10, -10, "right", "top"),
            (10, -10, "left", "top"),
            (-12, 16, "right", "bottom"),
            (12, 16, "left", "bottom"),
            (12, -16, "left", "top"),
        ]
        for x, y, sys_name, is_hero, is_ablation in sorted(points, key=lambda t: (-t[3], -t[1], t[0])):
            other_markers = [(px, py) for px, py, nm, *_ in points if nm != sys_name]
            best_slot = candidate_slots[0]
            for slot in candidate_slots:
                dx, dy, _, _ = slot
                cand_x = x + (dx / 100.0) * xs_span
                cand_y = y + (dy / 45.0) * ys_span
                hits_marker = any(abs(cand_x - mx) < 0.08 * xs_span and abs(cand_y - my) < 0.06 * ys_span for mx, my in other_markers)
                hits_label = any(abs(cand_x - lx) < 0.16 * xs_span and abs(cand_y - ly) < 0.08 * ys_span for lx, ly in placed)
                if not hits_marker and not hits_label:
                    best_slot = slot
                    placed.append((cand_x, cand_y))
                    break
            else:
                placed.append((x + (best_slot[0] / 100.0) * xs_span, y + (best_slot[1] / 45.0) * ys_span))
            dx, dy, ha, va = best_slot
            lbl_txt = f"{_short(sys_name)} ({x:.2f}s)" if (is_hero or is_ablation) else f"{x:.2f}s"
            ax.annotate(
                lbl_txt, (x, y), textcoords="offset points", xytext=(dx, dy),
                ha=ha, va=va, fontsize=7.6,
                fontweight="bold" if is_hero else "normal",
                color=TEXT_DARK if is_hero else TEXT_MUTED,
            )

    ax.set_xlabel("Retrieval-Only Latency per Question (s, Mean ± SD)")
    ax.set_ylabel("Overall Rubric Score (0–100)")
    ax.set_title("Retrieval Latency vs. Answer Quality Trade-off", pad=10)
    ax.legend(fontsize=8.2, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    return _save(fig, "latency_performance.png", figures_dir)


def plot_latency_breakdown(results: dict, figures_dir: Optional[Path] = None):
    """Stacked retrieval vs generation seconds per arm (disentangled latency)."""
    breakdown = results.get("latency_breakdown") or {}
    if not breakdown:
        return None
    cb_in_scores = [
        s for s in (results.get("scoring_based_assessment") or {})
        if _is_closed_book_label(s) and s not in SYSTEM_ORDER
    ]
    cb_in_bk = [s for s in breakdown if _is_closed_book_label(s) and s not in SYSTEM_ORDER]
    order = list(dict.fromkeys(cb_in_bk + cb_in_scores + SYSTEM_ORDER))
    systems = [s for s in order if s in breakdown] + \
        [s for s in breakdown if s not in order]
    ret = [(breakdown[s]["retrieval_seconds_per_question"] or {}).get("mean") or 0.0 for s in systems]
    gen = [(breakdown[s]["generation_seconds"] or {}).get("mean") or 0.0 for s in systems]
    totals = [r + g for r, g in zip(ret, gen)]
    fig, ax = plt.subplots(figsize=(max(8.4, 1.3 * len(systems) + 3.0), 5.2))
    names = [_short(s) for s in systems]
    ax.bar(names, ret, color="#0072B2", edgecolor="white", linewidth=0.6,
           label="Retrieval (Embed + Search + Graph + GS + Gate)")
    b2 = ax.bar(names, gen, bottom=ret, color="#E69F00", edgecolor="white", linewidth=0.6,
                label="Generation (Prefill + Decode)")
    ax.bar_label(b2, fmt="%.1fs", label_type="center", fontsize=7.6, fontweight="bold", color=TEXT_DARK)
    for idx, (r, tot, s) in enumerate(zip(ret, totals, systems)):
        is_hero = is_hcad_label(s)
        ax.annotate(
            f"{tot:.1f}s\n({r:.2f}s ret)",
            (idx, tot),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if is_hero else "normal",
            color=TEXT_DARK if is_hero else TEXT_MUTED,
        )
    if totals:
        ax.set_ylim(0, max(1.0, max(totals)) * 1.18)
    ax.set_ylabel("Mean Seconds per Question (s)")
    ax.set_title("End-to-End Latency Decomposition: Retrieval vs. Generation")
    ax.legend(fontsize=8.2, loc="upper right")
    plt.setp(ax.get_xticklabels(), rotation=26, ha="right")
    return _save(fig, "latency_breakdown.png", figures_dir)


def plot_citation_grounding(results: dict, figures_dir: Optional[Path] = None):
    """Citation coverage / count / precision for every arm."""
    citations = _relabel(results.get("citation_precision", {}))
    scores = results.get("scoring_based_assessment", {})
    if not citations:
        return None
    systems = _systems_present(scores, "citation grounding")
    cb_label = next((s for s in systems if _is_closed_book_label(s)), BASELINE_LABEL)
    if cb_label not in citations:
        n_baseline = (next(iter(citations.values()), {}) or {}).get("n_answers", 0)
        citations[cb_label] = {"n_answers_with_citations": 0, "n_answers": n_baseline,
                               "total_citations": 0, "mean_precision": None}
    systems = [s for s in systems if s in citations]
    coverage, totals, precisions = [], [], []
    for sys_name in systems:
        c = citations.get(sys_name, {})
        n_ans = c.get("n_answers", 0) or 1
        coverage.append((c.get("n_answers_with_citations", 0) / n_ans) * 100.0)
        totals.append(c.get("total_citations", 0))
        mp = c.get("mean_precision")
        precisions.append(mp * 100.0 if mp is not None else 0.0)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    specs = [("Citation Coverage (% of Answers)", coverage, 100),
             ("Total Verified [Evidence i] Citations", totals, None),
             ("Mean Citation Precision (%)", precisions, 100)]
    names = [_short(s) for s in systems]
    for ax, (title, ys, ymax) in zip(axes, specs):
        bars = ax.bar(names, ys, color=[_style(s)["color"] for s in systems],
                      edgecolor="white", linewidth=0.6)
        for bar, s in zip(bars, systems):
            if is_hcad_label(s):
                bar.set_edgecolor(TEXT_DARK)
                bar.set_linewidth(1.05)
                bar.set_zorder(3)
        ax.bar_label(bars, fmt="%.1f" if ymax else "%.0f", fontsize=7.5, padding=2.5)
        ax.set_title(title, fontsize=10.2)
        plt.setp(ax.get_xticklabels(), rotation=32, ha="right", fontsize=8.0)
        if ymax:
            ax.set_ylim(0, ymax * 1.12)
        elif ys:
            ax.set_ylim(0, max(1.0, max(ys)) * 1.15)
    fig.suptitle("Citation & Evidence Grounding (Closed-Book Arm Cites Zero by Construction)",
                 y=1.02)
    return _save(fig, "citation_grounding.png", figures_dir)


def _format_hallucination_title(sys_name: str, mode: str) -> str:
    """Render readable chart title without raw slug prefixes like detector_..."""
    clean = str(sys_name or "system")
    if mode == "detector" and clean.startswith("detector_"):
        model_slug = clean[len("detector_"):]
        return f"MedHallu Hallucination Detector ({model_slug})"
    return f"MedHallu ({mode}) — {clean}"


def plot_hallucination_tiers(hallu_path: Path | None = None,
                             figures_dir: Optional[Path] = None):
    """MedHallu by difficulty tier.

    detector mode   -> F1 of the hallucination classifier;
    system_answers  -> hallucination RATE of the system's own answers
                       (F1 is undefined there: there is no ground-truth label
                       per generated answer).
    """
    if hallu_path is None or not Path(hallu_path).exists():
        return None
    data = json.loads(Path(hallu_path).read_text(encoding="utf-8"))
    tiers = ["easy", "medium", "hard"]
    mode = data.get("evaluation_mode", "detector")
    if mode == "system_answers":
        key, ylabel, bar_color = "hallucination_rate", "Hallucination Rate (Lower is Better)", "#D55E00"
    else:
        key, ylabel, bar_color = "f1", "Detection F1 Score (Higher is Better)", "#008060"
    ys = [float((data.get(t) or {}).get(key) or 0.0) for t in tiers]
    ns = [(data.get(t) or {}).get("n", "") for t in tiers]
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    bars = ax.bar([f"{t.capitalize()}\n(n={n})" if n != "" else t.capitalize() for t, n in zip(tiers, ns)],
                  ys, color=bar_color, edgecolor=TEXT_DARK, linewidth=0.75, width=0.55)
    ax.bar_label(bars, fmt="%.3f", fontsize=8.8, fontweight="bold", padding=3)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel)
    ax.set_title(_format_hallucination_title(str(data.get("system", "system")), mode))
    from src.config import safe_artifact_slug
    return _save(fig, f"hallucination_tiers_{safe_artifact_slug(str(data.get('system', 'system')))}.png",
                 figures_dir)


def plot_hallucination_comparison(hallu_paths: Sequence[Path],
                                  figures_dir: Optional[Path] = None):
    """Side-by-side MedHallu hallucination rate chart across system_answers arms."""
    sys_runs = []
    for hp in hallu_paths:
        p = Path(hp)
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("evaluation_mode") == "system_answers":
            sys_runs.append(data)
    if len(sys_runs) < 2:
        return None
    sys_runs.sort(key=lambda d: (is_hcad_label(str(d.get("system", ""))), str(d.get("system", ""))))
    buckets = [("overall", "Overall"), ("easy", "Easy"), ("medium", "Medium"), ("hard", "Hard")]
    fig, ax = plt.subplots(figsize=(max(7.6, 1.5 * len(sys_runs) + 4.5), 4.6))
    n_sys = len(sys_runs)
    width = 0.78 / n_sys
    for idx, d in enumerate(sys_runs):
        name = canonical_system_label(str(d.get("system", "system")))
        xs = [b + (idx - (n_sys - 1) / 2) * width for b in range(len(buckets))]
        ys = [float((d.get(k) or {}).get("hallucination_rate") or 0.0) * 100.0 for k, _ in buckets]
        is_hero = is_hcad_label(name)
        bars = ax.bar(
            xs, ys, width=width * 0.92,
            label=_short(name),
            color=_style(name)["color"],
            **bar_edge_kwargs(is_hero),
        )
        ax.bar_label(bars, fmt="%.1f%%", fontsize=7.6, fontweight="bold" if is_hero else "normal",
                     color=TEXT_DARK if is_hero else TEXT_MUTED, padding=2.5)
    ax.set_xticks(range(len(buckets)))
    ax.set_xticklabels([lbl for _, lbl in buckets], fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 108.0)
    ax.set_ylabel("Hallucination Rate (%, Lower is Better)")
    ax.set_title("MedHallu Faithfulness Comparison Across Systems")
    ax.legend(fontsize=8.5, loc="upper right")
    return _save(fig, "hallucination_comparison.png", figures_dir)


def plot_all(results: dict, hallu_path: Path | None = None,
             figures_dir: Optional[Path] = None) -> list:
    results = normalize_results(results)
    return [p for p in [plot_dimension_scores(results, figures_dir),
                        plot_difficulty_tiers(results, figures_dir),
                        plot_win_rates(results, figures_dir),
                        plot_latency_performance(results, figures_dir),
                        plot_latency_breakdown(results, figures_dir),
                        plot_citation_grounding(results, figures_dir),
                        plot_hallucination_tiers(hallu_path, figures_dir)] if p]
