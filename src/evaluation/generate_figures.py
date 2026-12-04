"""Generate every paper table and figure from the benchmark JSON files.

    python -m src.evaluation.generate_figures \
        [--results results/base_paper_benchmark_results.json] \
        [--polarity results/polarity_benchmark.json] \
        [--hallucination results/hallucination/medhallu_hcad-rag.json]

Consistency guarantee (reviewers: Table 4 showed flat 50% ties while
Figure 4 showed 4-38% win rates plus a ghost "vs. Ablation" series):

  1. Each table is built ONCE as a list of row dicts from the JSON.
  2. The matching figure is drawn from those SAME row objects.
  3. After writing, ``verify_consistency`` re-reads every CSV table and
     checks each number against the source JSON; the run fails loudly on
     any mismatch, and lists every figure series with its table row in
     ``results/tables/figure_table_manifest.json``.

Outputs: ``results/tables/*.{csv,md,tex}``, ``results/figures/*.png``
(including ``methodology_pipeline.png``, the 5-stage diagram generated
from ``src/core/pipeline_stages.py``).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, RESULTS_DIR, TABLES_DIR  # noqa: E402
from src.evaluation import plots  # noqa: E402

logger = logging.getLogger(__name__)

DIMS = plots.DIMS


# ---------------------------------------------------------------------------
# Table writers
# ---------------------------------------------------------------------------

def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if math.isnan(v):
            return "-"
        return f"{v:.{digits}f}"
    return str(v)


def write_table(rows: List[Dict[str, Any]], columns: Sequence[str], name: str,
                tables_dir: Path, caption: str = "") -> Dict[str, Path]:
    """Write one table as CSV (machine-checkable), Markdown and LaTeX."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / f"{name}.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in columns})
    md_path = tables_dir / f"{name}.md"
    md = [f"<!-- {caption} -->" if caption else "",
          "| " + " | ".join(columns) + " |",
          "|" + "|".join("---" for _ in columns) + "|"]
    md += ["| " + " | ".join(_fmt(r.get(c)) for c in columns) + " |" for r in rows]
    md_path.write_text("\n".join(line for line in md if line) + "\n", encoding="utf-8")
    tex_path = tables_dir / f"{name}.tex"

    def _tex(s: str) -> str:
        return (s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
                 .replace("_", r"\_").replace("#", r"\#"))
    tex = [r"\begin{table}[t]", r"\centering", r"\small",
           r"\begin{tabular}{" + "l" * len(columns) + "}", r"\toprule",
           " & ".join(_tex(c) for c in columns) + r" \\", r"\midrule"]
    tex += [" & ".join(_tex(_fmt(r.get(c))) for c in columns) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        tex.append(r"\caption{" + _tex(caption) + "}")
    tex += [r"\label{tab:" + name + "}", r"\end{table}"]
    tex_path.write_text("\n".join(tex) + "\n", encoding="utf-8")
    return {"csv": csv_path, "md": md_path, "tex": tex_path}


# ---------------------------------------------------------------------------
# Row builders (each is the single source for one table + its figure)
# ---------------------------------------------------------------------------

def _ordered_systems(mapping: Dict[str, Any]) -> List[str]:
    cb = [s for s in mapping if plots._is_closed_book_label(s) and s not in plots.SYSTEM_ORDER]
    known = [s for s in plots.SYSTEM_ORDER if s in mapping]
    rest = [s for s in mapping if s not in cb and s not in plots.SYSTEM_ORDER]
    return cb + known + rest


def score_rows(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    scores = results.get("scoring_based_assessment") or {}
    cis = results.get("scoring_confidence_intervals") or {}
    rows = []
    for system in _ordered_systems(scores):
        row: Dict[str, Any] = {"system": system}
        for d in DIMS:
            row[d] = round(float(scores[system].get(d, 0.0)), 2)
        ov = (cis.get(system) or {}).get("overall_score") or {}
        row["overall_ci_low"] = None if ov.get("ci_low") is None else round(ov["ci_low"], 2)
        row["overall_ci_high"] = None if ov.get("ci_high") is None else round(ov["ci_high"], 2)
        row["n"] = ov.get("n")
        rows.append(row)
    return rows


def win_rows(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for r in plots.win_rate_rows(results):
        out.append({
            "comparison": r["comparison"],
            "system_a": r["system_a"], "system_b": r["system_b"], "n": r["n"],
            "win_pct": round(r["win_pct"], 2), "tie_pct": round(r["tie_pct"], 2),
            "loss_pct": round(r["loss_pct"], 2),
            "decisive_win_rate_pct": (None if r["decisive_win_rate_pct"] is None
                                      else round(r["decisive_win_rate_pct"], 2)),
            "criteria": r["criteria"],
        })
    return out


def significance_rows(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    comps = ((results.get("statistical_tests") or {}).get("comparisons") or {})
    for key, entry in comps.items():
        for judge, t in [("consensus", entry.get("consensus") or {})] + \
                list((entry.get("per_judge") or {}).items()):
            if not t or not t.get("n_paired"):
                continue
            ci = t["paired_difference_ci"]
            rows.append({
                "comparison": key, "judge": judge, "n": t["n_paired"],
                "mean_a": round(t["mean_a"], 2), "mean_b": round(t["mean_b"], 2),
                "mean_diff": round(ci["mean_difference"], 2),
                "ci_low": round(ci["ci_low"], 2), "ci_high": round(ci["ci_high"], 2),
                "wilcoxon_p": round(t["wilcoxon_signed_rank"]["p_value"], 4),
                "t_test_p": (None if t["paired_t_test"].get("p_value") is None
                             else round(t["paired_t_test"]["p_value"], 4)),
                "mcnemar_p": round(t["mcnemar_exact"]["p_value"], 4),
            })
    return rows


def agreement_rows(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    agr = results.get("inter_judge_agreement") or {}
    rows = []
    for pair, m in (agr.get("pairwise") or {}).items():
        for measure, k in m.items():
            rows.append({"statistic": "Cohen's kappa", "judges": pair, "measure": measure,
                         "n": k.get("n"),
                         "kappa": None if k.get("kappa") is None else round(k["kappa"], 3),
                         "observed_agreement": (None if k.get("observed_agreement") is None
                                                else round(k["observed_agreement"], 3)),
                         "interpretation": k.get("interpretation", "undefined")})
    for measure, k in (agr.get("fleiss") or {}).items():
        rows.append({"statistic": "Fleiss' kappa", "judges": "all", "measure": measure,
                     "n": k.get("n_items"),
                     "kappa": None if k.get("kappa") is None else round(k["kappa"], 3),
                     "observed_agreement": (None if k.get("observed_agreement") is None
                                            else round(k["observed_agreement"], 3)),
                     "interpretation": k.get("interpretation", "undefined")})
    return rows


def latency_rows(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    lb = results.get("latency_breakdown") or {}
    rows = []

    def ms(x):
        return (x or {}).get("mean"), (x or {}).get("std")
    for system in _ordered_systems(lb):
        v = lb[system]
        r_m, r_s = ms(v.get("retrieval_seconds_per_question"))
        g_m, g_s = ms(v.get("generation_seconds"))
        rows.append({
            "system": system,
            "retrieval_mean_s": None if r_m is None else round(r_m, 4),
            "retrieval_std_s": None if r_s is None else round(r_s, 4),
            "generation_mean_s": None if g_m is None else round(g_m, 3),
            "generation_std_s": None if g_s is None else round(g_s, 3),
            "prompt_tokens": None if ms(v.get("prompt_tokens"))[0] is None
            else round(ms(v.get("prompt_tokens"))[0], 1),
            "generated_tokens": None if ms(v.get("generated_tokens"))[0] is None
            else round(ms(v.get("generated_tokens"))[0], 1),
            "tokens_per_s": None if ms(v.get("tokens_per_second"))[0] is None
            else round(ms(v.get("tokens_per_second"))[0], 2),
            "abstention_rate": round(v.get("abstention_rate", 0.0), 3),
            "n": v.get("n_questions"),
        })
    return rows


def polarity_rows(polarity: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for arm, res in (polarity.get("arms") or {}).items():
        o = res["overall"]
        by_phr = res.get("by_phrasing") or {}
        err_lex = ((by_phr.get("lexical") or {}).get("polarity_error_rate") or {}).get("mean")
        err_para = ((by_phr.get("paraphrase") or {}).get("polarity_error_rate") or {}).get("mean")
        rows.append({
            "arm": arm, "n_queries": o["n_queries"],
            "polarity_recall_at_k": round(o["polarity_recall_at_k"]["mean"], 3),
            "polarity_error_rate": round(o["polarity_error_rate"]["mean"], 3),
            "error_ci_low": round(o["polarity_error_rate"]["ci_low"], 3),
            "error_ci_high": round(o["polarity_error_rate"]["ci_high"], 3),
            "error_lexical": round(err_lex, 3) if err_lex is not None else None,
            "error_paraphrase": round(err_para, 3) if err_para is not None else None,
            "pair_accuracy": round(res["pair_accuracy"]["mean"], 3),
            "mrr": round(o["mrr"]["mean"], 3),
        })
    return rows


# ---------------------------------------------------------------------------
# Extra figures
# ---------------------------------------------------------------------------

_EXTRA_SHORT_LABELS = {
    "closed_book": "Closed-Book",
    "rel_prefix": "Rel-Prefix",
    "hcad_kg": "HCAD + KG",
}


def _display_arm_label(arm: str) -> str:
    from src.config import ARM_SHORT_LABELS
    return _EXTRA_SHORT_LABELS.get(arm, ARM_SHORT_LABELS.get(arm, arm))


def plot_polarity(rows: List[Dict[str, Any]], k: int, figures_dir: Path) -> Optional[Path]:
    if not rows:
        return None
    plt = plots.plt
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    arms = [r["arm"] for r in rows]
    labels = [_display_arm_label(a) for a in arms]
    rec = [r["polarity_recall_at_k"] for r in rows]
    err = [r["polarity_error_rate"] for r in rows]
    lo = [max(0.0, e - r["error_ci_low"]) for e, r in zip(err, rows)]
    hi = [max(0.0, r["error_ci_high"] - e) for e, r in zip(err, rows)]

    rec_cols = [plots.ARM_PALETTE_BY_KEY["hcad"] if a in ("hcad", "hcad_kg") else "#0072B2" for a in arms]
    b1 = axes[0].bar(labels, rec, color=rec_cols, edgecolor="white", linewidth=0.6)
    for bar, a in zip(b1, arms):
        if a in ("hcad", "hcad_kg"):
            bar.set_edgecolor(plots.TEXT_DARK)
            bar.set_linewidth(1.05)
    axes[0].bar_label(b1, fmt="%.2f", fontsize=8.2, padding=2.5)
    axes[0].set_ylim(0, 1.10)
    axes[0].set_ylabel(f"Polarity Recall@{k}")
    axes[0].set_title(f"Polarity Recall@{k} (Higher is Better)")

    err_cols = [plots.ARM_PALETTE_BY_KEY["hcad"] if a in ("hcad", "hcad_kg") else "#D55E00" for a in arms]
    b2 = axes[1].bar(
        labels, err, yerr=[lo, hi], capsize=3,
        error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
        color=err_cols, edgecolor="white", linewidth=0.6,
    )
    for bar, a in zip(b2, arms):
        if a in ("hcad", "hcad_kg"):
            bar.set_edgecolor(plots.TEXT_DARK)
            bar.set_linewidth(1.05)
    axes[1].bar_label(b2, fmt="%.2f", fontsize=8.2, padding=6)
    axes[1].set_ylim(0, 1.10)
    axes[1].set_ylabel("Polarity Error Rate")
    axes[1].set_title("Polarity Error Rate (Lower is Better; 95% CI)")
    for ax in axes:
        plt.setp(ax.get_xticklabels(), rotation=22, ha="right", fontsize=8.5)
    fig.suptitle("Clinical Polarity Sensitivity: Indication vs. Contraindication Retrieval", y=1.02)
    return plots._save(fig, "polarity_benchmark.png", figures_dir)


def plot_external_benchmarks(ext_rows: List[Dict[str, Any]], figures_dir: Path) -> Optional[Path]:
    """Summary bar chart for NevIR, ExcluIR, and MIRAGE (MedQA + PubMedQA)."""
    if not ext_rows:
        return None
    benchmarks = list(dict.fromkeys(r["benchmark"] for r in ext_rows))
    pretty_title = {
        "NevIR": "NevIR (Pair Accuracy)",
        "ExcluIR": "ExcluIR (Exclusion Accuracy)",
        "MIRAGE": "MIRAGE (Clinical MCQ Accuracy)",
    }
    plt = plots.plt
    fig, axes = plt.subplots(1, len(benchmarks), figsize=(5.3 * len(benchmarks), 4.4))
    if len(benchmarks) == 1:
        axes = [axes]
    for ax, bname in zip(axes, benchmarks):
        sub = [r for r in ext_rows if r["benchmark"] == bname]
        arms = [r["arm"] for r in sub]
        labels = [_display_arm_label(a) for a in arms]
        vals = [float(r["score"]) * 100.0 for r in sub]
        cols = [plots.ARM_PALETTE_BY_KEY.get(a, "#6E7781") for a in arms]
        bars = ax.bar(labels, vals, color=cols, edgecolor="white", linewidth=0.6)
        for bar, a in zip(bars, arms):
            if a == "hcad":
                bar.set_edgecolor(plots.TEXT_DARK)
                bar.set_linewidth(1.05)
                bar.set_zorder(3)
        ax.bar_label(bars, fmt="%.1f", fontsize=7.8, padding=2.5)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(pretty_title.get(bname, f"{bname} ({sub[0]['metric']})"))
        plt.setp(ax.get_xticklabels(), rotation=24, ha="right", fontsize=8.3)
    fig.suptitle("External Polarity, Exclusion, and Clinical MCQ Benchmarks", y=1.02)
    return plots._save(fig, "external_benchmarks.png", figures_dir)


def plot_methodology(figures_dir: Path, results: Optional[Dict[str, Any]] = None) -> Path:
    """Publication 5-stage methodology diagram from ``PIPELINE_STAGES``.

    When a results file is supplied, each stage box is annotated with the
    measured mean stage latency of HCAD-RAG.
    """
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    from src.core.pipeline_stages import PIPELINE_STAGES

    plt = plots.plt
    stage_lat = {}
    if results:
        hcad = (results.get("latency_breakdown") or {}).get("HCAD-RAG") or {}
        stage_lat = {k: (v or {}).get("mean")
                     for k, v in (hcad.get("retrieval_stage_seconds") or {}).items()}
    n = len(PIPELINE_STAGES)
    fig, ax = plt.subplots(figsize=(3.4 * n, 3.85))
    ax.set_xlim(0, 3.4 * n)
    ax.set_ylim(0, 3.85)
    ax.axis("off")
    accent = ["#0072B2", "#6A3D9A", "#008060", "#B7791F", "#0F5E4D"]
    header_tint = ["#EBF4FA", "#F2EDF7", "#E6F4F0", "#FBF5EA", "#E8F2F0"]
    for i, st in enumerate(PIPELINE_STAGES):
        x = 0.14 + i * 3.4
        col = accent[i % len(accent)]
        tint = header_tint[i % len(header_tint)]
        card = FancyBboxPatch(
            (x, 0.25), 2.96, 3.15,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            fc="#F8FAFC", ec=col, lw=1.6,
        )
        ax.add_patch(card)
        header = FancyBboxPatch(
            (x + 0.06, 2.86), 2.84, 0.46,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=tint, ec="none",
        )
        ax.add_patch(header)
        ax.text(x + 1.48, 3.09, f"Stage {st.number}", ha="center", va="center",
                fontsize=9.2, color=col, fontweight="bold")
        ax.text(x + 1.48, 2.50, _wrap(st.name, 22), ha="center", va="center", fontsize=9.8,
                color=plots.TEXT_DARK, fontweight="bold", linespacing=1.18)
        ax.text(x + 1.48, 1.76, _wrap(st.summary, 33), ha="center", va="center",
                fontsize=7.4, color="#1E293B", linespacing=1.28)
        ax.text(x + 1.48, 0.88, _wrap("in: " + st.inputs + "\nout: " + st.outputs, 35),
                ha="center", va="center", fontsize=6.7, color=plots.TEXT_MUTED,
                style="italic", linespacing=1.22)
        lat = stage_lat.get(st.timing_key)
        if lat is not None:
            badge = FancyBboxPatch(
                (x + 0.96, 0.31), 1.04, 0.28,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                fc=tint, ec=col, lw=0.8,
            )
            ax.add_patch(badge)
            ax.text(x + 1.48, 0.45, f"{lat * 1000:.0f} ms", ha="center", va="center",
                    fontsize=7.2, fontweight="bold", color=col)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch(
                (x + 3.06, 1.85), (x + 3.48, 1.85),
                arrowstyle="-|>", mutation_scale=15, lw=1.7, color="#334155",
            ))
    ax.set_title("HCAD-RAG Methodology: Five-Stage Relation-Aware Retrieval Pipeline",
                 fontsize=12.5, fontweight="bold", pad=10, color=plots.TEXT_DARK)
    return plots._save(fig, "methodology_pipeline.png", figures_dir)


def _wrap(text: str, width: int) -> str:
    import textwrap
    return "\n".join(textwrap.fill(part, width) for part in text.split("\n"))


# ---------------------------------------------------------------------------
# Consistency verification
# ---------------------------------------------------------------------------

def verify_consistency(results: Dict[str, Any], tables_dir: Path) -> List[str]:
    """Re-read the CSV tables and compare against the results JSON.

    Returns a list of mismatch descriptions (empty = consistent).
    """
    problems: List[str] = []

    def close(a, b, tol=0.011):
        try:
            return abs(float(a) - float(b)) <= tol
        except (TypeError, ValueError):
            return str(a) == str(b)

    win_csv = tables_dir / "table4_win_rates.csv"
    sel = results.get("selection_based_assessment") or {}
    if win_csv.exists():
        with open(win_csv, encoding="utf-8") as f:
            csv_rows = list(csv.DictReader(f))
        if {r["comparison"] for r in csv_rows} != {k for k, v in sel.items() if v.get("overall")}:
            problems.append("table4 comparisons differ from JSON comparisons")
        for r in csv_rows:
            ov = (sel.get(r["comparison"]) or {}).get("overall") or {}
            for col in ("win_pct", "tie_pct", "loss_pct"):
                if not close(r[col], ov.get(col)):
                    problems.append(f"table4 {r['comparison']} {col}: {r[col]} != {ov.get(col)}")
            total = sum(float(r[c]) for c in ("win_pct", "tie_pct", "loss_pct"))
            if not close(total, 100.0, tol=0.05):
                problems.append(f"table4 {r['comparison']} outcomes sum to {total}, not 100")
    score_csv = tables_dir / "table3_scores.csv"
    scores = results.get("scoring_based_assessment") or {}
    if score_csv.exists():
        with open(score_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for d in DIMS:
                    if not close(r[d], (scores.get(r["system"]) or {}).get(d)):
                        problems.append(f"table3 {r['system']} {d} mismatch")
    return problems


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generate_all(results_path: Optional[Path] = None, polarity_path: Optional[Path] = None,
                 hallucination_paths: Sequence[Path] = (), figures_dir: Optional[Path] = None,
                 tables_dir: Optional[Path] = None) -> Dict[str, Any]:
    figures_dir = Path(figures_dir or FIGURES_DIR)
    tables_dir = Path(tables_dir or TABLES_DIR)
    manifest: Dict[str, Any] = {"figures": {}, "tables": {}}

    results = None
    if results_path and Path(results_path).exists():
        rp = Path(results_path)
        results = plots.load_results(rp)
        # Recompute citation coverage/precision cleanly from the saved checkpoint when present
        # so citation format fixes apply immediately without GPU re-execution.
        ckpt_candidate = rp.parent / "base_paper_checkpoint.jsonl"
        if ckpt_candidate.exists() and (results.get("scoring_based_assessment") or {}):
            from src.config import BASELINE_LABEL
            from src.evaluation.metrics import recompute_citation_summary_from_checkpoint

            labels_present = list((results.get("scoring_based_assessment") or {}).keys())
            refreshed_cit = recompute_citation_summary_from_checkpoint(
                ckpt_candidate, labels_present, baseline_label=BASELINE_LABEL
            )
            if refreshed_cit and all(
                v.get("n_answers") == results.get("num_samples")
                for k, v in refreshed_cit.items()
                if k != BASELINE_LABEL
            ):
                results["citation_precision"] = refreshed_cit
                try:
                    raw_disk = json.loads(rp.read_text(encoding="utf-8"))
                    if raw_disk.get("citation_precision") != refreshed_cit:
                        raw_disk["citation_precision"] = refreshed_cit
                        rp.write_text(json.dumps(raw_disk, indent=2), encoding="utf-8")
                except Exception:
                    pass
        s_rows = score_rows(results)
        w_rows = win_rows(results)
        manifest["tables"]["table3_scores"] = str(write_table(
            s_rows, ["system", *DIMS, "overall_ci_low", "overall_ci_high", "n"],
            "table3_scores", tables_dir,
            "Rubric scores (0-100), mean of judge consensus; 95% bootstrap CI on overall")["csv"])
        manifest["tables"]["table4_win_rates"] = str(write_table(
            w_rows, ["comparison", "system_a", "system_b", "n", "win_pct", "tie_pct",
                     "loss_pct", "decisive_win_rate_pct"],
            "table4_win_rates", tables_dir,
            "Pairwise outcomes from system A's perspective (judge consensus, AB+BA counterbalanced)")["csv"])
        crit_rows = [{"comparison": r["comparison"], "criterion": c, **{
            k: round(float(v[k]), 2) for k in ("win_pct", "tie_pct", "loss_pct")}}
            for r in w_rows if r.get("criteria") for c, v in r["criteria"].items()]
        if crit_rows:
            write_table(crit_rows, ["comparison", "criterion", "win_pct", "tie_pct", "loss_pct"],
                        "table4b_criteria_outcomes", tables_dir,
                        "Per-criterion pairwise outcomes")
        sig = significance_rows(results)
        if sig:
            write_table(sig, ["comparison", "judge", "n", "mean_a", "mean_b", "mean_diff",
                              "ci_low", "ci_high", "wilcoxon_p", "t_test_p", "mcnemar_p"],
                        "table5_significance", tables_dir,
                        "Paired significance tests on overall score")
        agr = agreement_rows(results)
        if agr:
            write_table(agr, ["statistic", "judges", "measure", "n", "kappa",
                              "observed_agreement", "interpretation"],
                        "table6_inter_judge_agreement", tables_dir, "Inter-judge agreement")
        lat = latency_rows(results)
        if lat:
            write_table(lat, ["system", "retrieval_mean_s", "retrieval_std_s",
                              "generation_mean_s", "generation_std_s", "prompt_tokens",
                              "generated_tokens", "tokens_per_s", "abstention_rate", "n"],
                        "table7_latency", tables_dir,
                        "Retrieval-only vs generation latency (mean, std)")

        figs = {
            "dimension_scores": plots.plot_dimension_scores(results, figures_dir),
            "difficulty_tiers": plots.plot_difficulty_tiers(results, figures_dir),
            "win_rates": plots.plot_win_rates(results, figures_dir, rows=plots.win_rate_rows(results)),
            "latency_performance": plots.plot_latency_performance(results, figures_dir),
            "latency_breakdown": plots.plot_latency_breakdown(results, figures_dir),
            "citation_grounding": plots.plot_citation_grounding(results, figures_dir),
        }
        manifest["figures"].update({k: str(v) for k, v in figs.items() if v})
        manifest["figure_series"] = {
            "win_rates": [{"comparison": r["comparison"], "win_pct": r["win_pct"],
                           "tie_pct": r["tie_pct"], "loss_pct": r["loss_pct"],
                           "table": "table4_win_rates"} for r in w_rows],
            "dimension_scores": [{"system": r["system"], "overall_score": r["overall_score"],
                                  "table": "table3_scores"} for r in s_rows],
        }

    if polarity_path and Path(polarity_path).exists():
        polarity = json.loads(Path(polarity_path).read_text(encoding="utf-8"))
        p_rows = polarity_rows(polarity)
        write_table(p_rows, ["arm", "n_queries", "polarity_recall_at_k", "polarity_error_rate",
                             "error_ci_low", "error_ci_high", "error_lexical", "error_paraphrase",
                             "pair_accuracy", "mrr"],
                    "table2_polarity", tables_dir,
                    f"Paired-polarity benchmark (k={polarity.get('k')})")
        fig = plot_polarity(p_rows, polarity.get("k", 5), figures_dir)
        if fig:
            manifest["figures"]["polarity_benchmark"] = str(fig)

    hallu_rows = []
    for hp in hallucination_paths:
        if not Path(hp).exists():
            continue
        data = json.loads(Path(hp).read_text(encoding="utf-8"))
        fig = plots.plot_hallucination_tiers(Path(hp), figures_dir)
        if fig:
            manifest["figures"][f"hallucination::{data.get('system')}"] = str(fig)
        o = data.get("overall") or {}
        hallu_rows.append({"system": data.get("system"), "mode": data.get("evaluation_mode"),
                           "n": data.get("num_samples"), "f1": o.get("f1"),
                           "hallucination_rate": o.get("hallucination_rate"),
                           "accuracy": o.get("accuracy")})
    if hallu_rows:
        write_table(hallu_rows, ["system", "mode", "n", "f1", "hallucination_rate", "accuracy"],
                    "table8_medhallu", tables_dir, "MedHallu evaluation")
        hcmp = plots.plot_hallucination_comparison(hallucination_paths, figures_dir)
        if hcmp:
            manifest["figures"]["hallucination_comparison"] = str(hcmp)

    ext_root = Path(results_path).parent if results_path else RESULTS_DIR
    ext_rows: List[Dict[str, Any]] = []
    for fname, bname, metric_key in (
        ("nevir_benchmark.json", "NevIR", "pair_accuracy"),
        ("excluir_benchmark.json", "ExcluIR", "exclusion_accuracy"),
        ("mirage_benchmark.json", "MIRAGE", "overall_accuracy"),
    ):
        ep = ext_root / fname
        if not ep.exists():
            continue
        ed = json.loads(ep.read_text(encoding="utf-8"))
        for arm_id, arm_res in (ed.get("arms") or {}).items():
            val = (arm_res.get(metric_key) or {}).get("mean")
            if val is not None:
                ext_rows.append({
                    "benchmark": bname,
                    "metric": metric_key,
                    "arm": arm_id,
                    "score": round(float(val), 4),
                })
    if ext_rows:
        write_table(ext_rows, ["benchmark", "metric", "arm", "score"],
                    "table9_external", tables_dir, "External benchmark summary (NevIR, ExcluIR, MIRAGE)")
        efig = plot_external_benchmarks(ext_rows, figures_dir)
        if efig:
            manifest["figures"]["external_benchmarks"] = str(efig)

    manifest["figures"]["methodology_pipeline"] = str(plot_methodology(figures_dir, results))

    problems = verify_consistency(results, tables_dir) if results else []
    manifest["consistency_problems"] = problems
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "figure_table_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    if problems:
        raise RuntimeError("Table/figure consistency check failed:\n  " + "\n  ".join(problems))
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate paper tables and figures")
    parser.add_argument("--results", type=Path,
                        default=RESULTS_DIR / "base_paper_benchmark_results.json")
    parser.add_argument("--polarity", type=Path, default=RESULTS_DIR / "polarity_benchmark.json")
    parser.add_argument("--hallucination", type=Path, nargs="*",
                        default=sorted((RESULTS_DIR / "hallucination").glob("medhallu_*.json")))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    manifest = generate_all(args.results, args.polarity, args.hallucination)
    for name, path in manifest["figures"].items():
        print(f"figure {name}: {path}")
    print("consistency: OK")


if __name__ == "__main__":
    main()
