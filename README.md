<div align="center">

# 🩺 TRIAGE · HCAD-RAG

### **Gated Evidence Selection, Clinical Polarity Alignment & Context Decoupling for Biomedical RAG**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Ollama 4-Bit](https://img.shields.io/badge/LLM-100%25%20Local%20Ollama%204--bit-111827?style=for-the-badge&logo=ollama&logoColor=white)](src/generator_models.py)
[![PrimeKG + StatPearls](https://img.shields.io/badge/Corpus-PrimeKG%20%2B%20StatPearls%20%2B%20PMC-0F766E?style=for-the-badge)](src/data/download_datasets.py)
[![Tests](https://img.shields.io/badge/Tests-43%20Suites-2563EB?style=for-the-badge&logo=pytest&logoColor=white)](tests)
[![Kaggle T4x2](https://img.shields.io/badge/Kaggle-T4%20%C3%972%20Notebook-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](deploy/kaggle_triage.ipynb)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20Workbench-009688?style=for-the-badge&logo=fastapi&logoColor=white)](src/api/server.py)

<p>
  <a href="#highlights">Highlights</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#results">Results</a> •
  <a href="#config">Config & Ablations</a> •
  <a href="#structure">Structure</a> •
  <a href="#datasets-authors">Authors</a>
</p>

</div>

---

> [!IMPORTANT]
> **Why TRIAGE (`HCAD-RAG`)?** Standard medical bi-encoders such as `S-PubMedBERT` place opposite clinical assertions (*"indicated for"* vs. *"contraindicated in"*) nearly on top of each other in dense vector space, while unpruned knowledge graphs flood prompts with high-degree hubs and irrelevant triples. **TRIAGE** decouples every query and candidate into **Entity–Relation–Modifier** channels (`[E; R; M]`), enforces clinical polarity/exclusion constraints, fuses global BM25 + dense + PrimeKG hyperedges + $n$-ary facts, and gates evidence through an adaptive Heaviside + JEV Decision Gate inside a strict **350-word / 5-item** budget.

---

<a id="highlights"></a>

## 📊 At a Glance

<table>
  <tr>
    <td align="center" width="25%">
      <h3>🏆 82.80 / 100</h3>
      <sub><b>Granite-3.3-8B Overall Score</b><br/>+15.87 vs Closed-Book · +7.57 vs Dense<br/>(73.33% decisive win rate vs Dense)</sub>
    </td>
    <td align="center" width="25%">
      <h3>🛡️ 0.0% Polarity Error</h3>
      <sub><b>Clinical Polarity (n = 140)</b><br/>100% pair accuracy · 0.99 MRR<br/>(vs 19%–25% error in Dense/BM25/MedCPT)</sub>
    </td>
    <td align="center" width="25%">
      <h3>🎯 1.000 Recall@5</h3>
      <sub><b>Cross-Generator Test Set (n = 30)</b><br/>Held across Llama-3.1, Gemma-2,<br/>Mistral-7B & Granite-3.3 (dev: 0.9833)</sub>
    </td>
    <td align="center" width="25%">
      <h3>⚡ 100% Local 4-Bit</h3>
      <sub><b>Zero Cloud LLM API Keys</b><br/>Ollama q4_K_M generators + judges<br/>(1.05 s mean retrieval · Kaggle T4×2 ready)</sub>
    </td>
  </tr>
</table>

---

<a id="architecture"></a>

## 🧭 Architecture Flow

Every arm (`closed_book`, `bm25`, `dense`, `hybrid`, `reranker`, `graphrag`, `hcad`, and component ablations) shares the identical generator (`LLM_TEMPERATURE = 0.0`), synthesis prompt (`synthesis_instructions`), and **350-word / 5-item** budget — isolating *evidence selection* as the sole independent variable.

```mermaid
flowchart TD
    Q["Clinical Query (+ MCQ Options on Multi-Option Vignettes)"]
    Q --> S1A["SciSpacy NER + SapBERT Linking (cos >= 0.65)"]
    Q --> S1B["Rule Relation/Negation Extractor + PrimeKG Verb Mapping"]
    Q --> S2A["S-PubMedBERT Dense Search + Prose Fallback"]
    Q --> S2B["Global BM25 Corpus Search (top-15 sparse)"]
    S1A --> S2C["PrimeKG Hyperedges (soft 1/(1+ln(1+deg))) + N-ary Facts"]

    S2A --> POOL["Unified Candidate Pool (<= 80, clinical_text prioritized)"]
    S2B --> POOL
    S2C --> POOL

    POOL --> S3["[E; R; M] Soft Gram-Schmidt (eta=0.70) + Presence Masking"]
    S1B --> S3
    S3 --> SCORE["Hybrid Phi + MedCPT Cross-Encoder Rerank + Clinical Polarity Guard"]

    SCORE --> GATE1{"Two-Gate Heaviside Filter (Phi >= 0.10 and min(tau_sat, mu + k*sigma))"}
    GATE1 -- "Empty and No Anchor" --> ABSTAIN["Parametric Mode (NO_CONTEXT_SYSTEM_PROMPT)"]
    GATE1 -- "Survivors or Anchors" --> ANCHOR["+ Dense and Vignette Prose Anchors (<= 3 on >40w vignettes)"]

    ANCHOR --> JEV["JEV Decision Gate (rel >= 0.52, <= 3/rel, <= 5 items, hyperedge grouping)"]
    JEV --> BUDGET["350-Word Budget Packing (Sentence Clip >= 25w)"]
    BUDGET --> GEN["Local 4-Bit Ollama Generator (0..3) -> Cited Clinical Answer"]
```

<details>
<summary><b>🔬 Deep Dive: Walk Through All 5 Pipeline Stages (Click to Expand)</b></summary>

1. **Stage 1 — Query Understanding & Option-Aware MCQ Retrieval** ([ner_extractor.py](src/core/ner_extractor.py), [entity_linker.py](src/core/entity_linker.py), [relation_extractor.py](src/core/relation_extractor.py), [prompt_builder.py](src/core/prompt_builder.py))
   - Biomedical NER combines SciSpacy (`en_ner_bc5cdr_md` + `en_ner_jnlpba_md`) with domain regex rules; SapBERT FAISS maps entities onto PrimeKG nodes (`ENTITY_LINK_THRESHOLD = 0.65`).
   - Query relations (`TREATS`, `CONTRAINDICATED`, `TARGETS`, `BIOMARKER_FOR`, …) map onto PrimeKG's canonical clinical verb vocabulary (`HCAD_RELATION_VOCAB=1`).
   - `PromptBuilder.build_mcq_retrieval_query()` enriches retrieval queries on multi-option clinical vignettes (`MedQA-USMLE`) with differential option terms while keeping the generator prompt stem untouched and leaving `yes/no/maybe` stems (`PubMedQA`) clean.

2. **Stage 2 — 4-Channel Candidate Pool (`<= 80` candidates)** ([hcad_retriever.py](src/core/hcad_retriever.py), [hypergraph_builder.py](src/core/hypergraph_builder.py), [fact_hypergraph.py](src/core/fact_hypergraph.py))
   - **Dense vector search:** Cosine similarity in ChromaDB (`pritamdeka/S-PubMedBert-MS-MARCO`) across PrimeKG triples, Europe PMC articles, `MedRAG/textbooks`, `StatPearls`, and context-only `PubMedQA` (`pqa_unlabeled`), backed by a `doc_type="clinical_text"` query when KG triples dominate.
   - **Global sparse BM25 (`SPARSE_CANDIDATES = 15`):** Queries a corpus-wide `BM25Index` (`HCAD_SPARSE_CANDIDATES=15`) so rare terminology and acronyms missed by embeddings enter the pool; sparse `clinical_text` hits sit ahead of KG triples and receive real embedding cosines via `_dense_similarities`.
   - **Bidirectional PrimeKG hyperedges:** Up to `12` triples/entity (`<= 3`/hyperedge), ordered via the `soft` inverse-log-degree weight $\frac{1}{1 + \ln(1 + \text{deg})}$ (`drug_drug` excluded).
   - **N-ary facts:** Shared-tail PrimeKG triples grouped into up to `10` multi-entity facts.

3. **Stage 3 — Decoupling, Cross-Encoder Reranking & Clinical Polarity Alignment** ([semantic_decoupler.py](src/core/semantic_decoupler.py), [polarity_scorer.py](src/core/polarity_scorer.py))
   - Soft modified Gram–Schmidt ($\eta = 0.70$) forms $X_{\text{HCAD}} = [E; R; M]$ with calibrated missing-channel prior (`0.20`) and query-conditioned presence masking (`HCAD_PRESENCE_MASKING=1`).
   - Fuses dense cosine, in-pool normalized BM25 (`LEX_WEIGHT = 0.20`), and top-24 MedCPT cross-encoder scores (`RERANK_WEIGHT = 0.20`) with an OOD cross-encoder abstention guard:
     $$\Phi = w_d \cdot \text{base}(q, c) + (1 - w_d) \cdot \Phi_{\text{struct}}(E, R, M) + \Delta_{\text{pol}}$$
   - Explicit `polarity_adjustments()` applies indication/contraindication alignment ($+0.08 / -0.35$), exclusion checks ($+0.06 / -0.28$), and short-claim negation scoring ($+0.08 / -0.14$), while bypassing Rule 2/Rule 3 short-claim penalties on full-store (`n > 10`) clinical vignettes (`> 40` words) so pertinent negatives never penalize positive textbook passages.

4. **Stage 4 — Two-Gate Filtering, Anchors & 350-Word Assembly** ([statistical_filter.py](src/core/statistical_filter.py), [decision_gate.py](src/core/decision_gate.py))
   - Enforces floor $\Phi \ge 0.10$ and $\min(\tau_{\text{sat}}, \max(0.10, \mu + k\sigma))$; abstains cleanly with `NO_CONTEXT_SYSTEM_PROMPT` if nothing qualifies.
   - Reserves `HCAD_DENSE_ANCHOR_K` (`1` default, `2` Kaggle) dense anchors clearing cosine `0.58`, expanding up to `3` `clinical_text` prose anchors (`>= min(floor, 0.50)`) specifically on long clinical vignettes (`> 40` words).
   - JEV Decision Gate enforces `GATE_MIN_RELEVANCE = 0.52`, `<= 3` items/relation, `<= 5` total items, `(head, relation)` hyperedge grouping (`<= 5` tails/line), and sentence-boundary clipping (`>= 25` words) within `350` words.

5. **Stage 5 — Fair Local Evaluation & Judging** ([base_paper_evaluator.py](src/evaluation/base_paper_evaluator.py), [run_base_paper_benchmark.py](src/evaluation/run_base_paper_benchmark.py))
   - Arm tags (`[Evidence i]` / `[Context i]`) are anonymized to `[Doc i]` before judge scoring; pairwise comparisons run AB + BA; `PubMedQA` uses 4 balanced `[B, A, C, B]` CoT exemplars; checkpoints track exact `hcad_config_id` (`sc=` included).

</details>

---

<a id="quick-start"></a>

## ⚡ Quick Start

### 1. Clone, Install & Configure Local Ollama

```bash
git clone https://github.com/Nirajd071/TRIAGE.git
cd TRIAGE

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
# Install SciSpacy biomedical NER models (--no-deps resolves spacy<3.8 metadata)
pip install --no-deps https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz
pip install --no-deps https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_jnlpba_md-0.5.4.tar.gz

cp .env.example .env
pytest tests -q
```

> [!TIP]
> Everything runs locally with **zero paid LLM API keys**. Pull one generator + judge (`ollama pull llama3.1:8b-instruct-q4_K_M && ollama pull qwen3:14b-q4_K_M`) and pick models purely by index in `.env` (`GENERATOR_MODEL_INDEX=0..3`, `JUDGE_MODEL_INDEX=0..3`).

<details>
<summary><b>🤖 View Generator & Judge 4-Bit Model Registries</b></summary>

**Generators** ([src/generator_models.py](src/generator_models.py))

| `GENERATOR_MODEL_INDEX` | Model | Ollama Tag | Approx. VRAM |
|---:|---|---|---:|
| `0` | **Llama-3.1-8B-Instruct** | `llama3.1:8b-instruct-q4_K_M` | 4.9 GB |
| `1` | **Gemma-2-9B-Instruct** | `gemma2:9b-instruct-q4_K_M` | 5.8 GB |
| `2` | **Mistral-7B-Instruct-v0.3** | `mistral:7b-instruct-v0.3-q4_K_M` | 4.37 GB |
| `3` | **Granite-3.3-8B** | `granite3.3:8b` | 4.9 GB |

**Judges** ([src/judge_models.py](src/judge_models.py))

| `JUDGE_MODEL_INDEX` | Judge | `q4_K_M` Tag | Approx. VRAM |
|---:|---|---|---:|
| `0` | **Qwen3-14B** *(recommended fixed judge)* | `qwen3:14b-q4_K_M` | 9.3 GB |
| `1` | **Gemma 3 12B IT** | `gemma3:12b-it-q4_K_M` | 8.2 GB |
| `2` | **Phi-4 14B** | `phi4:14b-q4_K_M` | 9.1 GB |
| `3` | **Mistral 7B Instruct v0.3** | `mistral:7b-instruct-v0.3-q4_K_M` | 4.37 GB |

</details>

### 2. Prepare Corpus & Run Benchmarks

```bash
# Build PrimeKG + MedHallu + Europe PMC + SapBERT index (or add full MIRAGE clinical corpus)
python src/main.py prepare --rebuild --include-mirage-corpus

# Or append textbooks, StatPearls & unlabeled PubMed abstracts onto an existing store incrementally
python src/main.py prepare --include-textbooks --include-statpearls --include-pubmed-abstracts

# Run single-query 3-system demo (Closed-Book vs Dense vs HCAD-RAG)
python src/main.py demo --query "Can Metformin be given to patients with severe renal failure?"

# Run held-out Base-Paper benchmark (n = 30) across Granite-3.3-8B + component ablations
GENERATOR_MODEL_INDEX=3 JUDGE_MODEL_INDEX=0 python src/main.py base-paper --pool test --samples 30 --ablations --plot
```

<details>
<summary><b>🧪 All CLI Benchmarks, Dev-Pool Calibration, Figures & Workbench API Commands</b></summary>

```bash
# Dev-pool retrieval evaluation & hub-degree expansion ablation (n = 60 frozen dev queries)
python src/main.py retrieval-eval --pool dev --samples 60
python src/main.py hub-eval --pool dev --samples 60
python src/main.py train-tensor --samples 60 --epochs 3

# Paired Clinical Polarity (35 drug pairs / 140 queries)
python src/main.py polarity --mode corpus
python src/main.py polarity --mode store

# External stress & hallucination benchmarks
python src/main.py nevir --n 200
python src/main.py excluir --n 200
python src/main.py mirage --n 30
python src/main.py medhallu --system detector --n 200
python src/main.py medhallu --system hcad --n 200

# Publication tables/figures & cross-generator comparison charts
python src/main.py figures
python -m src.evaluation.compare_generators results_gen0 results_gen1 results_gen2 results_gen3

# Launch FastAPI workbench server or serialize pipeline bundle
python src/main.py serve --host 0.0.0.0 --port 8000
python src/main.py save-pipeline --output-dir models/hcad_pipeline_v1
```

</details>

---

<a id="results"></a>

## 📈 Verified Benchmark Results

### 1. Cross-Generator Held-Out Evaluation (`n = 30`, Fixed Judge `qwen3:14b-q4_K_M`)

Evaluated on [paper_questions_n30_seed42_test.json](src/evaluation/frozen_questions/paper_questions_n30_seed42_test.json) (`0` judge failures, `MAX_EVIDENCE_ITEMS = 5`, `350`-word budget):

| Generator | Closed-Book | BM25 | Dense | Hybrid | MedCPT-Rerank | GraphRAG | **HCAD-RAG** | $\Delta$ vs CB | $\Delta$ vs Dense | $\Delta$ vs GraphRAG | Decisive Win vs Dense | HCAD Recall@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Llama-3.1-8B-Instruct** | 62.10 | 69.33 | 71.97 | 70.10 | 68.43 | 74.67 | **77.00** | `+14.90` | `+5.03` | `+2.33` | `66.67%` | `1.000` |
| **Gemma-2-9B-Instruct** | 67.20 | 75.10 | 77.33 | 75.77 | 75.30 | 77.40 | **81.10** | `+13.90` | `+3.77` | `+3.70` | `63.16%` | `1.000` |
| **Mistral-7B-Instruct-v0.3** | 66.30 | 72.73 | 72.57 | 75.87 | 73.13 | 75.33 | **79.80** | `+13.50` | `+7.23` | `+4.47` | `64.71%` | `1.000` |
| **Granite-3.3-8B** | 66.93 | 74.83 | 75.23 | 76.20 | 75.47 | 78.20 | **82.80** | **`+15.87`** | **`+7.57`** | **`+4.60`** | **`73.33%`** | `1.000` |

<details>
<summary><b>📉 Expand Granite-3.3-8B Rubric Dimensions, Component Ablations & Significance Tests</b></summary>

| System / Ablation Arm | Comprehensiveness | Diversity | Empowerment | Logical | Readability | **Overall Score (95% CI)** |
|---|---:|---:|---:|---:|---:|---:|
| Granite-3.3-8B (Closed-Book) | 64.17 | 53.00 | 59.67 | 77.50 | 80.33 | 66.93 `[60.93, 72.83]` |
| GraphRAG (PrimeKG 2-hop + Dense) | 76.17 | 61.17 | 80.50 | 86.50 | 86.67 | 78.20 `[74.50, 81.50]` |
| **HCAD-RAG (Full)** | **82.83** | **68.83** | **85.00** | **90.33** | 87.00 | **82.80** `[79.70, 85.30]` |
| `w/o Decoupling` (`HCAD_DENSE_WEIGHT=1.0`) | 81.50 | 66.67 | 84.83 | 89.50 | 86.50 | 81.80 `[77.67, 85.07]` |
| `w/o Soft Gram-Schmidt` ($\eta = 0$) | 79.33 | 66.50 | 82.83 | 88.00 | 86.17 | 80.57 `[76.73, 84.03]` |
| `w/o Decision Gate` | 81.83 | 67.17 | 83.50 | 89.67 | 87.17 | 81.87 `[78.63, 84.63]` |
| `w/o Anisotropic Weighting` | 82.67 | 66.67 | 84.33 | **90.67** | **87.33** | 82.33 `[79.87, 84.50]` |

- **Paired significance on Granite-3.3-8B (`n = 30`):** vs. Closed-Book (`+15.87`, Wilcoxon $p < 0.005$); vs. Dense (`+7.57`, Wilcoxon $p < 0.005$, 95% CI `[+2.97, +12.73]`); vs. MedCPT Rerank (`+7.33`, Wilcoxon $p = 0.04$); vs. GraphRAG (`+4.60`, Wilcoxon $p = 0.01$).
- **Retrieval vs. generation latency (`Granite-3.3-8B`, `n = 30`):** `1.05 s` (± `0.37 s`) mean retrieval vs. `0.18 s` (Dense) and `0.44 s` (GraphRAG); generation averages `27.45 s` vs. `25.96 s` (Dense).

</details>

### 2. Clinical Polarity, Dev-Pool Calibration & External Benchmarks

| Benchmark | Sample Size | Key Metric | Baseline Result | **HCAD-RAG Result** | Status / Note |
|---|---:|---|---|---|---|
| **Clinical Polarity** | 70 pairs (140 Qs) | Polarity Error Rate ↓ / MRR ↑ | `19%–25%` err · `0.81–0.90` MRR | **`0.0%` err · `0.99` MRR** (`HCAD-KG`: `1.00`) | McNemar $p \le 1.5 \times 10^{-8}$ |
| **Dev-Pool Retrieval** | 60 dev Qs | Recall@5 ↑ / NDCG@5 ↑ | `0.5167–0.6333` / `0.3432–0.5674` | **`0.9667–0.9833` / `0.8876–0.9343`** | Gate-2 `tau_sat = 0.8068–0.8122` (`GO`) |
| **MedHallu Detector** | 200 samples | Accuracy / F1 ↑ | — | **`75.0%–84.5%`** (Gemma `0.86` F1) | `system_answers` hal. rate `0.49` on Granite |
| **ExcluIR** | 200 queries | Exclusion Accuracy ↑ | `0.545` (BM25) · `0.655` (Dense) | **`0.635`** | McNemar $p = 0.033$ vs. BM25/Hybrid |
| **NevIR** | 200 pairs (400 Qs) | Pair Accuracy ↑ | `0.025` (BM25) · `0.125` (Dense) | **`0.140`** | Non-biomedical general negation stress test |
| **MIRAGE (`MedQA` + `PubMedQA`)** | 60 items (30+30) | Overall MCQ Accuracy ↑ | `0.400–0.550` (CB) · `0.417–0.500` (Dense) | **`0.483–0.567`** *(pre-corpus upgrade)* | StatPearls + Global BM25 + Vignette Guard now live on `main` |

<details>
<summary><b>🩺 Worked Polarity Separation Trace (S-PubMedBERT: Metformin Contraindication vs. Indication)</b></summary>

Query: *"In which condition is metformin contraindicated?"* ($w_d = 0.60$)

| Candidate | $E$ sim | $R$ sim | $M$ sim | $\Phi_{\text{struct}}$ | Dense cos | $\Delta_{\text{pol}}$ | **Fused $\Phi$** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Contraindication (Gold):** *"Metformin is contraindicated in severe renal impairment due to lactic acidosis risk."* | 0.9222 | **0.8459** | **0.0125** | **0.7021** | 0.9477 | `+0.0800` | **0.9294** |
| **Indication (Opposite):** *"Metformin is indicated as first-line therapy for type 2 diabetes mellitus."* | 0.9479 | 0.5303 | -0.1183 | 0.5258 | 0.9341 | `-0.3500` | **0.4208** |

Dense cosine separates the opposite statements by only **`+0.0136`** (`0.9477` vs. `0.9341`), whereas `R/M` channel decoupling (`+0.3156` on $R$) plus clinical polarity scoring expands the margin to **`+0.5086`**.

</details>

---

<a id="config"></a>

## ⚙️ Configuration & Ablation Knobs

All knobs live centrally in [src/config.py](src/config.py) and are stamped into every checkpoint's `hcad_config_id` (`sc=` sparse count included) so mixed configurations never blend metrics.

<details>
<summary><b>🎛️ View All 17 Environment Toggles & Defaults</b></summary>

| Environment Variable | Default (`config.py`) | Effect / Ablation Arm |
|---|---|---|
| `HCAD_DENSE_WEIGHT` | `0.5` (`0.60` Kaggle) | Dense/lexical weight $w_d$ (`1.0` = `w/o Decoupling`; `0` = structure-only) |
| `HCAD_ORTHO_STRENGTH` | `0.70` | Soft Gram–Schmidt factor $\eta$ (`0.0` = `w/o Soft Gram-Schmidt`) |
| `HCAD_DECISION_GATE` | `1` | Enable JEV Decision Gate (`0` = `w/o Decision Gate`) |
| `HCAD_ANISO_CHANNEL_WEIGHTING` | `1` | Non-uniform `[E, R, M]` weights `0.3 / 0.5 / 0.2` (`0` = `w/o Aniso`) |
| `HCAD_ANISO_DIM_WEIGHTING` | `0` | Legacy 256-dim topology block weighting ablation |
| `HCAD_PRESENCE_MASKING` | `1` | Query-conditioned channel presence masking ($\omega_k$) |
| `HCAD_RELATION_VOCAB` | `1` | Canonical PrimeKG verb phrase mapping |
| `HCAD_EXPANSION_RULE` | `soft` | Hyperedge neighbor order: `soft` (inverse-log-degree), `desc`, or `asc_cap` |
| `HCAD_TAU_SAT` | `None` | Gate-2 saturation ceiling calibrated via `retrieval-eval --pool dev` |
| `HCAD_DENSE_ANCHOR_K` | `1` (`2` Kaggle) | Top-$K$ dense anchors preserved (`<= 3` prose anchors on `>40w` vignettes) |
| `HCAD_DENSE_ANCHOR_MIN` | `0.58` | Cosine floor for dense anchors |
| `HCAD_GATE_MIN_SCORE` | `0.52` | Decision Gate relevance floor (`GATE_MIN_RELEVANCE`) |
| `HCAD_LEX_WEIGHT` | `0.20` | Normalized in-pool BM25 lexical blend weight |
| `HCAD_RERANK_WEIGHT` | `0.20` | MedCPT cross-encoder blend weight (`HCAD_RERANK=0` disables) |
| `HCAD_SPARSE_CANDIDATES` | `15` | Global BM25 hits injected per query (`0` disables) |
| `HCAD_POLARITY_SCORING` | `1` | Clinical polarity, exclusion & short-claim negation conflict scoring |
| `HCAD_GROUP_FACTS` | `1` | Group shared `(head, relation)` triples into one line (`<= 5` tails) |

</details>

---

## ☁️ Kaggle T4 × 2 Deployment

Run end-to-end zero-API-key reproduction via [deploy/kaggle_triage.ipynb](deploy/kaggle_triage.ipynb):
- **Single-setting control:** Edit only `GENERATOR_MODEL_INDEX` and `JUDGE_MODEL_INDEX` in Cell 0 — all frozen question sets, `q4_K_M` weights, `q8_0` KV-cache, and `100% GPU` residency checks enforce reproducibility automatically.
- **Incremental corpus & checkpoint resume:** Cell 4b restores `triage_artifacts.tar.gz` and merges matching checkpoints across attached Kaggle datasets; Cell 6 checks ChromaDB for missing clinical corpora (`textbooks`, `statpearls`, `pubmed`) and appends only what is missing without rebuilding PrimeKG or PMC.

---

<a id="structure"></a>

## 📁 Project Structure

<details>
<summary><b>🗂️ Expand Full Repository Tree (`TRIAGE/`)</b></summary>

```text
TRIAGE/
├── .env.example                          # Environment template (local Ollama + optional knobs)
├── requirements.txt                      # Pinned Python dependencies
├── pytest.ini                            # Pytest configuration
├── README.md                             # Project documentation
├── deploy/
│   ├── Dockerfile                        # Container image definition
│   ├── akash-deploy.yaml                 # Akash deployment manifest
│   ├── kaggle_triage.ipynb               # End-to-end Kaggle T4x2 reproduction notebook
│   └── start.sh                          # Container startup script (pulls Ollama models + serves)
├── src/
│   ├── config.py                         # Central paths, hyperparameters, toggles & arm labels
│   ├── generator_models.py               # Generator index registry (0..3 -> 4-bit Ollama tags)
│   ├── judge_models.py                   # Judge index registry (0..3 -> quantized Ollama tags)
│   ├── main.py                           # CLI entry point (prepare, base-paper, mirage, polarity, …)
│   ├── wandb_tracking.py                 # Optional Weights & Biases experiment logger
│   ├── api/
│   │   └── server.py                     # FastAPI workbench HTTP API (`python src/main.py serve`)
│   ├── data/
│   │   ├── download_datasets.py          # PrimeKG, MedHallu, MedRAG/textbooks, StatPearls & pqa_unlabeled
│   │   ├── download_pmc.py               # NCBI Europe PMC open-access clinical fetcher
│   │   ├── build_knowledge_graph.py      # PrimeKG MultiDiGraph construction
│   │   ├── build_vector_store.py         # ChromaDB ingestion with collision-free source prefixes
│   │   └── triple_text.py                # Canonical PrimeKG relation directional text rendering
│   ├── core/
│   │   ├── ner_extractor.py              # SciSpacy + regex biomedical NER
│   │   ├── entity_linker.py              # SapBERT FAISS cosine entity linking
│   │   ├── relation_extractor.py         # Rule-based clinical relation & negation extraction
│   │   ├── semantic_decoupler.py         # E/R/M channel decoupling + soft Gram-Schmidt (η=0.70)
│   │   ├── decoupler_cache.py            # Config-versioned embedding cache for low-latency eval
│   │   ├── anisotropic_transformer.py    # Graph-topology & channel-weight scoring
│   │   ├── hypergraph_builder.py         # Bidirectional PrimeKG hyperedge expansion
│   │   ├── fact_hypergraph.py            # Shared-tail n-ary clinical fact hypergraph
│   │   ├── polarity_scorer.py            # Clinical polarity, exclusion & short-claim negation scoring
│   │   ├── statistical_filter.py         # Two-gate adaptive Heaviside threshold & tau_sat cap
│   │   ├── decision_gate.py              # JEV gate, hyperedge grouping & 350-word clipping
│   │   ├── prompt_builder.py             # Standardized synthesis, MCQ option-query & balanced CoT prompts
│   │   ├── hcad_retriever.py             # Integrated 5-stage HCAD-RAG pipeline
│   │   ├── llm_client.py                 # Local Ollama unified client (JSON mode + timeout guard)
│   │   ├── dynamic_tensor.py             # Opt-in query-adaptive channel tensor
│   │   ├── entropy_gate.py               # Opt-in entropy-based abstention gate
│   │   ├── weight_learner.py             # Dev-pool statistical threshold trainer
│   │   ├── tensor_trainer.py             # Listwise ranking trainer for dynamic_tensor
│   │   ├── pipeline_stages.py            # Per-stage retrieval wall-clock latency instrumentation
│   │   ├── pipeline_saver.py             # Pipeline checkpoint bundle exporter
│   │   └── model_serializer.py           # Joblib bundle serialization utilities
│   ├── baselines/
│   │   ├── baseline_llm.py               # Zero-retrieval / closed-book generator baseline
│   │   ├── sparse_retrievers.py          # Corpus BM25 index & Hybrid RRF baseline
│   │   ├── vanilla_vector_rag.py         # Dense S-PubMedBERT top-5 baseline
│   │   ├── cross_encoder_rag.py          # MedCPT cross-encoder reranking baseline
│   │   └── graph_rag.py                  # PrimeKG 2-hop + Dense GraphRAG baseline
│   └── evaluation/
│       ├── run_base_paper_benchmark.py   # Multi-arm, multi-judge checkpointed benchmark runner
│       ├── base_paper_evaluator.py       # Rubric scoring & AB/BA pairwise judge evaluator
│       ├── compare_generators.py         # Cross-generator tables & multi-panel comparison charts
│       ├── dev_pool_retrieval.py         # Paired dev-pool Recall@5 / NDCG@5 & tau_sat calibration
│       ├── ablation_benchmark.py         # Component ablation & matrix runners
│       ├── external_benchmarks.py        # NevIR, ExcluIR & MIRAGE (MedQA + PubMedQA)
│       ├── hallucination_evaluator.py    # MedHallu detector & grounded answer evaluation
│       ├── polarity_benchmark.py         # Controlled & full-store clinical polarity benchmark
│       ├── generate_figures.py           # Table + figure generation with JSON consistency checks
│       ├── plots.py                      # Publication figure rendering
│       ├── metrics.py                    # NDCG@K, Recall@K & citation precision
│       ├── stats.py                      # Bootstrap CIs, Wilcoxon, paired t, McNemar, Cohen/Fleiss kappa
│       └── frozen_questions/             # Canonical held-out test (n=30) & dev (n=60) pools
├── tests/                                # 43 unit & integration test modules (`pytest tests -q`)
└── results/                              # Benchmark checkpoints, figures & tables
```

</details>

---

<a id="datasets-authors"></a>

## 📚 Datasets & Authors

<details>
<summary><b>🗄️ View Indexed Corpora, Evaluation Datasets & Literature References</b></summary>

| Dataset | Source | Role |
|---|---|---|
| [PrimeKG](https://doi.org/10.7910/DVN/IXA7BM) | Harvard Dataverse | Precision medicine knowledge graph (129K+ nodes, 4M+ edges across clinical relations) |
| [MedHallu](https://huggingface.co/datasets/UTAustin-AIHealth/MedHallu) | HuggingFace | Medical hallucination detection (`pqa_labeled`, `n = 200` evaluated) |
| Europe PMC Open Access | NCBI / Europe PMC | Curated open-access clinical literature articles |
| [MedRAG Textbooks](https://huggingface.co/datasets/MedRAG/textbooks) | HuggingFace | ~126K USMLE medical textbook chunks (`source="textbooks"`) |
| [StatPearls (MedRAG)](https://huggingface.co/datasets/pankajrajdeo/statpearls) | HuggingFace | ~328K clinical reference chunks (`source="statpearls"`; fallback `MilyaShams/MedRAG_statpearls`) |
| [PubMedQA `pqa_unlabeled`](https://huggingface.co/datasets/qiaojin/PubMedQA) | HuggingFace | Context-only unlabeled PubMed abstracts (zero questions or labels indexed) |
| [MedQA-USMLE](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) & [PubMedQA `pqa_labeled`](https://huggingface.co/datasets/qiaojin/PubMedQA) | HuggingFace | MIRAGE biomedical MCQ accuracy benchmark |
| NevIR & ExcluIR | HuggingFace | Out-of-domain negation & explicit-exclusion retrieval benchmarks |

**References**
- **Hyper-RAG:** *Combating LLM Hallucinations using Hypergraph-Driven Retrieval-Augmented Generation* ([arXiv:2504.08758](https://arxiv.org/abs/2504.08758))
- **SIRG:** *Structured Information Retrieval Gating* ([arXiv:2601.03052](https://arxiv.org/abs/2601.03052))
- **PrimeKG:** Chandak et al., *Building a knowledge graph to enable precision medicine*, Scientific Data (2023)
- **SapBERT:** Liu et al., *Self-Alignment Pretraining for Biomedical Entity Representations*, NAACL (2021)
- **MedCPT:** Jin et al., *MedCPT: Contrastive Pre-trained Transformers with large-scale PubMed search logs*, Bioinformatics (2023)

</details>

**Authors** — Department of Artificial Intelligence and Data Science, KPR Institute of Engineering and Technology, Coimbatore, Tamil Nadu, India:
- **Ajhesh Basnet** (`ajheshbasnet@gmail.com`) · **Niraj Kumar Das** (`nirajkd.official@gmail.com`) · **Eklakh Dewan** (`eklakhdewan78@gmail.com`) · **Rahul Vyas** (`rahulvyas11021998@gmail.com`)

> [!CAUTION]
> **Clinical Disclaimer:** Research and academic use only. TRIAGE / HCAD-RAG must **not** be used for medical diagnosis, clinical decision-making, or patient treatment.
