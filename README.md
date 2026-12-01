# HCAD-RAG
**Gated Evidence Selection and Context Decoupling for Clinical RAG**

A novel Retrieval-Augmented Generation framework that represents clinical semantics through Entity–Relation–Modifier (E/R/M) channels. Relation and modifier embeddings are partially decorrelated from the entity embedding using soft modified Gram–Schmidt orthogonalization (blend factor 0.70); the resulting channels are not guaranteed to be mutually orthogonal. It applies graph-topology anisotropic transformations, adaptive statistical Heaviside filtering, and a calibrated JEV System One decision gate to address context distraction and hallucination risk in medical LLMs.

---
## Mechanism

HCAD-RAG answers a clinical query in five stages. Stages 1–4 select the
evidence; stage 5 is generation. Every arm of the benchmark (closed-book,
BM25, dense, hybrid, HCAD) uses the same generator, the same synthesis
instructions and the same **350-word evidence budget**, so arms differ
only in *which* evidence they hand the generator.

### 1. Query understanding
- **Biomedical NER** (SciSpacy BC5CDR + JNLPBA, plus regex rules) finds drugs,
  diseases, genes and proteins.
- **Entity linking**: SapBERT embeddings + a FAISS cosine index map each
  mention to a PrimeKG node.
- **Relation and modifier extraction** (rule-based) detects the clinical
  predicate (treats, contraindicated, interacts with, …) and modifiers,
  including negation cues ("not recommended", "contraindicated", …).
  Query relations are mapped onto PrimeKG's canonical relation vocabulary
  (`HCAD_RELATION_VOCAB=1`).

### 2. Candidate pool (≤ 80 candidates)
Three channels are pooled:
- **Dense passages**: nearest neighbours of the full query in the Chroma
  vector store (S-PubMedBERT, cosine): PMC clinical text and rendered PrimeKG facts.
- **Hyperedge triples**: bidirectional, relation-typed hyperedges around every
  linked entity in the PrimeKG graph (up to 12 triples per entity, ≤ 3 per
  hyperedge, members ordered by the `soft` inverse-log-degree rule so hub
  nodes do not crowd out specific facts).
- **N-ary facts**: the fact hypergraph groups triples that share a tail into
  multi-entity clinical facts (≤ 10 per query).

### 3. Semantic decoupling and hybrid scoring
- Each statement is represented as a 3×d matrix $X_{\text{HCAD}} = [E; R; M]$
  (entity, relation, modifier) instead of one flat vector. Soft modified
  Gram–Schmidt (blend $\eta = 0.70$) partially decorrelates R and M from E.
  The channels are not guaranteed to be mutually orthogonal. A
  query-independent anchor replaces a degenerate residual, and channels
  absent from a candidate are masked (`HCAD_PRESENCE_MASKING=1`).
- Candidates are ranked by the hybrid score
  $$\Phi = w_d \cdot \cos(q, c) + (1 - w_d) \cdot \Phi_{\text{struct}}, \qquad w_d = 0.5$$
  This fuses the full-text dense match with the presence-masked E/R/M channel score.
  The legacy topology-block weighting $W_A$ (node degree, edge confidence,
  IDF) is an ablation (`HCAD_ANISO_DIM_WEIGHTING=1`). A query-adaptive
  channel-weight adapter can be trained on the dev pool (`train-tensor`,
  `HCAD_TENSOR_MODE=learned`).

### 4. Gated evidence selection
- **Adaptive Heaviside filter (two gates)**: an absolute floor
  $\Phi \ge 0.10$, then a dynamic threshold
  $$\mathcal{M}_{\text{HCAD}}(t_i) = \Theta(\Phi(t_i) - (\mu + k\sigma))$$
  with an optional saturation cap $\tau_{sat}$ calibrated on the dev pool.
  If nothing survives, HCAD **abstains** and answers with exactly the
  closed-book arm's no-evidence prompt.
  - **Dense anchor**: the top-$K$ full-text dense matches (`HCAD_DENSE_ANCHOR_K=1` default, `2` on Kaggle) with cosine ≥ `0.58` are always admitted. Each keeps its Φ position, with slot and word budget reserved. Reason: the E/R/M channels compare short extracted fragments, so long prose passages (lacking entity/relation metadata -> missing-channel prior) were systematically out-ranked by short KG triples. HCAD's evidence is "best dense passage(s) + structure-selected complement", so the comparison against dense RAG isolates what structured selection adds. `HCAD_DENSE_ANCHOR_K=0` restores legacy selection.
- **JEV System One decision gate** (local-calibrated mode):
  - drops candidates below relevance `0.52` (`GATE_MIN_RELEVANCE`, anchors are exempt);
  - allows at most `3` items per relation type, so one relation cannot fill the context;
  - keeps at most `5` items (`MAX_EVIDENCE_ITEMS`) within the `350`-word budget (`EVIDENCE_WORD_BUDGET`).
- **Hyperedge rendering**: KG triples that share `(head, relation)` are emitted as ONE line, e.g. `"Metformin is indicated for: A; B; C."` (≤ 5 tails), instead of repeating head + verb per triple. This fits ~3× more facts into the same word budget (`HCAD_GROUP_FACTS=0` restores one line per triple).
- **Clip, don't drop**: an item that does not fit the remaining word budget is clipped at a sentence boundary (matching the dense arm) when ≥ 25 words remain.

### 5. Generation
A structured prompt lists the evidence as `[Evidence i]` blocks with source and relevance and is sent to a small 4-bit open-weight generator selected via `GENERATOR_MODEL_INDEX` (`0..3`: `Llama-3.1-8B-Instruct`, `Gemma-2-9B-Instruct`, `Mistral-7B-Instruct-v0.3`, `Granite-3.3-8B`). Every arm receives the exact same shared `synthesis_instructions`.

```
Clinical Query
      │
      ▼
Biomedical NER (SciSpacy) ──► SapBERT Entity Linking (PrimeKG)
      │                                │
      ▼                                ▼
Relation & Modifier Extraction   Dense passages + Hyperedge triples + N-ary facts
      │                                │
      ▼                                ▼
Semantic Decoupling [E;R;M]      Candidate Pool (≤ 80)
      └───────────────┬────────────────┘
                      ▼
        Hybrid score Φ = w_d·dense + (1−w_d)·E/R/M (+ MedCPT rerank & polarity scoring)
                      ▼
        Heaviside filter (floor + μ+kσ, τ_sat cap)  ──►  abstain if empty
                      ▼
        + Dense anchor (top-K full-text passage, cos ≥ 0.58)
                      ▼
        JEV Decision Gate (rel ≥ 0.52, ≤3/relation, ≤5 items, 350 words)
                      ▼
        Evidence assembly: hyperedge grouping, 350-word budget, clip-not-drop
                      ▼
        Selected 4-bit Generator (0..3) ──► cited clinical answer
```

### Evaluation fairness (judge side)
- The judge sees each answer's own evidence under neutral `[Doc i]` tags.
  The arm-specific citation tags in the answers (`[Evidence i]` /
  `[Context i]`) are rewritten to `[Doc i]` before scoring, so the judge
  cannot tell which system wrote an answer. Citation precision is still
  computed on the raw answers.
- The closed-book arm and an abstaining HCAD share one no-evidence system
  prompt (`NO_CONTEXT_SYSTEM_PROMPT`).
- Pairwise comparisons run in both orders (AB + BA); a criterion keeps its
  winner only when both orders agree.
- Every evidence block shown to the judge is clipped at a sentence boundary
  within the same 350-word budget.

### Evidence diagnostics
Each checkpoint record stores, per retrieval arm, what was actually handed
to the generator: item count, prose vs KG items, KG facts, words used, and the
rank of the gold source chunk. The results JSON aggregates them in
`evidence_diagnostics` (`gold_in_evidence_rate`, `gold_at_rank1_rate`,
`mean_words`, …). Dev-pool retrieval tuning (`retrieval-eval --pool dev`,
`n = 60`) improved HCAD `Recall@5` from `0.7333` to `0.9833` and `NDCG@5` from
`0.6605` to `0.9610` (`tau_sat = 0.8133`).
---
## Quick Start

### 1. Prerequisites & Environment Setup

```bash
git clone https://github.com/Nirajd071/TRIAGE.git
cd HCAD

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
# Install SciSpacy biomedical NER models
# (--no-deps: their metadata pins spacy<3.8 but they run fine under 3.8)
pip install --no-deps https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz
pip install --no-deps https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_jnlpba_md-0.5.4.tar.gz
```

Use the repository-root `.env` as the single local environment file — all LLMs run locally via Ollama with zero cloud LLM API keys:
- `LLM_PROVIDER="ollama"`, `GENERATOR_MODEL_INDEX=<0..3>` (`src/generator_models.py`), and `JUDGE_MODEL_INDEX=<0..3>` (`src/judge_models.py`). Everything runs locally in 4-bit quantization via Ollama. W&B stays online if `WANDB_API_KEY` is set.
```bash
LLM_PROVIDER="ollama"
GENERATOR_MODEL_INDEX="0"                               # 0=Llama-3.1-8B, 1=Gemma-2-9B, 2=Mistral-7B, 3=Granite-3.3-8B
JUDGE_MODEL_INDEX="0"                                   # 0=Qwen3-14B (or 0,1,2,3 for 4-judge consensus)
WANDB_API_KEY="your_rotated_wandb_api_key"              # Optional, enables experiment tracking
WANDB_PROJECT="hcad-rag"
# WANDB_ENTITY="your_wandb_username_or_team"            # Optional
```
The root `.env` is git-ignored and is loaded centrally by `src.config`; add
settings there rather than creating another environment file. The W&B API key
is loaded automatically for each evaluation, benchmark, hallucination
evaluation, and weight-learning run. Do not put API keys in source code or
commit them. Set `WANDB_MODE="disabled"` (or pass `--no-wandb`) to turn
tracking off.
### 2. Prepare Knowledge Corpus & Indices

```bash
# Build knowledge graph indices and vector database with clinical relations
python src/main.py prepare --rebuild
```
### 3. Run Benchmark (Base Paper Protocol)

Replicate the evaluation protocol from Hyper-RAG ([arXiv:2504.08758](https://arxiv.org/abs/2504.08758)):

```bash
# Base-paper benchmark (frozen 30 test Qs): closed-book generator, BM25, dense, hybrid, HCAD-RAG
GENERATOR_MODEL_INDEX=0 JUDGE_MODEL_INDEX=0 python src/main.py base-paper --samples 30 --plot
# + component ablations (w/o Decoupling, w/o Soft Gram-Schmidt, w/o Decision Gate, w/o Aniso)
python src/main.py base-paper --samples 30 --ablations --plot
# Indication vs contraindication paired-polarity retrieval benchmark (35 drug pairs, 140 queries)
python src/main.py polarity                 # controlled curated corpus, all arms
python src/main.py polarity --mode store    # full retrieval over the built KG / vector store
# External benchmarks: NevIR, ExcluIR, MedHallu, MIRAGE (MedQA + PubMedQA)
python src/main.py nevir --n 200
python src/main.py excluir --n 200
python src/main.py medhallu --system detector --n 200
python src/main.py medhallu --system hcad --n 200
python src/main.py mirage --n 30
# Every table + figure (incl. 5-stage methodology diagram) from the saved JSON,
# with a table-vs-JSON consistency check
python src/main.py figures
```
Arms (one canonical label each, used verbatim in JSON, tables and figures):
**`<Generator> (Zero-Retrieval / Closed-Book)`**, `BM25 RAG (top-5)`,
`Dense RAG (S-PubMedBERT, top-5)`, `Hybrid BM25+Dense RAG (RRF, top-5)`, `HCAD-RAG` (plus optional `reranker`, `graphrag`, and component ablations).
Judges: selected locally via `JUDGE_MODEL_INDEX` (`0` = `qwen3:14b-q4_K_M` recommended fixed single judge; `0,1,2,3` = 4-judge panel), or `JUDGE_ENSEMBLE`.
Every call runs in JSON mode, and a judge failure never becomes a neutral
fallback score.
Outputs:
- **5-Dimension Scoring Assessment** (0–100 scale: Comprehensiveness, Diversity, Empowerment, Logical, Readability)
- **8-Criteria Selection Assessment** (Pairwise Win-Rate with order counterbalancing)
- **Statistics** (`src/evaluation/stats.py`): bootstrap 95% CIs per rubric dimension, paired bootstrap CI of score differences, two-sided Wilcoxon signed-rank, paired t-test, exact McNemar - for the judge consensus and for each judge
- **Inter-judge agreement**: Cohen's kappa per judge pair and Fleiss' kappa (pairwise winners, correctness, rubric band)
- **Latency breakdown** (`results/latency_breakdown.json`): retrieval-only latency (1 cold + N warm runs, mean ± std, per pipeline stage for HCAD-RAG) separated from generation latency (prefill/decode seconds, prompt/generated tokens, tokens/s)
- **Retrieval Quality** (`src/evaluation/metrics.py`): NDCG@5 / Recall@5 over the paper-protocol gold relevance labels — the source chunk that generated each question
- **Citation Precision**: fraction of `[Evidence i]` tags in generated answers that resolve to actually retrieved items
- **MedHallu hallucination evaluation** via `src/evaluation/hallucination_evaluator.py`
- **Evidence diagnostics** (`evidence_diagnostics`): what each arm handed the generator (see *Mechanism*)

Per-question results are checkpointed to `results/base_paper_checkpoint.jsonl`
and all aggregates are recomputed from the checkpoint, so interrupted runs
resume without losing or double-counting samples. Every record is tagged
with its judge panel and an HCAD evidence-config fingerprint
(`hcad_config_id`). A question counts as done, and is aggregated, only for
the same judges and the same HCAD settings, so switching the judge index or
an evidence toggle re-evaluates rather than mixing scores. W&B logs the
aggregate and per-question numeric metrics when `WANDB_API_KEY` is
configured.

### Generator & Judge selection (`src/generator_models.py`, `src/judge_models.py`)

Follows the Hyper-RAG evaluation design (multiple 7B–9B generators evaluated under a single fixed judge `JUDGE_MODEL_INDEX=0`):

| `GENERATOR_MODEL_INDEX` | Generator | Ollama tag | Size |
|---|---|---|---|
| 0 | Llama-3.1-8B-Instruct | `llama3.1:8b-instruct-q4_K_M` | 4.9 GB |
| 1 | Gemma-2-9B-Instruct | `gemma2:9b-instruct-q4_K_M` | 5.8 GB |
| 2 | Mistral-7B-Instruct-v0.3 | `mistral:7b-instruct-v0.3-q4_K_M` | 4.37 GB |
| 3 | Granite-3.3-8B | `granite3.3:8b` | 4.9 GB |

| `JUDGE_MODEL_INDEX` | Judge | `q4_K_M` tag | Size |
|---|---|---|---|
| 0 | Qwen3-14B | `qwen3:14b-q4_K_M` | 9.3 GB |
| 1 | Gemma 3 12B IT | `gemma3:12b-it-q4_K_M` | 8.2 GB |
| 2 | Phi-4 14B | `phi4:14b-q4_K_M` | 9.1 GB |
| 3 | Mistral 7B Instruct v0.3 | `mistral:7b-instruct-v0.3-q4_K_M` | 4.37 GB |

- Compare multiple completed generator runs under the shared judge via:
  ```bash
  python -m src.evaluation.compare_generators results_gen0 results_gen1 results_gen2 results_gen3
  ```
- `JUDGE_MODEL_INDEX=0` selects one judge; `JUDGE_MODEL_INDEX=0,1,2,3` selects the 4-judge cross-vendor consensus panel (with Cohen's/Fleiss' kappa).
- Precedence: `JUDGE_ENSEMBLE` > `JUDGE_MODEL_INDEX` > default panel (indices `0,1,2,3`).
- `JUDGE_QUANT` (default `q4_K_M`) picks the quantization.
- **All LLMs are 4-bit**: every generator (`0..3`) and judge (`0..3`) uses explicit quantized tags rather than implicit large weights.
- Memory: judge calls send `num_ctx=8192`. Reasoning models (`qwen3`) get `think=False`, so chain-of-thought does not consume the token budget or break JSON outputs.
- On Kaggle, Cell 0 exposes **only** `GENERATOR_MODEL_INDEX` and `JUDGE_MODEL_INDEX`. All frozen question caches (`src/evaluation/frozen_questions/`), 4-bit weights, KV-cache `q8_0`, and evidence settings stay identical across runs.

### Error handling
- **Judge preflight** (before any generation): every judge must be pulled
  in ollama and answer a JSON test call. Otherwise the run stops with
  `ollama pull <tag>` or an out-of-memory hint. `JUDGE_SKIP_PREFLIGHT=1`
  skips this check.
- **Broken-judge abort**: per-judge failure counters (stored in the
  manifest as `session_failures`). After 2 questions, a judge failing more than
  `JUDGE_MAX_FAILURE_RATE` (0.5) of its evaluations aborts the run, because its
  verdicts would be missing rather than judgments. Checkpointed questions are kept.
- **Kaggle notebook**:
  - `run_checked` turns a SIGKILL into an explicit out-of-memory error,
    printing `free -h`, `nvidia-smi`, `ollama ps` and the ollama log;
  - pulls are retried;
  - every model is warmed up and must be `100% GPU`, since CPU offload is what
    exhausts host RAM next to the PrimeKG graph;
  - models are swapped one at a time when they do not all fit in VRAM;
  - the cell checks that `src/` resolves exactly the tags the notebook pulled.
Weight learning tunes only `filter_k`, the learned parameter currently consumed by
the retriever. Anisotropic and component-scoring weights remain at their configured
values; retrieval and model architecture are unchanged.
### Retrieval scoring knobs (ablations)
| Variable | Default | Effect |
|----------|---------|--------|
| `HCAD_DENSE_WEIGHT` | `0.5` (`0.60` Kaggle) | Weight of dense full-text match in Φ; `0` = legacy structure-only score |
| `HCAD_ANISO_DIM_WEIGHTING` | `0` | `1` re-enables legacy topology block weighting of embedding dimensions |
| `HCAD_PRESENCE_MASKING` | `1` | Query-conditioned channel-presence masking |
| `HCAD_RELATION_VOCAB` | `1` | PrimeKG relation labels / query relations mapped to canonical verb phrases |
| `HCAD_EXPANSION_RULE` | `soft` | Member order inside relation hyperedges: `desc`, `soft`, `asc_cap` |
| `HCAD_TAU_SAT` | unset | Gate-2 saturation ceiling calibrated by `retrieval-eval --pool dev` (`0.8133` on frozen dev) |
| `HCAD_DENSE_ANCHOR_K` | `1` (`2` Kaggle) | Top-K full-text passages always admitted; `0` = legacy structure-only selection |
| `HCAD_DENSE_ANCHOR_MIN` | `0.58` | Cosine floor a dense anchor must clear |
| `HCAD_RERANK_WEIGHT` | `0.20` | MedCPT cross-encoder blend weight (`HCAD_RERANK=0` disables) |
| `HCAD_POLARITY_SCORING` | `1` | Explicit biomedical polarity / contraindication conflict scoring |
| `HCAD_GROUP_FACTS` | `1` | One evidence line per (head, relation) hyperedge; `0` = one line per triple |
`python src/main.py retrieval-eval --pool dev` reports paired Recall@5/NDCG@5
for the legacy baseline, each added change, and the full configuration.

All benchmark arms receive the same answer-synthesis instructions (`synthesis_instructions` in `src/core/prompt_builder.py`); they differ only in the evidence supplied.

---
## Results

Cross-generator held-out test evaluation (`n = 30` frozen questions, `JUDGE_MODEL_INDEX = 0` = `qwen3:14b-q4_K_M`, `0` judge failures, `tau_sat = 0.8133`, `MAX_EVIDENCE_ITEMS = 5`):

| Generator | Closed-Book | BM25 | Dense | Hybrid | **HCAD-RAG** | $\Delta$ vs CB | $\Delta$ vs Dense | HCAD Recall@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B-Instruct | 62.53 | 69.70 | 72.63 | 68.73 | **73.37** | `+10.84` | `+0.74` | `1.000` |
| Mistral-7B-Instruct-v0.3 | 65.50 | 73.87 | 74.10 | 75.77 | **77.23** | `+11.73` | `+3.13` | `1.000` |
| Gemma-2-9B-Instruct | 68.40 | 73.07 | 76.47 | 76.20 | **78.53** | `+10.13` | `+2.06` | `1.000` |
| **Granite-3.3-8B** | 67.07 | 73.57 | 74.50 | 75.13 | **81.57** | **`+14.50`** | **`+7.07`** | `1.000` |

- **Paired Clinical Polarity (`n = 140` minimal pairs):** `HCAD-RAG` and `HCAD-KG` achieve **`0.0%` polarity error rate** (`MRR = 0.993` / `1.000`) compared to `19.3%–25.0%` error across BM25 (`25.0%`), Dense (`22.9%`), Hybrid (`25.0%`), MedCPT Reranker (`19.3%`), and Relation-Prefix (`22.1%`).
- **Dev-Pool Retrieval (`n = 60`):** `Recall@5` improved `0.7333 → 0.9833` and `NDCG@5` improved `0.6605 → 0.9610` (`GO`).
- **MedHallu Detector (`n = 200`):** `75.0%–84.5%` accuracy across the 4 generators (strongest on `Gemma-2-9B` at `84.5%`, `F1 = 0.857`). In `system_answers` mode (`medhallu --system hcad`), grading now uses the fixed judge (`JUDGE_OLLAMA_MODEL`) rather than generator self-grading.
- Multi-generator comparison figures are saved under `results/figures/multi_generator_dimensions.png` and `results/figures/multi_generator_overall.png`.

### Worked Indicated-vs-Contraindicated Trace (`S-PubMedBERT`)

Query: *"In which condition is metformin contraindicated?"* ($w_d = 0.60$)

| Candidate | $E$ sim | $R$ sim | $M$ sim | $\Phi_{\text{struct}}$ | Dense cos | $\Delta_{\text{pol}}$ | **Fused $\Phi$** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Contraindication (Gold):** *"Metformin is contraindicated in severe renal impairment due to lactic acidosis risk."* | 0.9222 | **0.8459** | **0.0125** | **0.7021** | 0.9477 | `+0.0800` | **0.9294** |
| **Indication (Opposite):** *"Metformin is indicated as first-line therapy for type 2 diabetes mellitus."* | 0.9479 | 0.5303 | -0.1183 | 0.5258 | 0.9341 | `-0.3500` | **0.4208** |

Dense cosine alone separates the two by only `+0.0136`, whereas `R/M` relation decoupling (`+0.3156` on $R$) plus clinical polarity alignment expands the separation margin to **`+0.5086`**.

---
## Limitations

- **Test-set scope:** The 30 held-out test questions ([paper_questions_n30_seed42_test.json](src/evaluation/frozen_questions/paper_questions_n30_seed42_test.json)) are stratified PrimeKG relation queries (`30/30` KG-grounded); MIRAGE USMLE vignette accuracy (`0.45–0.52`) is constrained by the 1,000-article Europe PMC corpus lacking medical textbook coverage.
- **No human clinical validation:** Automated LLM-as-judge (`qwen3:14b-q4_K_M`), MedHallu, and retrieval benchmarks do not substitute for clinician evaluation.
- **Biomedical scope:** Entity linking, PrimeKG relation mapping, and polarity rules are specialized for biomedical QA (`NevIR` general-domain pair accuracy remains `0.130`).
- **Clinical disclaimer:** HCAD-RAG must not be used for diagnosis, treatment decisions, or other clinical purposes.

---
## Project Structure
```
HCAD/
├── requirements.txt                   # Project dependencies
├── README.md                          # Documentation
├── .gitignore                         # Git exclusion rules
├── src/
│   ├── config.py                      # Global configurations, model weights & paths
│   ├── generator_models.py            # Generator registry: index -> exact 4-bit ollama tag
│   ├── judge_models.py                # Judge registry: index + quant -> exact 4-bit ollama tag
│   ├── main.py                        # CLI entry point
│   ├── wandb_tracking.py              # Shared W&B helpers (auto-enabled when configured)
│   ├── api/
│   │   └── server.py                   # FastAPI workbench API (`python src/main.py serve`)
│   ├── data/
│   │   ├── download_datasets.py       # Dataset fetchers (PrimeKG, MedHallu)
│   │   ├── build_knowledge_graph.py   # PrimeKG MultiDiGraph & index construction
│   │   └── build_vector_store.py      # ChromaDB clinical context ingestion
│   ├── core/
│   │   ├── ner_extractor.py           # SciSpacy + Regex Biomedical NER
│   │   ├── entity_linker.py           # SapBERT FAISS cosine entity resolution
│   │   ├── relation_extractor.py      # Rule-based clinical predicate extraction
│   │   ├── semantic_decoupler.py      # Innovation 1: Entity-Relation-Modifier decoupling
│   │   ├── anisotropic_transformer.py # Innovation 2: Graph topology W_A transformation
│   │   ├── hypergraph_builder.py      # Innovation 3: Bidirectional hyperedge expansion
│   │   ├── fact_hypergraph.py         # N-ary clinical fact hypergraph from PrimeKG shared-tail contexts
│   │   ├── statistical_filter.py      # Innovation 4: Adaptive Heaviside cutoff
│   │   ├── decision_gate.py           # JEV gate + evidence assembly (anchors, hyperedge lines, budget)
│   │   ├── dynamic_tensor.py          # (P3, opt-in) trainable anisotropic tensor
│   │   ├── entropy_gate.py            # (P3, opt-in) entropy-based abstention gate
│   │   ├── weight_learner.py          # filter_k weight learning
│   │   ├── prompt_builder.py          # Standardized 4-section clinical prompt builder
│   │   ├── llm_client.py              # Local Ollama LLM interface
│   │   └── hcad_retriever.py          # End-to-end integrated HCAD-RAG pipeline
│   ├── baselines/
│   │   ├── baseline_llm.py            # Parametric LLM baseline (zero-retrieval)
│   │   ├── cross_encoder_rag.py       # MedCPT Cross-Encoder reranking RAG
│   │   ├── graph_rag.py               # PrimeKG 2-hop GraphRAG baseline
│   │   ├── sparse_retrievers.py       # BM25 & RRF hybrid baselines
│   │   └── vanilla_vector_rag.py      # Standard dense Top-K vector baseline
│   └── evaluation/
│       ├── base_paper_evaluator.py    # Scoring & selection rubric evaluator (LLM-as-a-judge)
│       ├── compare_generators.py      # Multi-generator Fig. 3 charts & comparison tables
│       ├── dev_pool_retrieval.py      # Dev-pool retrieval eval & tau_sat calibration
│       ├── external_benchmarks.py     # NevIR, ExcluIR & MIRAGE (MedQA + PubMedQA)
│       ├── frozen_questions/          # Canonical frozen dev (60) & test (30) question sets
│       ├── generate_figures.py        # Table + figure generation with consistency checks
│       ├── hallucination_evaluator.py # MedHallu hallucination evaluation
│       ├── metrics.py                 # NDCG@K, Recall@K, McNemar, citation precision
│       ├── plots.py                   # Benchmark figures rendered from results JSON
│       ├── polarity_benchmark.py      # Paired indication/contraindication benchmark
│       ├── run_base_paper_benchmark.py# Base paper benchmark runner (checkpointed, resume-safe)
│       └── stats.py                   # Bootstrap CIs, Wilcoxon, paired t, McNemar, kappa
└── results/
    ├── figures/                       # Benchmark charts
    └── tables/                        # Summary metrics & logs
```
---
## Datasets

| Dataset | Source | Purpose |
|---------|--------|---------|
| [PrimeKG](https://doi.org/10.7910/DVN/IXA7BM) | Harvard Dataverse | Precision medicine knowledge graph (129K nodes, 4M+ edges) |
| [MedHallu](https://huggingface.co/datasets/UTAustin-AIHealth/MedHallu) | HuggingFace | Medical hallucination detection dataset |
| PMC Open Access | NCBI / PMC | Curated open-access clinical text corpus |

---
## References

- **Hyper-RAG**: *Combating LLM Hallucinations using Hypergraph-Driven Retrieval-Augmented Generation* ([arXiv:2504.08758](https://arxiv.org/abs/2504.08758))
- **SIRG**: *Structured Information Retrieval Gating* ([arXiv:2601.03052](https://arxiv.org/abs/2601.03052))
- **PrimeKG**: Chandak et al., *Building a knowledge graph to enable precision medicine*, Scientific Data (2023)
- **SapBERT**: Liu et al., *Self-Alignment Pretraining for Biomedical Entity Representations*, NAACL (2021)

---
## License

Research and academic use only. Individual components are governed by their respective dataset and model licenses.
