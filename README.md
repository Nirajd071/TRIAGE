# TRIAGE — HCAD-RAG

**Gated Evidence Selection, Clinical Polarity Alignment, and Context Decoupling for Biomedical RAG**

TRIAGE implements **HCAD-RAG**, a clinical Retrieval-Augmented Generation architecture designed to solve three failure modes of standard medical RAG: **polarity blindness** in biomedical bi-encoders (*"indicated for"* vs. *"contraindicated in"*), **hub and context distraction** from unpruned graphs/passages, and **evidence starvation** on multi-sentence clinical vignettes.

Instead of encoding a clinical statement into one flat embedding, HCAD-RAG decouples each query and candidate into **Entity–Relation–Modifier** channels (`[E; R; M]`) using soft modified Gram–Schmidt ($\eta = 0.70$) with query-conditioned presence masking and canonical PrimeKG verb mapping. It pools dense passages, global sparse BM25 hits, bidirectional PrimeKG hyperedge triples, and shared-tail $n$-ary facts, reranks with MedCPT and clinical polarity/exclusion constraints, and filters evidence through a two-stage adaptive Heaviside gate, narrative/dense anchors, and a calibrated JEV Decision Gate within a strict **350-word evidence budget**.

---

## Architecture & 5-Stage Pipeline

All evaluation arms (`closed_book`, `bm25`, `dense`, `hybrid`, `reranker`, `graphrag`, `hcad`, and component ablations) use the exact same generator model (`LLM_TEMPERATURE = 0.0`), the same synthesis prompt (`synthesis_instructions`), and the same **350-word / 5-item evidence cap**, isolating *evidence selection* as the only independent variable.

### 1. Query Understanding & Option-Aware MCQ Retrieval
- **Biomedical NER** ([ner_extractor.py](src/core/ner_extractor.py)): SciSpacy (`en_ner_bc5cdr_md` + `en_ner_jnlpba_md`) combined with domain regex rules extracts drugs, diseases, genes, and proteins.
- **Entity Linking** ([entity_linker.py](src/core/entity_linker.py)): Exact PrimeKG name matching with `SapBERT` FAISS cosine fallback (`ENTITY_LINK_THRESHOLD = 0.65`).
- **Relation & Modifier Extraction** ([relation_extractor.py](src/core/relation_extractor.py)): Extracts clinical predicates (`TREATS`, `CONTRAINDICATED`, `TARGETS`, `BIOMARKER_FOR`, …) and negation cues, mapped to PrimeKG's canonical verb vocabulary (`HCAD_RELATION_VOCAB=1`).
- **Option-Aware Retrieval Query** (`PromptBuilder.build_mcq_retrieval_query`): Multi-option clinical MCQs (`MedQA-USMLE`) append candidate option terms to the *retrieval query* only (keeping the prompt stem unaltered), while `yes/no/maybe` stems (`PubMedQA`) remain unexpanded so generic choice tokens never dilute search.

### 2. Four-Channel Candidate Pool ($\le 80$ candidates)
- **Dense Vector Channel:** Cosine search over ChromaDB (`pritamdeka/S-PubMedBert-MS-MARCO`) spanning PrimeKG rendered triples, Europe PMC open-access clinical articles, `MedRAG/textbooks`, `StatPearls`, and context-only `PubMedQA` (`pqa_unlabeled`), with a `doc_type="clinical_text"` fallback query when KG triples dominate initial results.
- **Global Sparse BM25 Channel (`SPARSE_CANDIDATES = 15`):** Queries a corpus-wide `BM25Index` (`HCAD_SPARSE_CANDIDATES=15`) over the full vector store so rare disease names, acronyms, and clinical phrases missed by dense embeddings enter the candidate pool. Unseen BM25 hits prioritize `clinical_text` chunks ahead of KG triples and receive true embedding cosine via `_dense_similarities` (never raw BM25 scores).
- **Bidirectional Hyperedge Triples** ([hypergraph_builder.py](src/core/hypergraph_builder.py)): Expands up to `12` triples per linked entity (`<= 3` per relation hyperedge), ordered by the `soft` inverse-log-degree rule $\frac{1}{1 + \ln(1 + \text{deg})}$ so high-degree hub nodes remain reachable without crowding out specific targets (`drug_drug` excluded).
- **N-ary Facts** ([fact_hypergraph.py](src/core/fact_hypergraph.py)): Groups shared-tail PrimeKG triples into up to `10` multi-entity clinical facts.

### 3. Semantic Decoupling, Reranking & Clinical Polarity Alignment
- **Decoupled `[E; R; M]` Representation** ([semantic_decoupler.py](src/core/semantic_decoupler.py)): Soft modified Gram–Schmidt ($\eta = 0.70$) decorrelates Relation and Modifier embeddings from Entity embeddings; missing channels receive a calibrated prior (`0.20`) and query-conditioned presence masking (`HCAD_PRESENCE_MASKING=1`).
- **Hybrid Fusion & MedCPT Rerank** ([hcad_retriever.py](src/core/hcad_retriever.py)):
  $$\Phi = w_d \cdot \text{base}(q, c) + (1 - w_d) \cdot \Phi_{\text{struct}}(E, R, M) + \Delta_{\text{pol}}$$
  where $\text{base}$ blends full-text dense cosine, normalized in-pool BM25 (`LEX_WEIGHT = 0.20`), and MedCPT cross-encoder probabilities (`RERANK_WEIGHT = 0.20`) over the top 24 candidates, guarded by a cross-encoder out-of-domain abstention check.
- **Clinical Polarity & Vignette Negation Guard** ([polarity_scorer.py](src/core/polarity_scorer.py)): Applies explicit clinical polarity alignment ($+0.08$ / $-0.35$ for indication vs. contraindication), exclusion checks ($+0.06$ / $-0.28$), and short-claim clause negation scoring ($+0.08$ / $-0.14$). In full-store retrieval (`n > 10`) on long patient vignettes (`> 40` words), Rule 2/Rule 3 short-claim negation penalties are bypassed so pertinent negatives (*"without fever"*, *"no chest pain"*) never penalize positive clinical passages, while short `NevIR` (`n <= 10`) and `ExcluIR` evaluations stay intact.

### 4. Adaptive Filtering, Anchors & Decision Gate
- **Two-Gate Heaviside Filter** ([statistical_filter.py](src/core/statistical_filter.py)): Enforces absolute floor $\Phi \ge 0.10$ and dynamic cutoff $\min(\tau_{\text{sat}}, \max(0.10, \mu + k\sigma))$. If nothing survives, HCAD **abstains** and uses `NO_CONTEXT_SYSTEM_PROMPT` (identical to Closed-Book).
- **Dense & Narrative Vignette Anchors:** Always admits top-$K$ full-text vector hits (`HCAD_DENSE_ANCHOR_K`, `1` default / `2` on Kaggle) clearing cosine `0.58` without polarity conflict; for unstructured clinical vignettes (`> 40` words), preserves up to `3` `clinical_text` anchors (`>= min(floor, 0.50)`) so KG triples never crowd out textbook/StatPearls guidance.
- **JEV Decision Gate & Evidence Assembly** ([decision_gate.py](src/core/decision_gate.py)): Enforces `GATE_MIN_RELEVANCE = 0.52` (anchors exempt), `<= 3` items per relation type, `<= 5` total items (`MAX_EVIDENCE_ITEMS`), hyperedge grouping (merging shared `(head, relation)` triples into one line, `<= 5` tails), and sentence-boundary clipping within `350` words (`MIN_CLIP_WORDS = 25`).

### 5. Local Quantized Generation & Evaluation Fairness
- **Zero Cloud LLM Keys:** Uses local 4-bit Ollama models exclusively via [generator_models.py](src/generator_models.py) (`0..3`) and [judge_models.py](src/judge_models.py) (`0..3`), with `think=False` and `num_ctx=8192` on reasoning judges.
- **Blind Counterbalanced Judging:** Arm citations (`[Evidence i]` / `[Context i]`) are anonymized to neutral `[Doc i]` before judging; pairwise comparisons run AB + BA (keeping deterministic agreements only); `PubMedQA` prompting uses 4 balanced `[B, A, C, B]` CoT exemplars countering `yes`-acquiescence bias.

```text
Clinical Query (+ Option Terms on Multi-Option MCQs)
      │
      ├──► SciSpacy NER + SapBERT Linking ──► PrimeKG Hyperedges (soft rule) + N-ary Facts
      └──► S-PubMedBERT Dense Search + Global BM25 (top-15) + Prose Backup Query
                                      │
                                      ▼
                     Candidate Pool (<= 80, prose prioritized)
                                      │
                                      ▼
       [E;R;M] Soft GS (η=0.70) + Hybrid Dense/BM25/MedCPT + Clinical Polarity Scoring
                                      │
                                      ▼
         Two-Gate Heaviside Filter (Phi >= 0.10, mu + k*sigma, tau_sat) ──► abstain if empty
                                      │
                                      ▼
       + Dense & Narrative Vignette Anchors (<= 3 clinical_text chunks on >40w vignettes)
                                      │
                                      ▼
       JEV Decision Gate (rel >= 0.52, <= 3/rel, <= 5 items, hyperedge grouping, <= 350 words)
                                      │
                                      ▼
            4-bit Ollama Generator (0..3, temp=0.0) ──► Cited Clinical Response
```

---

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/Nirajd071/TRIAGE.git
cd TRIAGE

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
# Install SciSpacy biomedical NER models (--no-deps avoids spacy<3.8 metadata conflict)
pip install --no-deps https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz
pip install --no-deps https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_jnlpba_md-0.5.4.tar.gz

# Run unit tests
pytest tests -q
```

Copy [`.env.example`](.env.example) to `.env` at the repository root:

```bash
cp .env.example .env
```

All inference and judging run locally via Ollama:
```bash
LLM_PROVIDER=ollama
GENERATOR_MODEL_INDEX=0      # 0=Llama-3.1-8B, 1=Gemma-2-9B, 2=Mistral-7B, 3=Granite-3.3-8B
JUDGE_MODEL_INDEX=0          # 0=Qwen3-14B (or 0,1,2,3 for 4-judge panel)
JUDGE_QUANT=q4_K_M
WANDB_MODE=disabled          # Set WANDB_API_KEY to enable W&B logging
```

### 2. Prepare Knowledge Graph & Clinical Vector Store

```bash
# Base PrimeKG + MedHallu + Europe PMC + SapBERT index
python src/main.py prepare --rebuild

# Full clinical corpus for MIRAGE / MedQA (adds MedRAG/textbooks, StatPearls, and unlabeled PubMed abstracts)
python src/main.py prepare --rebuild --include-mirage-corpus

# Incremental append onto an existing ChromaDB store (skips rebuilding PrimeKG / already-indexed corpora)
python src/main.py prepare --include-textbooks --include-statpearls --include-pubmed-abstracts
```

### 3. CLI Benchmarks & Commands

```bash
# 3-system single-query smoke demo (Closed-Book vs Dense vs HCAD-RAG)
python src/main.py demo --query "Can Metformin be given to patients with severe renal failure?"

# Base-paper benchmark (frozen 30 test questions) + optional 4 component ablations + plots
GENERATOR_MODEL_INDEX=3 JUDGE_MODEL_INDEX=0 python src/main.py base-paper --pool test --samples 30 --plot
python src/main.py base-paper --pool test --samples 30 --ablations --plot

# Dev-pool retrieval calibration & hub-degree expansion ablation (frozen 60 dev questions)
python src/main.py retrieval-eval --pool dev --samples 60
python src/main.py hub-eval --pool dev --samples 60
python src/main.py train-tensor --samples 60 --epochs 3

# Clinical Polarity (35 drug pairs / 140 queries) & External Benchmarks
python src/main.py polarity --mode corpus
python src/main.py polarity --mode store
python src/main.py nevir --n 200
python src/main.py excluir --n 200
python src/main.py mirage --n 30
python src/main.py medhallu --system detector --n 200
python src/main.py medhallu --system hcad --n 200

# Render paper tables & figures or cross-generator comparison charts
python src/main.py figures
python -m src.evaluation.compare_generators results_gen0 results_gen1 results_gen2 results_gen3

# Launch FastAPI workbench server (port 8000) or export pipeline bundle
python src/main.py serve --host 0.0.0.0 --port 8000
python src/main.py save-pipeline --output-dir models/hcad_pipeline_v1
```

---

## Generator & Judge Registries

All models are pulled and executed in 4-bit quantization via Ollama ([src/generator_models.py](src/generator_models.py), [src/judge_models.py](src/judge_models.py)):

| `GENERATOR_MODEL_INDEX` | Generator | Ollama Tag | Approx. VRAM |
|---:|---|---|---:|
| `0` | Llama-3.1-8B-Instruct | `llama3.1:8b-instruct-q4_K_M` | 4.9 GB |
| `1` | Gemma-2-9B-Instruct | `gemma2:9b-instruct-q4_K_M` | 5.8 GB |
| `2` | Mistral-7B-Instruct-v0.3 | `mistral:7b-instruct-v0.3-q4_K_M` | 4.37 GB |
| `3` | Granite-3.3-8B | `granite3.3:8b` | 4.9 GB |

| `JUDGE_MODEL_INDEX` | Judge | `q4_K_M` Tag | Approx. VRAM |
|---:|---|---|---:|
| `0` | Qwen3-14B *(recommended fixed judge)* | `qwen3:14b-q4_K_M` | 9.3 GB |
| `1` | Gemma 3 12B IT | `gemma3:12b-it-q4_K_M` | 8.2 GB |
| `2` | Phi-4 14B | `phi4:14b-q4_K_M` | 9.1 GB |
| `3` | Mistral 7B Instruct v0.3 | `mistral:7b-instruct-v0.3-q4_K_M` | 4.37 GB |

---

## Configuration & Ablation Toggles

Runtime behavior is controlled via [src/config.py](src/config.py) and `.env` (every checkpoint in `results/` records its exact `hcad_config_id` fingerprint):

| Environment Variable | Default (`config.py`) | Purpose / Ablation |
|---|---|---|
| `HCAD_DENSE_WEIGHT` | `0.5` (`0.60` Kaggle) | Weight $w_d$ of dense/lexical base in $\Phi$ (`1.0` = `w/o Decoupling`; `0` = structure-only) |
| `HCAD_ORTHO_STRENGTH` | `0.70` | Soft Gram–Schmidt factor $\eta$ (`0.0` = `w/o Soft Gram-Schmidt`) |
| `HCAD_DECISION_GATE` | `1` | Enable JEV Decision Gate (`0` = `w/o Decision Gate`) |
| `HCAD_ANISO_CHANNEL_WEIGHTING` | `1` | Non-uniform `[E, R, M]` channel weights (`0.3 / 0.5 / 0.2`; `0` = `w/o Aniso`) |
| `HCAD_ANISO_DIM_WEIGHTING` | `0` | Legacy 256-dim topology block weighting ablation (`1` re-enables) |
| `HCAD_PRESENCE_MASKING` | `1` | Query-conditioned channel presence masking ($\omega_k$) |
| `HCAD_RELATION_VOCAB` | `1` | Canonical PrimeKG relation verb phrase mapping |
| `HCAD_EXPANSION_RULE` | `soft` | Hyperedge member order: `soft` (inverse-log-degree), `desc`, or `asc_cap` |
| `HCAD_TAU_SAT` | `None` | Gate-2 saturation ceiling calibrated via `retrieval-eval --pool dev` |
| `HCAD_DENSE_ANCHOR_K` | `1` (`2` Kaggle) | Top-$K$ full-text anchors preserved; clinical vignettes (`>40w`) preserve up to 3 prose anchors |
| `HCAD_DENSE_ANCHOR_MIN` | `0.58` | Minimum cosine similarity for dense anchors |
| `HCAD_GATE_MIN_SCORE` | `0.52` | Decision Gate relevance floor (`GATE_MIN_RELEVANCE`) |
| `HCAD_LEX_WEIGHT` | `0.20` | Normalized in-pool BM25 lexical blend weight |
| `HCAD_RERANK_WEIGHT` | `0.20` | MedCPT cross-encoder blend weight (`HCAD_RERANK=0` disables) |
| `HCAD_SPARSE_CANDIDATES` | `15` | Global BM25 hits injected into HCAD candidate pool (`0` disables) |
| `HCAD_POLARITY_SCORING` | `1` | Clinical polarity, exclusion, and short-claim negation conflict scoring |
| `HCAD_GROUP_FACTS` | `1` | Merge shared `(head, relation)` KG triples into one line (`<= 5` tails) |

---

## Verified Benchmark Results

### 1. Cross-Generator Held-Out Evaluation (`n = 30` frozen test questions)
Evaluated on `paper_questions_n30_seed42_test.json` under fixed single judge `qwen3:14b-q4_K_M` (`0` judge failures, `MAX_EVIDENCE_ITEMS = 5`, `EVIDENCE_WORD_BUDGET = 350`):

| Generator | Closed-Book | BM25 | Dense | Hybrid | MedCPT-Rerank | GraphRAG | **HCAD-RAG** | $\Delta$ vs CB | $\Delta$ vs Dense | $\Delta$ vs GraphRAG | Decisive Win vs Dense | HCAD Recall@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Llama-3.1-8B-Instruct** | 62.10 | 69.33 | 71.97 | 70.10 | 68.43 | 74.67 | **77.00** | `+14.90` | `+5.03` | `+2.33` | `66.67%` | `1.000` |
| **Gemma-2-9B-Instruct** | 67.20 | 75.10 | 77.33 | 75.77 | 75.30 | 77.40 | **81.10** | `+13.90` | `+3.77` | `+3.70` | `63.16%` | `1.000` |
| **Mistral-7B-Instruct-v0.3** | 66.30 | 72.73 | 72.57 | 75.87 | 73.13 | 75.33 | **79.80** | `+13.50` | `+7.23` | `+4.47` | `64.71%` | `1.000` |
| **Granite-3.3-8B** | 66.93 | 74.83 | 75.23 | 76.20 | 75.47 | 78.20 | **82.80** | **`+15.87`** | **`+7.57`** | **`+4.60`** | **`73.33%`** | `1.000` |

*Paired statistical significance on `Granite-3.3-8B` (`n = 30`): HCAD-RAG vs. Closed-Book (`+15.87`, Wilcoxon $p < 0.005$), vs. Dense (`+7.57`, Wilcoxon $p < 0.005$, 95% CI `[+2.97, +12.73]`), vs. MedCPT Rerank (`+7.33`, Wilcoxon $p = 0.04$), and vs. GraphRAG (`+4.60`, Wilcoxon $p = 0.01$).*

### 2. Granite-3.3-8B Rubric Dimensions & Component Ablations (`n = 30`)

| System / Arm | Comprehensiveness | Diversity | Empowerment | Logical | Readability | **Overall Score (95% CI)** |
|---|---:|---:|---:|---:|---:|---:|
| Granite-3.3-8B (Closed-Book) | 64.17 | 53.00 | 59.67 | 77.50 | 80.33 | 66.93 `[60.93, 72.83]` |
| GraphRAG (PrimeKG 2-hop + Dense) | 76.17 | 61.17 | 80.50 | 86.50 | 86.67 | 78.20 `[74.50, 81.50]` |
| **HCAD-RAG (Full)** | **82.83** | **68.83** | **85.00** | **90.33** | 87.00 | **82.80** `[79.70, 85.30]` |
| `w/o Decoupling` (`HCAD_DENSE_WEIGHT=1.0`) | 81.50 | 66.67 | 84.83 | 89.50 | 86.50 | 81.80 `[77.67, 85.07]` |
| `w/o Soft Gram-Schmidt` ($\eta = 0$) | 79.33 | 66.50 | 82.83 | 88.00 | 86.17 | 80.57 `[76.73, 84.03]` |
| `w/o Decision Gate` | 81.83 | 67.17 | 83.50 | 89.67 | 87.17 | 81.87 `[78.63, 84.63]` |
| `w/o Anisotropic Weighting` | 82.67 | 66.67 | 84.33 | **90.67** | **87.33** | 82.33 `[79.87, 84.50]` |

*Mean retrieval latency on `Granite-3.3-8B` (`n = 30`): `1.05 s` (± `0.37 s`) vs. `0.18 s` (Dense) and `0.44 s` (GraphRAG); total per-query generation time (`27.45 s` vs. `25.96 s` Dense).*

### 3. Dev-Pool Retrieval Calibration (`n = 60`), Clinical Polarity (`n = 140`) & External Benchmarks

- **Dev-Pool Retrieval (`retrieval-eval --pool dev`, `n = 60`):**
  - Baseline `Recall@5` improved from `0.5167–0.6333` to **`0.9667–0.9833`** (`GO` across all 4 runs), and `NDCG@5` improved from `0.3432–0.5674` to **`0.8876–0.9343`** (`tau_sat = 0.8068–0.8122`).
- **Paired Clinical Polarity (`n = 70` minimal pairs / `140` queries, $k=5$):**
  - `HCAD-RAG` achieved **`0.0%` polarity error rate** (`0/140`), **`100%` pair accuracy**, and **`0.99` MRR** (`HCAD-KG`: `0.0%` error, `1.00` MRR), outperforming `BM25` (`25%` error, `0.51` pair acc), `Dense` (`23%` error, `0.54` pair acc), `Hybrid` (`25%` error, `0.51` pair acc), `MedCPT-Rerank` (`19%` error, `0.61` pair acc), and `Rel-Prefix` (`22%` error, `0.56` pair acc) with McNemar $p \le 1.5 \times 10^{-8}$.
- **MedHallu (`n = 200`):** Hallucination detector accuracy ranged from **`75.0%`** (Mistral-7B) to **`84.5%`** (Gemma-2-9B, `F1 = 0.86`) and **`77.7%`** (Granite-3.3-8B, `F1 = 0.81`); on Granite-3.3-8B `system_answers`, HCAD hallucination rate dropped to `0.49` (Dense `0.42`).
- **NevIR (`n = 200` pairs / `400` queries) & ExcluIR (`n = 200` queries):** On general-domain `NevIR`, HCAD scored `0.140` pair accuracy (vs. `BM25` `0.025`, `Dense` `0.125`, `MedCPT-Rerank` `0.150`); on `ExcluIR`, HCAD scored `0.635` (vs. `BM25` `0.545`, `Dense` `0.655`, `MedCPT-Rerank` `0.610`, McNemar $p = 0.033$ vs. BM25/Hybrid).
- **MIRAGE (`MedQA-USMLE` + `PubMedQA`, `n = 60`):** Before adding `StatPearls`, unlabeled `PubMed` abstracts, global BM25 candidate injection, option-aware MCQ retrieval, and vignette polarity guards (added after that evaluation sweep), overall accuracy ranged `0.483–0.567` (with Granite-3.3-8B reaching `0.567` overall vs. `0.400` Closed-Book and `0.467` GraphRAG). Re-running `mirage` on Kaggle now activates those corpus & vignette upgrades automatically.

---

## Kaggle Deployment (`deploy/kaggle_triage.ipynb`)

[deploy/kaggle_triage.ipynb](deploy/kaggle_triage.ipynb) is engineered for Kaggle's free **T4 × 2** tier with strict fail-fast guards:
- **Zero manual source edits:** Cell 0 exposes only `GENERATOR_MODEL_INDEX` and `JUDGE_MODEL_INDEX`; all frozen test sets, 4-bit tags, KV-cache quantization (`q8_0`), and single-resident GPU safeguards propagate cleanly into `.env`.
- **Artifact Restore & Auto-Append:** Cell 4b restores `triage_artifacts.tar.gz` (`primekg_graph.gpickle`, `sapbert_node_index.faiss`, `data/vectordb`) and auto-merges matching generator checkpoints across Kaggle datasets; Cell 6 checks ChromaDB for missing clinical corpora (`textbooks`, `statpearls`, `pubmed`) and appends only what is absent without rebuilding PrimeKG or PMC.
- **Process/OOM Safety:** `run_checked` inspects host/GPU memory on failure, enforces `100% GPU` residency for every Ollama model, swaps generator/judge cleanly, and prevents partial silent checkpoint corruption.

---

## Project Structure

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

---

## Datasets

| Dataset | Source | Purpose |
|---|---|---|
| [PrimeKG](https://doi.org/10.7910/DVN/IXA7BM) | Harvard Dataverse | Precision medicine knowledge graph (129K+ nodes, 4M+ edges across filtered clinical relations) |
| [MedHallu](https://huggingface.co/datasets/UTAustin-AIHealth/MedHallu) | HuggingFace | Medical hallucination detection (`pqa_labeled`, `n = 200` evaluated) |
| Europe PMC Open Access | NCBI / Europe PMC | Curated open-access clinical literature articles |
| [MedRAG Textbooks](https://huggingface.co/datasets/MedRAG/textbooks) | HuggingFace | ~126K USMLE medical textbook chunks (`source="textbooks"`) |
| [StatPearls (MedRAG)](https://huggingface.co/datasets/pankajrajdeo/statpearls) | HuggingFace | ~328K clinical reference chunks (`source="statpearls"`, fallback `MilyaShams/MedRAG_statpearls`) |
| [PubMedQA `pqa_unlabeled`](https://huggingface.co/datasets/qiaojin/PubMedQA) | HuggingFace | Context-only unlabeled PubMed abstracts (zero questions or labels indexed) |
| [MedQA-USMLE](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) & [PubMedQA `pqa_labeled`](https://huggingface.co/datasets/qiaojin/PubMedQA) | HuggingFace | MIRAGE biomedical MCQ accuracy evaluation |
| NevIR & ExcluIR | HuggingFace | Out-of-domain negation & explicit-exclusion retrieval stress tests |

---

## Authors

- **Ajhesh Basnet** (`ajheshbasnet@gmail.com`)
- **Niraj Kumar Das** (`nirajkd.official@gmail.com`)
- **Eklakh Dewan** (`eklakhdewan78@gmail.com`)
- **Rahul Vyas** (`rahulvyas11021998@gmail.com`)

Department of Artificial Intelligence and Data Science, KPR Institute of Engineering and Technology, Coimbatore, Tamil Nadu, India.

---

## References

- **Hyper-RAG:** *Combating LLM Hallucinations using Hypergraph-Driven Retrieval-Augmented Generation* ([arXiv:2504.08758](https://arxiv.org/abs/2504.08758))
- **SIRG:** *Structured Information Retrieval Gating* ([arXiv:2601.03052](https://arxiv.org/abs/2601.03052))
- **PrimeKG:** Chandak et al., *Building a knowledge graph to enable precision medicine*, Scientific Data (2023)
- **SapBERT:** Liu et al., *Self-Alignment Pretraining for Biomedical Entity Representations*, NAACL (2021)
- **MedCPT:** Jin et al., *MedCPT: Contrastive Pre-trained Transformers with large-scale PubMed search logs*, Bioinformatics (2023)

---

## License

Research and academic use only. Individual datasets and model weights remain governed by their respective licenses. *(TRIAGE / HCAD-RAG is a research prototype and must not be used for clinical diagnosis or patient treatment decisions.)*
