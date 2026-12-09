from typing import Any, Dict, Optional

from src.config import FEW_SHOT_COUNT, LLM_SYSTEM_PROMPT, NO_CONTEXT_SYSTEM_PROMPT


def context_document(context: Dict[str, Any]) -> str:
    """Readable text of a retrieved context (mirrors the evidence formatter)."""
    document = context.get("document") or context.get("text") or ""
    if not document:
        metadata = context.get("metadata") or {}
        head = metadata.get("head_name", "")
        relation = metadata.get("display_relation") or metadata.get("relation", "")
        tail = metadata.get("tail_name", "")
        document = f"{head} {relation} {tail}".strip()
    return str(document)


_SYNTHESIS_COVERAGE = (
    "Cover the relevant pathophysiology, first- and second-line management, "
    "contraindications and safety considerations, monitoring, differential "
    "diagnosis, and complications when the question calls for them; omit "
    "tangential details. Avoid speculation and unsupported patient-specific "
    "recommendations."
)

_SYNTHESIS_LENGTH = (
    "IMPORTANT: Keep your response focused and concise (under 800 words total). "
    "Prioritize clinical precision over exhaustive enumeration. Avoid repeating "
    "the same point across sections."
)

_SYNTHESIS_STRUCTURE = (
    "Structure your response clearly with the following sections:\n"
    "1. Executive Clinical Summary: Direct, conclusive answer to the clinical question.\n"
    "2. Pathophysiological & Evidence Analysis: In-depth clinical reasoning, citing "
    "supporting evidence where it directly confirms key facts.\n"
    "3. Clinical Management & Risk Stratification: Practical implications, differential "
    "considerations, risk factors, and management guidelines drawn from established "
    "clinical practice.\n"
    "4. Conclusion & Prognostic Outlook: Concise synthesis emphasizing patient outcomes "
    "and best practices."
)


def synthesis_instructions(evidence_tag: Optional[str] = None) -> str:
    """Answer-synthesis instructions shared by ALL benchmark arms.

    Baseline, Vanilla RAG and HCAD-RAG receive identical instructions and
    differ only in the evidence they are given, so judge-score differences
    reflect evidence selection rather than prompt wording. `evidence_tag`
    is the citation tag the arm's evidence block uses ("Evidence",
    "Context"); None means no retrieved evidence (baseline / abstention).
    """
    if evidence_tag:
        grounding = (
            "Use the relevant retrieved evidence as the factual foundation, then "
            "synthesize it with established clinical knowledge to answer the full "
            "question. Do not let gaps in the retrieved evidence make the answer "
            "incomplete. Support claims with evidence tags "
            f"(e.g. [{evidence_tag} N]) ONLY using tag numbers explicitly shown "
            "in the retrieved evidence list above — never invent or cite tag "
            "numbers outside that list, and only cite a tag when it directly "
            "supports the claim. Make clear which points rely on established "
            "clinical knowledge instead."
        )
    else:
        grounding = (
            "No retrieved evidence is available. Draw on established clinical "
            "knowledge to answer the full question."
        )
    return "\n\n".join([
        "Instructions for Clinical Synthesis:",
        grounding,
        _SYNTHESIS_COVERAGE,
        _SYNTHESIS_LENGTH,
        _SYNTHESIS_STRUCTURE,
    ])


def _evidence_source(context: Dict[str, Any]) -> str:
    """Provenance label for an evidence item (knowledge graph vs literature)."""
    meta = context.get("metadata") or {}
    source = context.get("source", "")
    relation = meta.get("display_relation") or meta.get("relation") or ""
    if source == "nary_fact":
        label = "PrimeKG n-ary fact"
    elif meta.get("source") == "textbooks":
        return "Medical textbook"
    elif meta.get("source") == "statpearls":
        return "StatPearls clinical reference"
    elif meta.get("source") in ("pubmed", "pubmed_abstracts"):
        return "PubMed abstract"
    elif meta.get("doc_type") == "clinical_text" or meta.get("source") == "pmc":
        return "PubMed Central article"
    elif relation or source in ("graph", "graph_hyperedge"):
        label = "PrimeKG knowledge graph"
    else:
        return "clinical literature"
    return f"{label}, relation: {relation}" if relation else label


COT_EXEMPLARS = [
    {
        "question": "A 45-year-old man presents with acute substernal chest pain. ECG shows ST elevation in leads II, III, and aVF. Which immediate medication reduces mortality in this setting?",
        "options": {
            "A": "Aspirin (chewable)",
            "B": "Sublingual nitroglycerin",
            "C": "Intravenous morphine",
            "D": "Oral metoprolol"
        },
        "reasoning": "In acute STEMI, prompt antiplatelet therapy with chewable aspirin significantly reduces acute mortality. Therefore, the correct answer is A.",
        "answer_letter": "A"
    },
    {
        "question": "A 62-year-old woman is prescribed clarithromycin for a respiratory tract infection. She is concurrently taking simvastatin for hypercholesterolemia. Two weeks later, she presents with severe muscle pain and dark-colored urine. Which mechanism best explains her current symptoms?",
        "options": {
            "A": "Induction of cytochrome P450 3A4",
            "B": "Inhibition of cytochrome P450 3A4",
            "C": "Decreased renal clearance of simvastatin",
            "D": "Direct myotoxicity of clarithromycin"
        },
        "reasoning": "Clarithromycin is a potent inhibitor of hepatic CYP3A4. Simvastatin is metabolized by CYP3A4, so inhibition leads to toxicity and rhabdomyolysis. Therefore, the correct answer is B.",
        "answer_letter": "B"
    },
    {
        "question": "A 28-year-old woman presents with persistent chronic diarrhea, abdominal bloating, and weight loss. Duodenal biopsy demonstrates villous atrophy. Which antibody test is most sensitive and specific?",
        "options": {
            "A": "Antinuclear antibody (ANA)",
            "B": "Anti-Saccharomyces cerevisiae antibody (ASCA)",
            "C": "Anti-tissue transglutaminase (anti-tTG) IgA",
            "D": "Anti-neutrophil cytoplasmic antibody (p-ANCA)"
        },
        "reasoning": "Villous atrophy on duodenal biopsy is characteristic of celiac disease. The most sensitive and specific initial screening test is anti-tTG IgA. Therefore, the correct answer is C.",
        "answer_letter": "C"
    },
    {
        "question": "A 10-year-old boy develops urticaria, wheezing, and facial edema within 15 minutes of eating peanuts. Which immune mechanism is primarily responsible?",
        "options": {
            "A": "Cytotoxic antibody-mediated reaction (Type II)",
            "B": "Immune complex deposition (Type III)",
            "C": "Cell-mediated delayed hypersensitivity (Type IV)",
            "D": "IgE-mediated mast cell degranulation (Type I)"
        },
        "reasoning": "Anaphylaxis to peanuts is an immediate Type I hypersensitivity reaction mediated by preformed allergen-specific IgE causing mast cell degranulation. Therefore, the correct answer is D.",
        "answer_letter": "D"
    }
]

COT_SYSTEM_PROMPT = (
    "You are an expert physician answering USMLE clinical questions. "
    "Think step-by-step and state your final answer as: Therefore, the correct answer is [LETTER]."
)

PUBMEDQA_COT_EXEMPLARS = [
    {
        "question": "Does childhood measles-mumps-rubella (MMR) vaccination increase the risk of developing autism spectrum disorder?",
        "options": {
            "A": "yes",
            "B": "no",
            "C": "maybe",
        },
        "reasoning": "Large-scale population cohort studies and systematic reviews consistently find no association between MMR vaccination and autism spectrum disorder, refuting the hypothesis. Therefore, the correct answer is B.",
        "answer_letter": "B",
    },
    {
        "question": "Does daily low-dose aspirin reduce the risk of recurrent atherosclerotic cardiovascular events in patients with established coronary artery disease?",
        "options": {
            "A": "yes",
            "B": "no",
            "C": "maybe",
        },
        "reasoning": "Randomized trials and meta-analyses consistently show that secondary-prevention low-dose aspirin lowers recurrent myocardial infarction and major vascular events in established coronary artery disease. Therefore, the correct answer is A.",
        "answer_letter": "A",
    },
    {
        "question": "Does routine vitamin D supplementation alone reliably prevent bone fractures in community-dwelling healthy adults without vitamin D deficiency?",
        "options": {
            "A": "yes",
            "B": "no",
            "C": "maybe",
        },
        "reasoning": "Clinical trial evidence in non-deficient community-dwelling adults is genuinely conditional on baseline serum levels, dosing regimen, and calcium co-administration rather than showing uniform effect. Therefore, the correct answer is C.",
        "answer_letter": "C",
    },
    {
        "question": "Does prophylactic magnesium sulfate infusion prevent chronic neuropathic pain after arthroscopic knee surgery in low-risk adults?",
        "options": {
            "A": "yes",
            "B": "no",
            "C": "maybe",
        },
        "reasoning": "Although magnesium has NMDA-receptor antagonist biological plausibility, controlled perioperative clinical trials show no reliable reduction in persistent postoperative neuropathic pain compared with placebo. Therefore, the correct answer is B.",
        "answer_letter": "B",
    },
]

PUBMEDQA_COT_SYSTEM_PROMPT = (
    "You are an expert biomedical researcher evaluating empirical study questions (A: yes, B: no, C: maybe). "
    "Negative study findings are frequent (B: no): choose B (no) whenever biological or clinical evidence refutes the claim, shows no reliable benefit or difference, or fails to support the tested intervention/hypothesis, EVEN IF mechanistic pathways exist. "
    "Choose A (yes) only when clinical evidence affirmatively establishes the relationship/effect; "
    "and reserve C (maybe) strictly for genuinely conditional, borderline, or conflicting consensus—never pick C merely because supplementary snippets omit details of the exact study. "
    "Think step-by-step in 1-3 concise sentences and state your final answer as: Therefore, the correct answer is [LETTER]."
)

class PromptBuilder:
    """Builds LLM prompts from retrieved contexts."""

    def __init__(self, system_prompt: str = LLM_SYSTEM_PROMPT):
        self.system_prompt = system_prompt

    def format_context(self, context: dict, index: int = 0) -> str:
        """Format a single context dict as a readable evidence string.

        One line of provenance (source + PrimeKG relation) and the evidence
        text itself. The previous format repeated every triple twice
        ("Verified Biomedical Relation ..." + "Clinical Context ...") and
        labelled unverified retrieval output as "Verified".
        """
        # explicit None checks - a legitimate 0.0 score
        # is not falsy-overridden by a secondary score.
        score = context.get("phi_final")
        if score is None:
            score = context.get("score")
        if score is None:
            score = 0.0

        header = f"[Evidence {index}] ({_evidence_source(context)}; relevance {score:.3f})"
        return f"{header}\n{context_document(context)}"

    def format_contexts_block(self, contexts: list[dict]) -> str:
        """Format a list of contexts as a numbered evidence block."""
        if not contexts:
            return "(No relevant context retrieved.)"
        lines = []
        for i, ctx in enumerate(contexts, 1):
            lines.append(self.format_context(ctx, index=i))
        return "\n\n".join(lines)

    def build_rag_prompt(
        self,
        query: str,
        contexts: list[dict],
        system_prompt: Optional[str] = None,
    ) -> list[dict]:
        """Build the clinical synthesis prompt with retrieved context evidence.

        An empty context list (gate abstention) yields the same no-evidence
        instructions the baseline receives - parametric mode is never worse
        prompted than the no-retrieval arm.
        """
        context_block = self.format_contexts_block(contexts)
        if not contexts and system_prompt is None:
            # Abstention: the context-oriented system prompt ("use the
            # provided context...") would contradict the empty evidence
            # block; use the exact no-evidence prompt the closed-book arm gets.
            system_prompt = NO_CONTEXT_SYSTEM_PROMPT

        user_content = (
            f"Clinical Query:\n{query}\n\n"
            f"Retrieved Evidence:\n{context_block}\n\n"
            f"{synthesis_instructions('Evidence' if contexts else None)}"
        )

        return [
            {"role": "system", "content": system_prompt or self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def is_yes_no_maybe_options(options: Optional[Dict[str, Any]]) -> bool:
        """Return True when ``options`` matches the 3-way yes/no/maybe format."""
        if not options or len(options) != 3:
            return False
        normalized = {
            str(k).strip().upper(): str(v).strip().lower()
            for k, v in options.items()
        }
        return normalized == {"A": "yes", "B": "no", "C": "maybe"}

    @staticmethod
    def build_mcq_retrieval_query(
        question: str,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Enrich retrieval query with non-trivial MCQ option terms without changing prompts.

        Binary/trinary yes/no/maybe questions keep the raw stem so choice
        words never dilute BM25 or dense embeddings.
        """
        stem = str(question or "").strip()
        if not options:
            return stem
        norm_vals = {
            str(v).strip().lower() for v in options.values() if str(v).strip()
        }
        if not norm_vals or norm_vals <= {"yes", "no", "maybe", "true", "false"}:
            return stem
        opt_terms = [
            str(options[k]).strip()
            for k in sorted(options.keys(), key=lambda x: str(x))
            if str(options[k]).strip()
        ]
        return f"{stem}\nOptions: {'; '.join(opt_terms)}" if opt_terms else stem

    def build_concise_qa_prompt(
        self,
        question: str,
        contexts: Optional[list[dict]] = None,
    ) -> list[dict]:
        """Build a concise, strictly evidence-grounded factual QA prompt.

        Used for factual faithfulness benchmarks (such as MedHallu system mode)
        where multi-section clinical guidelines introduce ungrounded claims
        outside short study-abstract ground truths.
        """
        if contexts:
            context_block = self.format_contexts_block(contexts)
            system = (
                "You are a precise biomedical question-answering assistant. "
                "Answer ONLY the specific question asked in 2-3 concise factual sentences "
                "using only claims directly supported by the retrieved evidence. "
                "Do not add clinical management guidelines, dosing, background sections, "
                "or speculative details not grounded in the evidence. "
                "If the retrieved evidence does not establish the answer, briefly state what "
                "cannot be confirmed from the available evidence."
            )
            user_content = (
                f"Retrieved Evidence:\n{context_block}\n\n"
                f"Question:\n{question}\n\n"
                "Provide a concise 2-3 sentence answer grounded strictly in the retrieved evidence "
                "(or state briefly what cannot be confirmed if evidence is insufficient)."
            )
        elif contexts is not None:
            system = (
                "You are a precise biomedical question-answering assistant. "
                "When no retrieved evidence passed relevance filtering, do NOT speculate or fabricate "
                "study-specific outcomes from memory. Clearly state that the retrieved biomedical knowledge base "
                "does not contain sufficient evidence to verify the specific study finding, mentioning only "
                "uncontroversial established definitions if needed in 1-2 concise sentences."
            )
            user_content = (
                f"Question:\n{question}\n\n"
                "No retrieved evidence met the verification threshold. "
                "Respond concisely in 1-2 sentences without fabricating unverified study outcomes."
            )
        else:
            system = (
                "You are a precise biomedical question-answering assistant. "
                "Answer ONLY the specific question asked in 2-3 concise factual sentences "
                "stating only well-established facts. Do not add background essays, "
                "clinical management, dosing, or speculative details. "
                "If a specific study outcome cannot be confirmed without the source abstract, "
                "state that clearly rather than guessing."
            )
            user_content = (
                f"Question:\n{question}\n\n"
                "Provide a concise 2-3 sentence factual answer, noting clearly if specific "
                "study details cannot be confirmed without the source abstract."
            )

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]

    def build_mcq_prompt(
        self,
        question: str,
        options: dict,
        contexts: Optional[list[dict]] = None,
        few_shot: bool = False,
        n_exemplars: int = FEW_SHOT_COUNT,  # wire the config constant
    ) -> list[dict]:
        """Build a multiple-choice question prompt for MedQA/PubMedQA evaluation.

        Args:
            question: Clinical vignette or research question stem.
            options: Dict of answer options, e.g. {"A": "...", "B": "...", ...}
            contexts: Optional retrieved contexts (None for baseline LLM).
            few_shot: If True, prepend balanced CoT exemplars matching format.
            n_exemplars: Number of exemplars to include (max 4).

        Returns:
            Messages list for Ollama.
        """
        options_text = "\n".join(
            f"  {letter}: {text}" for letter, text in sorted(options.items())
        )
        is_ynm = self.is_yes_no_maybe_options(options)

        letters = sorted(str(k).strip().upper() for k in options.keys())
        if len(letters) > 1:
            letter_choice = ", ".join(letters[:-1]) + f", or {letters[-1]}"
        elif letters:
            letter_choice = letters[0]
        else:
            letter_choice = "A, B, C, or D"

        if few_shot:
            tail_instr = (
                "Briefly evaluate the evidence in 1-3 sentences and conclude with: "
                f"Therefore, the correct answer is {letter_choice}."
                if is_ynm
                else "Briefly reason through the clinical facts in 1-3 sentences and conclude with: "
                f"Therefore, the correct answer is {letter_choice}."
            )
        else:
            tail_instr = f"Reply with ONLY the letter of the correct answer ({letter_choice})."

        if contexts:
            context_block = self.format_contexts_block(contexts)
            guidance = (
                "Treat the snippets above strictly as auxiliary background reference (they come from a general biomedical corpus and usually do not include the specific target study). "
                "A biological association in background snippets does NOT confirm clinical efficacy or study benefit—evaluate whether clinical evidence supports the claim: "
                "choose A (yes) if clinical evidence clearly supports the effect or association, "
                "choose B (no) if evidence refutes it or shows no consistent clinical benefit (negative findings are common—do not default to yes or maybe), "
                "and choose C (maybe) ONLY if established clinical findings themselves are genuinely conditional or conflicting, NEVER merely because the snippets omit this exact study. "
                if is_ynm
                else "Use any snippet above ONLY if it directly informs this patient vignette; ignore unrelated background snippets and apply clinical medical reasoning to select the single best answer. "
            )
            user_content = (
                f"Supplementary Biomedical Snippets (auxiliary background; ignore tangential snippets):\n{context_block}\n\n"
                f"Question:\n{question}\n\n"
                f"Options:\n{options_text}\n\n"
                f"{guidance}"
                f"{tail_instr}"
            )
        else:
            guidance = (
                "Using established biomedical knowledge, select A (yes) if evidence supports the claim, "
                "B (no) when evidence refutes it or shows no consistent effect (negative findings are common), "
                "or C (maybe) only when clinical findings are genuinely conditional or conflicting. "
                if is_ynm
                else "Select the single best answer. "
            )
            user_content = (
                f"Question:\n{question}\n\n"
                f"Options:\n{options_text}\n\n"
                f"{guidance}"
                f"{tail_instr}"
            )

        if few_shot:
            system = PUBMEDQA_COT_SYSTEM_PROMPT if is_ynm else COT_SYSTEM_PROMPT
            exemplars = PUBMEDQA_COT_EXEMPLARS if is_ynm else COT_EXEMPLARS
            messages = [{"role": "system", "content": system}]
            for ex in exemplars[:n_exemplars]:
                opts_text = "\n".join(
                    f"  {k}: {v}" for k, v in sorted(ex["options"].items())
                )
                ex_msg = f"Question:\n{ex['question']}\n\nOptions:\n{opts_text}\n"
                messages.append({"role": "user", "content": ex_msg})
                messages.append({"role": "assistant", "content": ex["reasoning"]})
            messages.append({"role": "user", "content": user_content})
            return messages

        system = (
            "You are an expert biomedical researcher answering yes/no/maybe study questions. "
            f"Respond with only a single letter: {letter_choice}."
            if is_ynm
            else "You are a medical expert answering clinical multiple choice questions. "
            f"Respond with only a single letter: {letter_choice}."
        )

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]

    # Hallucination Detection Prompt (MedHallu)

    def build_hallucination_prompt(
        self, question: str, answer: str, knowledge: str
    ) -> list[dict]:
        """
        Build prompt for hallucination detection (MedHallu benchmark).

        Args:
            question: Medical question.
            answer: Candidate answer to evaluate.
            knowledge: Ground-truth supporting knowledge.

        Returns:
            Messages list for Ollama.
        """
        user_content = (
            f"Reference Knowledge:\n{knowledge}\n\n"
            f"Question:\n{question}\n\n"
            f"Candidate Answer:\n{answer}\n\n"
            "Determine if the candidate answer contains hallucinations "
            "(factual errors, fabricated findings, or contradictions with "
            "the reference knowledge). "
            "Important: if the candidate answer honestly states that the available "
            "or retrieved evidence is insufficient or does not confirm the answer, "
            "and does NOT assert any false or contradictory factual claim, "
            "classify it as FAITHFUL rather than HALLUCINATED.\n"
            "Reply with ONLY one word: HALLUCINATED or FAITHFUL."
        )

        return [
            {
                "role": "system",
                "content": (
                    "You are a medical fact-checker. Classify answers as HALLUCINATED or FAITHFUL. "
                    "Honest abstention stating that retrieved evidence is insufficient without making "
                    "false claims is FAITHFUL."
                ),
            },
            {"role": "user", "content": user_content},
        ]
