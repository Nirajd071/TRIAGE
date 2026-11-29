"""Generator-model registry: pick the benchmark generator by index.

Mirrors ``src/judge_models.py`` so switching small open-weight generators for
the Base-Paper multi-generator / single-judge evaluation only changes
``GENERATOR_MODEL_INDEX`` (or ``LLM_MODEL`` / ``GENERATOR_OLLAMA_MODEL``):

    GENERATOR_MODEL_INDEX=1 JUDGE_MODEL_INDEX=0 python src/main.py base-paper ...

Generators (4 distinct cross-vendor 7B-9B families, zero overlap with Qwen3 judge):
    0 = Llama-3.1-8B-Instruct     (Meta,       ~4.9  GB)
    1 = Gemma-2-9B-Instruct       (Google,     ~5.8  GB)
    2 = Mistral-7B-Instruct-v0.3  (Mistral AI, ~4.37 GB)
    3 = Granite-3.3-8B            (IBM,        ~4.9  GB)

Kept dependency-free so the Kaggle notebook kernel can import it directly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

DEFAULT_GENERATOR_TAG = "llama3.1:8b-instruct-q4_K_M"


@dataclass(frozen=True)
class GeneratorModel:
    name: str
    short_name: str
    ollama_tag: str
    size_gb: float
    aliases: Tuple[str, ...] = ()
    note: str = ""


GENERATOR_MODELS: List[GeneratorModel] = [
    GeneratorModel(  # 0
        name="Llama-3.1-8B-Instruct",
        short_name="Llama-3.1-8B",
        ollama_tag="llama3.1:8b-instruct-q4_K_M",
        size_gb=4.9,
        aliases=("llama3.1:8b",),
        note="Meta; anchor 8B generator",
    ),
    GeneratorModel(  # 1
        name="Gemma-2-9B-Instruct",
        short_name="Gemma-2-9B",
        ollama_tag="gemma2:9b-instruct-q4_K_M",
        size_gb=5.8,
        aliases=("gemma2:9b",),
        note="Google; pure-text 9B instruction model",
    ),
    GeneratorModel(  # 2
        name="Mistral-7B-Instruct-v0.3",
        short_name="Mistral-7B-v0.3",
        ollama_tag="mistral:7b-instruct-v0.3-q4_K_M",
        size_gb=4.37,
        aliases=("mistral:7b-instruct",),
        note="Mistral AI; compact 7B (verified crash-free on Kaggle T4)",
    ),
    GeneratorModel(  # 3
        name="Granite-3.3-8B",
        short_name="Granite-3.3-8B",
        ollama_tag="granite3.3:8b",
        size_gb=4.9,
        aliases=("granite3.3:8b-instruct",),
        note="IBM; 8B enterprise/instruction reasoning model",
    ),
]


def get_generator_model(index: int) -> GeneratorModel:
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError(f"GENERATOR_MODEL_INDEX must be an integer, got {index!r}")
    if not 0 <= index < len(GENERATOR_MODELS):
        raise ValueError(
            f"GENERATOR_MODEL_INDEX={index} is out of range. Valid indices:\n"
            + format_generator_menu()
        )
    return GENERATOR_MODELS[index]


def resolve_generator_tag(index: int) -> str:
    """Exact Ollama tag for generator registry entry ``index``."""
    return get_generator_model(index).ollama_tag


def parse_generator_index(raw) -> int:
    """Parse GENERATOR_MODEL_INDEX (int or numeric string)."""
    if isinstance(raw, bool):
        raise ValueError("GENERATOR_MODEL_INDEX cannot be a bool; use 0-3.")
    if isinstance(raw, int):
        get_generator_model(raw)
        return raw
    s = str(raw).strip()
    try:
        idx = int(s)
    except ValueError:
        raise ValueError(
            f"GENERATOR_MODEL_INDEX must be an integer 0-{len(GENERATOR_MODELS) - 1}, "
            f"got {raw!r}. Options:\n" + format_generator_menu()
        ) from None
    get_generator_model(idx)
    return idx


def resolve_generator_ollama_model() -> str:
    """Resolve the active generator Ollama tag from env or default.

    Priority: ``GENERATOR_OLLAMA_MODEL`` > ``GENERATOR_MODEL_INDEX`` > ``LLM_MODEL`` > default.
    """
    explicit = (os.getenv("GENERATOR_OLLAMA_MODEL") or "").strip()
    if explicit:
        return explicit
    idx_raw = (os.getenv("GENERATOR_MODEL_INDEX") or "").strip()
    if idx_raw:
        return resolve_generator_tag(parse_generator_index(idx_raw))
    legacy = (os.getenv("LLM_MODEL") or "").strip()
    if legacy:
        return legacy
    return DEFAULT_GENERATOR_TAG


def find_generator_model(tag: Optional[str] = None) -> Optional[GeneratorModel]:
    """Match an Ollama tag (or alias) to a registered GeneratorModel."""
    target = (tag or resolve_generator_ollama_model()).strip()
    for gm in GENERATOR_MODELS:
        if target == gm.ollama_tag or target in gm.aliases:
            return gm
    return None


def generator_aliases(tag: str) -> Tuple[str, ...]:
    gm = find_generator_model(tag)
    return gm.aliases if gm is not None else ()


def baseline_labels(tag: Optional[str] = None) -> Tuple[str, str]:
    """Return ``(BASELINE_LABEL, BASELINE_SHORT_LABEL)`` for *tag*."""
    target = (tag or resolve_generator_ollama_model()).strip()
    gm = find_generator_model(target)
    if gm is not None:
        return (
            f"{gm.name} (Zero-Retrieval / Closed-Book)",
            f"{gm.short_name} (Closed-Book)",
        )
    short = target.split(":")[0]
    return (
        f"{target} (Zero-Retrieval / Closed-Book)",
        f"{short} (Closed-Book)",
    )


def format_generator_menu() -> str:
    lines = []
    for i, m in enumerate(GENERATOR_MODELS):
        lines.append(
            f"  {i}: {m.ollama_tag:36s} {m.size_gb:4.2f} GB  ({m.name}; {m.note})"
        )
    return "\n".join(lines)
