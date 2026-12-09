"""
Download and prepare all datasets for the HCAD-RAG pipeline.

Datasets :
  1. PrimeKG  - Biomedical knowledge graph (Harvard Dataverse, ~3 GB CSV).
  2. MedHallu - Medical hallucination benchmark with labeled & artificial splits.

Usage:
    python -m src.data.download_datasets          # download everything
    python -m src.data.download_datasets --only primekg
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

import requests
from tqdm import tqdm

from src.config import (
    MEDHALLU_CONFIG_ARTIFICIAL,
    MEDHALLU_CONFIG_LABELED,
    MEDHALLU_DATASET_ID,
    PRIMEKG_FILENAME,
    PRIMEKG_URL,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)

logger = logging.getLogger(__name__)

# Constants
_CHUNK_SIZE = 8192  # bytes per streaming chunk

# PrimeKG

def download_primekg(force: bool = False) -> Path:
    """Download the PrimeKG knowledge-graph CSV from Harvard Dataverse.

    The file is large (~3 GB), so we stream it with a ``tqdm`` progress bar.
    If the file already exists and *force* is ``False`` the download is skipped.

    Args:
        force: Re-download even if the file already exists.

    Returns:
        Path to the downloaded CSV.

    Raises:
        requests.HTTPError: If the download request fails.
        OSError: If writing to disk fails.
    """
    dest = RAW_DATA_DIR / "primekg" / PRIMEKG_FILENAME
    alt_dest = RAW_DATA_DIR / PRIMEKG_FILENAME

    if (dest.exists() or alt_dest.exists()) and not force:
        target = dest if dest.exists() else alt_dest
        logger.info("PrimeKG already downloaded at %s - skipping.", target)
        return target

    logger.info("Downloading PrimeKG from %s …", PRIMEKG_URL)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # retries with backoff and atomic rename - a
    # truncated download previously left a corrupt kg.csv silently in place.
    import os as _os
    session = requests.Session()
    retries = requests.adapters.Retry(total=3, backoff_factor=2.0,
                                     status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retries))
    tmp_dest = dest.with_suffix(".part")
    try:
        response = session.get(PRIMEKG_URL, stream=True, timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.error("Failed to start PrimeKG download: %s", exc)
        raise

    total_size = int(response.headers.get("content-length", 0))

    try:
        with (
            open(tmp_dest, "wb") as fout,
            tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc="PrimeKG",
            ) as pbar,
        ):
            for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                fout.write(chunk)
                pbar.update(len(chunk))
    except OSError as exc:
        logger.error("Error writing PrimeKG to %s: %s", tmp_dest, exc)
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise

    if tmp_dest.exists():
        expected = int(response.headers.get("content-length", 0))
        actual = tmp_dest.stat().st_size
        if expected and actual != expected:
            tmp_dest.unlink()
            raise IOError(
                f"PrimeKG download incomplete: {actual} bytes of {expected} - "
                "size validation failed "
            )
        _os.replace(tmp_dest, dest)  # atomic publish

    logger.info("PrimeKG saved to %s (%.2f MB).", dest, dest.stat().st_size / 1e6)
    return dest

# MedHallu

def download_medhallu(force: bool = False) -> Path:
    """Load MedHallu from HuggingFace (labeled + artificial) and save as JSON.

    Saves each config/split pair as a separate JSON file under
    ``RAW_DATA_DIR / 'medhallu/'``.

    Args:
        force: Re-download even if files already exist.

    Returns:
        Path to the ``medhallu/`` directory.

    Raises:
        ImportError: If the ``datasets`` library is not installed.
        Exception: On HuggingFace Hub download errors.
    """
    out_dir = RAW_DATA_DIR / "medhallu"

    # Quick existence check: if both labeled and artificial dirs have content
    labeled_dir = out_dir / MEDHALLU_CONFIG_LABELED
    artificial_dir = out_dir / MEDHALLU_CONFIG_ARTIFICIAL
    if (
        not force
        and labeled_dir.exists()
        and artificial_dir.exists()
        and any(labeled_dir.iterdir())
        and any(artificial_dir.iterdir())
    ):
        logger.info("MedHallu already downloaded at %s - skipping.", out_dir)
        return out_dir

    logger.info(
        "Loading MedHallu dataset from HuggingFace (%s) …", MEDHALLU_DATASET_ID
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
    except ImportError as exc:
        logger.error(
            "The 'datasets' library is required to download MedHallu. "
            "Install it with: pip install datasets"
        )
        raise ImportError(
            "Missing dependency: pip install datasets"
        ) from exc

    for config_name in [MEDHALLU_CONFIG_LABELED, MEDHALLU_CONFIG_ARTIFICIAL]:
        config_dir = out_dir / config_name
        config_dir.mkdir(parents=True, exist_ok=True)

        try:
            ds = load_dataset(
                MEDHALLU_DATASET_ID,
                config_name,
            )
        except Exception as exc:
            logger.error(
                "Failed to load MedHallu config '%s': %s", config_name, exc
            )
            raise

        for split_name in ds:
            records = [dict(row) for row in ds[split_name]]
            file_path = config_dir / f"{split_name}.json"
            with open(file_path, "w", encoding="utf-8") as fout:
                json.dump(records, fout, indent=2, ensure_ascii=False)
            logger.info(
                "MedHallu %s/%s: %d samples → %s",
                config_name,
                split_name,
                len(records),
                file_path,
            )

    return out_dir


STATPEARLS_DATASET_CANDIDATES = (
    "pankajrajdeo/statpearls",
    "MilyaShams/MedRAG_statpearls",
)
PUBMED_UNLABELED_DATASET = "qiaojin/PubMedQA"


def _write_hf_jsonl(
    out_path: Path,
    dataset_ids: Sequence[str],
    format_row: Callable[[int, dict], Optional[dict]],
    label: str,
    config_name: Optional[str] = None,
    split: str = "train",
    force: bool = False,
    max_rows: Optional[int] = None,
) -> Path:
    """Stream rows from the first available HF dataset into a JSONL chunk file."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        logger.info("%s already cached at %s - skipping.", label, out_path)
        return out_path

    from datasets import load_dataset  # type: ignore[import-untyped]

    ds = None
    last_exc: Optional[Exception] = None
    for ds_id in dataset_ids:
        try:
            logger.info(
                "Downloading %s (%s%s split=%s)...",
                label,
                ds_id,
                f" config={config_name}" if config_name else "",
                split,
            )
            ds = (
                load_dataset(ds_id, config_name, split=split)
                if config_name
                else load_dataset(ds_id, split=split)
            )
            break
        except Exception as exc:
            last_exc = exc
            logger.warning("%s candidate '%s' failed (%s); trying next.", label, ds_id, exc)
    if ds is None:
        raise RuntimeError(f"Failed to download {label} from {list(dataset_ids)}: {last_exc}") from last_exc

    total = len(ds) if max_rows is None else min(len(ds), max_rows)
    tmp_path = out_path.with_suffix(".jsonl.part")
    written = 0
    with open(tmp_path, "w", encoding="utf-8") as fout:
        for idx in range(total):
            rec = format_row(idx, ds[idx])
            if not rec or len(str(rec.get("text") or "").strip()) < 20:
                continue
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    tmp_path.replace(out_path)
    logger.info("%s saved: %d chunks -> %s", label, written, out_path)
    return out_path


def download_textbooks(force: bool = False, max_rows: Optional[int] = None) -> Path:
    """Download pre-chunked USMLE textbooks (``MedRAG/textbooks``) for MIRAGE retrieval."""
    def _fmt(idx: int, row: dict) -> Optional[dict]:
        text = (row.get("contents") or row.get("content") or "").strip()
        if len(text) < 20:
            return None
        title = str(row.get("title") or "textbook").strip()
        return {
            "doc_id": f"tb_{title}_{row.get('id', idx)}",
            "chunk_id": idx,
            "title": title,
            "source": "textbooks",
            "text": text,
        }

    return _write_hf_jsonl(
        PROCESSED_DATA_DIR / "textbook_chunks.jsonl",
        ("MedRAG/textbooks",),
        _fmt,
        label="MedRAG textbooks",
        force=force,
        max_rows=max_rows,
    )


def download_statpearls(force: bool = False, max_rows: Optional[int] = None) -> Path:
    """Download MedRAG StatPearls clinical reference chunks for MIRAGE/MedQA."""
    if max_rows is None:
        env_max = os.environ.get("STATPEARLS_MAX_ROWS", "").strip()
        max_rows = int(env_max) if env_max.isdigit() and int(env_max) > 0 else None

    def _fmt(idx: int, row: dict) -> Optional[dict]:
        text = (row.get("contents") or row.get("content") or row.get("text") or "").strip()
        if len(text) < 20:
            return None
        title = str(row.get("title") or "statpearls").strip()
        raw_id = str(row.get("id", idx)).replace("\\", "_")
        return {
            "doc_id": f"sp_{raw_id}",
            "chunk_id": idx,
            "title": title,
            "source": "statpearls",
            "text": text,
        }

    return _write_hf_jsonl(
        PROCESSED_DATA_DIR / "statpearls_chunks.jsonl",
        STATPEARLS_DATASET_CANDIDATES,
        _fmt,
        label="StatPearls clinical chunks",
        force=force,
        max_rows=max_rows,
    )


def download_pubmed_unlabeled(force: bool = False, max_rows: Optional[int] = None) -> Path:
    """Download context-only abstracts from PubMedQA ``pqa_unlabeled`` (zero benchmark overlap/labels)."""
    if max_rows is None:
        env_max = os.environ.get("PUBMED_UNLABELED_MAX_ROWS", "").strip()
        max_rows = int(env_max) if env_max.isdigit() and int(env_max) > 0 else None

    def _fmt(idx: int, row: dict) -> Optional[dict]:
        ctx_obj = row.get("context") or {}
        contexts = ctx_obj.get("contexts") if isinstance(ctx_obj, dict) else []
        text = " ".join(str(c).strip() for c in (contexts or []) if str(c).strip())
        if len(text) < 20:
            return None
        pubid = row.get("pubid", idx)
        return {
            "doc_id": f"pqa_u_{pubid}",
            "chunk_id": idx,
            "title": f"PubMed {pubid}",
            "source": "pubmed",
            "text": text,
        }

    return _write_hf_jsonl(
        PROCESSED_DATA_DIR / "pubmed_unlabeled_chunks.jsonl",
        (PUBMED_UNLABELED_DATASET,),
        _fmt,
        label="PubMed unlabeled abstracts",
        config_name="pqa_unlabeled",
        force=force,
        max_rows=max_rows,
    )


# Orchestrator

def download_all(
    force: bool = False,
    only: Optional[str] = None,
    include_textbooks: bool = False,
    include_statpearls: bool = False,
    include_pubmed_unlabeled: bool = False,
) -> dict[str, Path]:
    """Download all (or a specific) dataset."""
    from src.data.download_pmc import download_pmc as _download_pmc
    downloaders = {
        "primekg": download_primekg,
        "medhallu": download_medhallu,
        "pmc": _download_pmc,
    }
    only_key = only.lower() if only else None
    if include_textbooks or only_key == "textbooks":
        downloaders["textbooks"] = download_textbooks
    if include_statpearls or only_key == "statpearls":
        downloaders["statpearls"] = download_statpearls
    if include_pubmed_unlabeled or only_key in ("pubmed", "pubmed_unlabeled"):
        downloaders["pubmed_unlabeled"] = download_pubmed_unlabeled

    if only is not None:
        key = "pubmed_unlabeled" if only_key == "pubmed" else only_key
        if key not in downloaders:
            raise ValueError(
                f"Unknown dataset '{only}'. Choose from {list(downloaders)}."
            )
        downloaders = {key: downloaders[key]}

    results: dict[str, Path] = {}
    for name, fn in downloaders.items():
        logger.info("=" * 60)
        logger.info("Downloading: %s", name)
        logger.info("=" * 60)
        try:
            results[name] = fn(force=force)
        except Exception:
            logger.exception("Failed to download %s - continuing.", name)

    return results

# CLI entry-point

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Download datasets for HCAD-RAG."
    )
    parser.add_argument(
        "--only",
        choices=["primekg", "medhallu", "pmc", "textbooks", "statpearls", "pubmed_unlabeled"],
        default=None,
        help="Download only the specified dataset.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist.",
    )
    parser.add_argument(
        "--include-textbooks",
        action="store_true",
        help="Also download MedRAG/textbooks (~126k USMLE textbook chunks).",
    )
    parser.add_argument(
        "--include-statpearls",
        action="store_true",
        help="Also download StatPearls clinical reference chunks (~328k chunks).",
    )
    parser.add_argument(
        "--include-pubmed-abstracts",
        action="store_true",
        help="Also download context-only PubMed abstracts (pqa_unlabeled, zero labels).",
    )
    parser.add_argument(
        "--include-mirage-corpus",
        action="store_true",
        help="Enable textbooks + StatPearls + unlabeled PubMed abstracts together.",
    )
    args = parser.parse_args()

    inc_tb = args.include_textbooks or args.include_mirage_corpus
    inc_sp = args.include_statpearls or args.include_mirage_corpus
    inc_pm = args.include_pubmed_abstracts or args.include_mirage_corpus
    paths = download_all(
        force=args.force,
        only=args.only,
        include_textbooks=inc_tb,
        include_statpearls=inc_sp,
        include_pubmed_unlabeled=inc_pm,
    )
    for dataset_name, path in paths.items():
        print(f"  {dataset_name}: {path}")
