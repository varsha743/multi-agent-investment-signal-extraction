from __future__ import annotations

import logging
from typing import Optional

from datasets import load_dataset
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

logger = logging.getLogger(__name__)


def _normalize_earnings(row: dict) -> Optional[dict]:
    """Convert a lamini/earnings-calls-qa row to the common schema."""
    question = (row.get("question") or "").strip()
    answer = (row.get("answer") or "").strip()
    if not answer:
        return None
    text = f"Q: {question}\nA: {answer}" if question else answer
    return {
        "text": text,
        "company": row.get("ticker", "unknown"),
        "date": row.get("date", "unknown"),
        "doc_type": "earnings_call",
        "source": "lamini/earnings-calls-qa",
    }


def _normalize_sec_ipo(row: dict) -> Optional[dict]:
    """Convert a gtfintechlab/ipo-text row to the common schema."""
    text = (row.get("text") or "").strip()
    if not text or len(text) < 50:
        return None
    company = str(row.get("company_name") or row.get("registrant") or "unknown")
    date = str(row.get("filing_date") or row.get("date_filed") or "unknown")
    section = row.get("section_type") or row.get("section") or ""
    return {
        "text": text,
        "company": company,
        "date": date,
        "doc_type": f"sec_filing_{section}".rstrip("_"),
        "source": "gtfintechlab/ipo-text",
    }


def load_earnings_data(max_rows: int | None = None) -> list[dict]:
    max_rows = max_rows or config.MAX_DOCS_PER_DATASET
    logger.info("Loading earnings-calls-qa dataset (max %d rows)…", max_rows)
    ds = load_dataset(config.EARNINGS_DATASET, split=f"train[:{max_rows}]")
    docs = []
    for row in ds:
        norm = _normalize_earnings(row)
        if norm:
            docs.append(norm)
    logger.info("Loaded %d earnings-call documents.", len(docs))
    return docs


def load_edgar_data(max_rows: int | None = None) -> list[dict]:
    max_rows = max_rows or config.MAX_DOCS_PER_DATASET
    logger.info("Loading SEC filings dataset (max %d rows)…", max_rows)
    ds = load_dataset(config.EDGAR_DATASET, split=f"train[:{max_rows}]")
    docs = []
    for row in ds:
        norm = _normalize_sec_ipo(row)
        if norm:
            docs.append(norm)
    logger.info("Loaded %d SEC filing documents.", len(docs))
    return docs


def chunk_documents(docs: list[dict]) -> tuple[list[str], list[dict]]:
    """Split documents into chunks, returning (texts, metadatas) lists."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    texts: list[str] = []
    metadatas: list[dict] = []
    for doc in docs:
        chunks = splitter.split_text(doc["text"])
        meta = {k: v for k, v in doc.items() if k != "text"}
        for chunk in chunks:
            texts.append(chunk)
            metadatas.append(meta.copy())
    return texts, metadatas


def load_and_ingest(
    store,
    max_per_dataset: int | None = None,
    progress_callback=None,
):
    """Load both datasets, chunk, and ingest into the vector store."""
    if progress_callback:
        progress_callback("Loading earnings call dataset…")
    try:
        earnings = load_earnings_data(max_per_dataset)
    except Exception as e:
        logger.error("Failed to load earnings data: %s", e)
        earnings = []

    if progress_callback:
        progress_callback("Loading SEC EDGAR dataset…")
    try:
        edgar = load_edgar_data(max_per_dataset)
    except Exception as e:
        logger.error("Failed to load EDGAR data: %s", e)
        edgar = []

    all_docs = earnings + edgar
    if not all_docs:
        logger.warning("No documents loaded.")
        return 0

    if progress_callback:
        progress_callback(f"Chunking {len(all_docs)} documents…")
    texts, metadatas = chunk_documents(all_docs)

    if progress_callback:
        progress_callback(f"Ingesting {len(texts)} chunks into vector store…")
    store.add_documents(texts, metadatas)

    logger.info("Ingested %d chunks into vector store.", len(texts))
    return len(texts)
