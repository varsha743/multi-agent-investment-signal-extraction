from __future__ import annotations

import logging
from typing import Optional

import chromadb
from langchain_community.vectorstores import Chroma

import config
from vectorstore.embeddings import get_embeddings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "financial_docs"


class VectorStore:
    def __init__(self, persist_dir: str | None = None):
        self._persist_dir = persist_dir or config.CHROMA_PERSIST_DIR
        self._embedding_fn = get_embeddings()
        self._client = chromadb.PersistentClient(path=self._persist_dir)
        self._langchain_store: Optional[Chroma] = None

    def _get_store(self) -> Chroma:
        if self._langchain_store is None:
            self._langchain_store = Chroma(
                client=self._client,
                collection_name=COLLECTION_NAME,
                embedding_function=self._embedding_fn,
            )
        return self._langchain_store

    @property
    def doc_count(self) -> int:
        try:
            col = self._client.get_or_create_collection(COLLECTION_NAME)
            return col.count()
        except Exception:
            return 0

    def add_documents(self, texts: list[str], metadatas: list[dict]) -> None:
        store = self._get_store()
        batch_size = 500
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_meta = metadatas[i : i + batch_size]
            store.add_texts(texts=batch_texts, metadatas=batch_meta)
        logger.info("Added %d chunks to collection '%s'.", len(texts), COLLECTION_NAME)

    def similarity_search(
        self,
        query: str,
        k: int | None = None,
        filter_dict: dict | None = None,
    ) -> list[dict]:
        """Return top-k results as list of {text, metadata} dicts."""
        k = k or config.TOP_K_PASSAGES
        store = self._get_store()
        kwargs = {"k": k}
        if filter_dict:
            kwargs["filter"] = filter_dict
        results = store.similarity_search_with_relevance_scores(query, **kwargs)
        return [
            {
                "text": doc.page_content,
                "metadata": doc.metadata,
                "score": score,
            }
            for doc, score in results
        ]

    def metadata_search(
        self,
        filter_dict: dict,
        limit: int = 50,
    ) -> list[dict]:
        """Search by metadata filters only, returning matching documents."""
        col = self._client.get_or_create_collection(COLLECTION_NAME)
        results = col.get(where=filter_dict, limit=limit, include=["documents", "metadatas"])
        docs = []
        for text, meta in zip(results["documents"], results["metadatas"]):
            docs.append({"text": text, "metadata": meta})
        return docs
