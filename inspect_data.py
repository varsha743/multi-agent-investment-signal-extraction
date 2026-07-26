"""
Run this from inside your project folder, in a terminal, while your
data is already ingested (i.e. after you've clicked "Ingest Data" at
least once).
"""
from collections import Counter

from vectorstore.store import VectorStore

store = VectorStore()
total = store.doc_count
print(f"Total indexed chunks: {total}\n")

col = store._client.get_or_create_collection("financial_docs")
results = col.get(limit=total, include=["metadatas"])
metas = results["metadatas"]

companies = Counter(m.get("company", "unknown") for m in metas)
doc_types = Counter(m.get("doc_type", "unknown") for m in metas)
sources = Counter(m.get("source", "unknown") for m in metas)

print("=== Companies (top 30) ===")
for company, count in companies.most_common(30):
    print(f"{company}: {count} chunks")

print(f"\nTotal distinct companies: {len(companies)}")

print("\n=== Document types ===")
for dtype, count in doc_types.most_common():
    print(f"{dtype}: {count} chunks")

print("\n=== Sources ===")
for source, count in sources.most_common():
    print(f"{source}: {count} chunks")