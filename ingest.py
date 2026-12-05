from pathlib import Path

from qdrant_client.models import Distance, PointStruct, VectorParams

from rag import COLLECTION, client, embed


def chunk(text: str, max_chars: int = 400) -> list[str]:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > max_chars:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


records = []
for f in sorted(Path("docs").glob("*.md")):
    for i, c in enumerate(chunk(f.read_text(encoding="utf-8"))):
        records.append({"doc": f.stem, "chunk": i, "text": c})

vectors = embed([r["text"] for r in records])

if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)
client.create_collection(
    COLLECTION,
    vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
)
client.upsert(
    COLLECTION,
    points=[PointStruct(id=i, vector=v, payload=r) for i, (v, r) in enumerate(zip(vectors, records))],
)
print(f"Indexed {len(records)} chunks from docs/")