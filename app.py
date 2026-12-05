from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel
import os


from rag import COLLECTION, LLM_MODEL, client, embed

app = FastAPI(title="Kobo Credit FAQ RAG")

llm = OpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

SYSTEM = (
    "You answer questions for Kobo Credit customers. "
    "Use ONLY the provided context. If the answer is not in the context, say \"I don't know.\" "
    "Cite sources in square brackets, like [fees]."
)


class Query(BaseModel):
    question: str
    k: int = 3


@app.post("/query")
def query(q: Query):
    hits = client.query_points(COLLECTION, query=embed([q.question])[0], limit=q.k).points
    context = "\n\n".join(f"[{h.payload['doc']}] {h.payload['text']}" for h in hits)
    resp = llm.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q.question}"},
        ],
    )
    return {
        "answer": resp.choices[0].message.content,
        "sources": [
            {"doc": h.payload["doc"], "score": round(h.score, 3), "text": h.payload["text"]}
            for h in hits
        ],
    }