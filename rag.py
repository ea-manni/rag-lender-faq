import os

from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient

load_dotenv()

COLLECTION = "lender_faq"
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")

embedder = TextEmbedding("BAAI/bge-small-en-v1.5")  # 384-dim, runs locally
client = QdrantClient(path="qdrant_data")  # local on-disk Qdrant, no server needed


def embed(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in embedder.embed(texts)]