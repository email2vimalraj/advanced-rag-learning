import json
from pathlib import Path
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "notebooks" / "output"
VECTORS_PATH = OUT_DIR / "vectors.json"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

def load_jsonl(path: Path) -> list[Document]:
    return [Document(**json.loads(line)) for line in path.open()]

def bge_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": BGE_QUERY_INSTRUCTION},
    )

def load_vectors(path: Path = VECTORS_PATH) -> dict:
    return json.loads(path.read_text())
