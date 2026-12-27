import json
import re
import chromadb
from pathlib import Path
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.stores import InMemoryStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "notebooks" / "output"
VECTORS_PATH = OUT_DIR / "vectors.json"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

CHROMA_COLLECTION = "tcs_chunks"
CHROMA_PATH = OUT_DIR / "chroma_db"
LIST_FIELDS = ["pages", "headings", "table_refs", "periods"]

MONTH_TO_QUARTER = {"jun": 1, "sep": 2, "dec": 3, "mar": 4}     # quarter-end months, fiscal year Apr-Mar
DATE = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4})", re.I)
QUARTER = re.compile(r"\bQ([1-4])\s*FY\s*'?(\d{4}|\d{2})\b", re.I)
FISCAL_YEAR = re.compile(r"\bFY\s*'?(\d{4}|\d{2})\b", re.I)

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

def to_chroma_metadata(meta: dict) -> dict:
    """Chroma has no None and no empty lists: unknown scope -> 'unknown', empty lists left out."""
    out = {}
    for key, value in meta.items():
        if key == "scope":
            out[key] = value or "unknown"
        elif isinstance(value, list):
            if value:
                out[key] = value
        else:
            out[key] = value

    return out

def from_chroma_metadata(meta: dict) -> dict:
    """Undo to_chroma_metadata, giving back exactly the metadata in chunks.jsonl"""
    out = dict(meta)
    for key in LIST_FIELDS:
        out.setdefault(key, [])
    out["scope"] = None if out.get("scope") == "unknown" else out.get("scope")

    return out

def fy(year: int | str) -> str:
    """Return fiscal year string for a given year, e.g. 2026 -> 'FY26'"""
    year = int(year)
    return f"FY{year % 100:02d}"

def parse_filters(question: str) -> tuple[dict, list[str]]:
    """Return (filters, reasons). Filters only contain what the question states explicitly."""
    filters, reasons, periods = {}, [], set()
    text = question

    for q, y in QUARTER.findall(text):
        periods.add(f"Q{q} {fy(y)}"); reasons.append(f"'Q{q} FY{y}' -> Q{q} {fy(y)}")
    text = QUARTER.sub(" ", text)       # so 'Q2 FY26' doesn't also count as 'FY26'

    for month, day, year in DATE.findall(text):
        quarter = MONTH_TO_QUARTER.get(month[:3].lower())
        if quarter is None:
            continue                    # not a quarter end
        fiscal = int(year) if quarter == 4 else int(year) + 1
        found = {f"Q{quarter} {fy(fiscal)}"} | ({fy(fiscal)} if quarter == 4 else set())
        periods |= found; reasons.append(f"'{month} {day}, {year}' -> {', '.join(sorted(found))}")
    text = DATE.sub(" ", text)

    for y in FISCAL_YEAR.findall(text):
        periods.add(fy(y)); reasons.append(f"'FY{y}' -> {fy(y)} (full year)")

    if periods:
        filters["periods"] = periods
    scopes = [s for s in ("standalone", "consolidated") if re.search(rf"\b{s}\b", question, re.I)]
    if len(scopes) == 1:
        filters["scope"] = scopes[0]; reasons.append(f"'{scopes[0]}' -> scope")
    elif len(scopes) == 2:
        reasons.append(f"both 'standalone' and 'consolidated' found -> no scope filter")
    
    if re.search(r"\bpress release\b", question, re.I):
        filters["report_type"] = "press_release"; reasons.append("'press release' -> report_type")
    elif re.search(r"\baudit(ed|or|ors|or's)?\b", question, re.I):
        filters["report_type"] = "audited_results"; reasons.append("'audit...' -> report_type")

    return filters, reasons

def chroma_where(filters: dict) -> dict | None:
    """Translate parse_filters() output into a Chroma 'where' clause (None = no filter)."""
    def any_of(conditions: list[dict]) -> dict:
        """Return a Chroma 'or' clause for a list of conditions."""
        if len(conditions) == 1:
            return conditions[0]
        return {"$or": conditions}

    conditions = []
    if "report_type" in filters:
        conditions.append({"report_type": filters["report_type"]})
    if "periods" in filters:
        conditions.append(any_of([{"periods": {"$contains": p}} for p in sorted(filters["periods"])]))
    if "scope" in filters:
        conditions.append({"scope": {"$in": [filters["scope"], "unknown"]}})   # unknown scope is always a match

    if not conditions:
        return None

    return conditions[0] if len(conditions) == 1 else {"$and": conditions}

def load_chroma(path: Path = CHROMA_PATH, collection: str = CHROMA_COLLECTION) -> Chroma:
    """Open the persistent Chroma database at path and return a Chroma object for the given collection."""
    db = Chroma(
        client=chromadb.PersistentClient(path=str(path)),
        collection_name=collection,
        embedding_function=bge_embeddings(),
        create_collection_if_not_exists=False,
    )
    if db._collection.count() == 0:
        raise RuntimeError(f"Chroma collection '{collection}' at {path} is empty")
    return db

def chroma_search(db: Chroma, query: str, k: int = 4, where: dict | None = None) -> list[tuple[Document, float]]:
    """Dense search in Chroma -> [(document with original metadata, cosine similarity score)]."""
    hits = db.similarity_search_with_score(query, k=k, filter=where)
    return [
        (Document(page_content=d.page_content, metadata=from_chroma_metadata(d.metadata)), 1 - distance) for d, distance in hits
    ]

def build_docstore(parents: list[Document]) -> InMemoryStore:
    store = InMemoryStore()
    store.mset([(p.metadata["parent_id"], p) for p in parents])
    return store