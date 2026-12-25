import io
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_model():
    return SentenceTransformer(MODEL)


def read_file(name, data):
    """data is the raw bytes of the file."""
    if name.lower().endswith(".pdf"):
        pages = PdfReader(io.BytesIO(data)).pages
        return "\n".join(p.extract_text() or "" for p in pages)
    return data.decode("utf-8", errors="ignore")


def chunk(text, size=150, overlap=30):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]


def build_index(model, files):
    """files is a list of (name, bytes) pairs."""
    records = []
    for name, data in files:
        for i, text in enumerate(chunk(read_file(name, data))):
            records.append({"source": name, "chunk_id": i, "text": text})
    if not records:
        return records, None
    vecs = model.encode([r["text"] for r in records],
                        normalize_embeddings=True)
    return records, vecs


def search(model, records, vecs, query, k=5, min_score=0.0):
    q = model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
    scores = vecs @ q
    top = np.argsort(-scores)[:k]
    return [(float(scores[i]), records[i]) for i in top
            if scores[i] >= min_score]