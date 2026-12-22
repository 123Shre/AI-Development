import matplotlib.pyplot as plt
import umap
import argparse
import json
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_WORDS = 150        # ~200 tokens, under the model's 512-token limit
OVERLAP_WORDS = 30
TOP_K = 5
MIN_SCORE = 0.0          # raise after measuring (e.g. 0.5) to drop weak matches
DOCS_FOLDER = Path(__file__).parent / "PDFFiles"   # default folder to index
INDEX_VECS = Path("index.npy")
INDEX_META = Path("index.json")

_model = None


def get_model():
    """Load the model once and reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL)
    return _model


# ---------------------------------------------------------------------------
# Step 1: load files
# ---------------------------------------------------------------------------
def load_docs(folder):
    docs = []
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() in {".txt", ".md"}:
            text = p.read_text(encoding="utf-8", errors="ignore")
        elif p.suffix.lower() == ".pdf":
            text = "\n".join(page.extract_text() or "" for page in PdfReader(p).pages)
        else:
            continue
        if text.strip():
            docs.append({"source": p.name, "text": text})
    return docs


# ---------------------------------------------------------------------------
# Step 2: chunk with overlap
# ---------------------------------------------------------------------------
def chunk(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        piece = " ".join(words[start:start + size])
        if len(piece.split()) > 20:          # skip tiny fragments
            chunks.append(piece)
    return chunks


# ---------------------------------------------------------------------------
# Step 3: embed and save the index
# ---------------------------------------------------------------------------
def build_index(folder):
    docs = load_docs(folder)
    if not docs:
        print(f"No .txt, .md or .pdf files with text found in {folder}")
        return

    records = []
    for d in docs:
        for i, c in enumerate(chunk(d["text"])):
            records.append({"source": d["source"], "chunk_id": i, "text": c})

    vecs = get_model().encode([r["text"] for r in records], batch_size=32,
                              normalize_embeddings=True, show_progress_bar=True)
    np.save(INDEX_VECS, vecs.astype(np.float32))
    INDEX_META.write_text(json.dumps({"model": MODEL, "records": records}))
    print(f"Indexed {len(records)} chunks from {len(docs)} files in {folder}")


def load_index():
    if not INDEX_VECS.exists() or not INDEX_META.exists():
        raise SystemExit("No index found. Run: python semantic_search.py index <folder>")
    vecs = np.load(INDEX_VECS)
    meta = json.loads(INDEX_META.read_text())
    if meta["model"] != MODEL:
        raise SystemExit(f"Index was built with {meta['model']}, but MODEL is {MODEL}. "
                         "Rebuild the index.")
    return vecs, meta["records"]


# ---------------------------------------------------------------------------
# Steps 4-6: embed the query, score all chunks, return top-k
# ---------------------------------------------------------------------------
def search(query, vecs, records, k=TOP_K):
    q = get_model().encode(QUERY_PREFIX + query, normalize_embeddings=True)
    scores = vecs @ q                          # cosine, both are normalized
    top = np.argsort(-scores)[:k]
    return [(float(scores[i]), records[i]) for i in top if scores[i] >= MIN_SCORE]


def project(X, method):
    """Reduce (n, dim) vectors to (n, 2)."""
    n = len(X)
    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(n_components=2).fit_transform(X)
    if method == "tsne":
        from sklearn.manifold import TSNE
        return TSNE(n_components=2, metric="cosine", init="pca",
                    perplexity=min(30, n - 1), random_state=42).fit_transform(X)
    if method == "umap":
        return umap.UMAP(n_components=2, metric="cosine",
                         n_neighbors=min(15, n - 1), random_state=42).fit_transform(X)
    raise ValueError(method)


def plot_results(query, vecs, records, results, method):
    q = get_model().encode(QUERY_PREFIX + query, normalize_embeddings=True)
    pts = project(np.vstack([vecs, q]), method)      # query is the last row
    chunks_2d, q_2d = pts[:-1], pts[-1]

    hit_ids = {(r["source"], r["chunk_id"]) for _, r in results}
    is_hit = np.array([(r["source"], r["chunk_id"]) in hit_ids for r in records])

    plt.figure(figsize=(9, 7))
    for src in sorted({r["source"] for r in records}):
        m = np.array([r["source"] == src for r in records])
        plt.scatter(*chunks_2d[m].T, s=18, alpha=0.5, label=src)
    plt.scatter(*chunks_2d[is_hit].T, s=120, facecolors="none", edgecolors="black",
                linewidths=1.5, label="top-k hits")
    plt.scatter(*q_2d, marker="*", s=300, c="red", label="query")
    plt.title(f"{method.upper()} - {query}")
    plt.legend(fontsize=7, loc="best")
    plt.show()


def interactive(viz=None):
    vecs, records = load_index()
    print(f"Loaded {len(records)} chunks. Type a question, or press Enter to quit.")
    while True:
        q = input("\nAsk: ").strip()
        if not q:
            break
        results = search(q, vecs, records)
        if not results:
            print("  No chunk scored above MIN_SCORE - probably not in your documents.")
        for score, r in results:
            print(f"  {score:.3f} | {r['source']} #{r['chunk_id']} | {r['text'][:120]}...")
        if viz and results:
            plot_results(q, vecs, records, results, viz)


# ---------------------------------------------------------------------------
# Quality check: hit rate @1, @3, @5
# ---------------------------------------------------------------------------
# Edit these: (question, file that should answer it)
TESTS = [
    ("How long until I get my money back?", "refund_policy.md"),
    ("Steps to reset my password", "account_help.md"),
]
# Questions your documents can't answer - used to choose MIN_SCORE
OUT_OF_SCOPE = [
    "Who won the 2011 Cricket World Cup?",
]


def evaluate():
    vecs, records = load_index()
    for k in (1, 3, 5):
        hits = sum(any(r["source"] == want for _, r in search(q, vecs, records, k))
                   for q, want in TESTS)
        print(f"Hit rate @{k}: {hits}/{len(TESTS)}")

    print("\nTop-1 scores (use these to choose MIN_SCORE):")
    for label, qs in (("in scope", [q for q, _ in TESTS]), ("out of scope", OUT_OF_SCOPE)):
        for q in qs:
            res = search(q, vecs, records, 1)
            top = f"{res[0][0]:.3f}" if res else "below MIN_SCORE"
            print(f"  [{label}] {top}  {q}")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semantic search over your documents")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_index = sub.add_parser("index", help="build the index from a folder")
    p_index.add_argument("folder", nargs="?", default=DOCS_FOLDER)
    p_search = sub.add_parser("search", help="ask questions interactively")
    p_search.add_argument("--viz", choices=["pca", "tsne", "umap"],
                          help="plot chunks in 2D after each query")
    sub.add_parser("eval", help="measure hit rate on TESTS")
    args = parser.parse_args()

    if args.cmd == "index":
        build_index(args.folder)
    elif args.cmd == "search":
        interactive(args.viz)
    else:
        evaluate()