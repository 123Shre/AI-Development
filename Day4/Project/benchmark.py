import json, time
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer

# model name -> prefixes added to documents ("d") and queries ("q")
MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": {"d": "", "q": ""},
    "BAAI/bge-small-en-v1.5": {
        "d": "",
        "q": "Represent this sentence for searching relevant passages: ",
    },
    "intfloat/e5-small-v2": {"d": "passage: ", "q": "query: "},
}


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked, relevant):
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0


chunks = json.load(open("chunks.json", encoding="utf-8"))
ids = [c["id"] for c in chunks]
evals = json.load(open("eval_set.json", encoding="utf-8"))

rows = []
for name, pre in MODELS.items():
    model = SentenceTransformer(name)

    t = time.time()
    D = model.encode([pre["d"] + c["text"] for c in chunks],
                     batch_size=32, normalize_embeddings=True)
    index_secs = time.time() - t

    t = time.time()
    Q = model.encode([pre["q"] + e["query"] for e in evals],
                     batch_size=32, normalize_embeddings=True)
    query_ms = (time.time() - t) / len(evals) * 1000

    scores = Q @ D.T                        # (queries x chunks)
    r1 = r3 = r5 = mrr = 0
    for i, e in enumerate(evals):
        ranked = [ids[j] for j in np.argsort(-scores[i])[:10]]
        r1 += recall_at_k(ranked, e["relevant"], 1)
        r3 += recall_at_k(ranked, e["relevant"], 3)
        r5 += recall_at_k(ranked, e["relevant"], 5)
        mrr += reciprocal_rank(ranked, e["relevant"])
    n = len(evals)

    rows.append({
        "model": name.split("/")[-1],
        "dims": D.shape[1],
        "recall@1": r1 / n, "recall@3": r3 / n, "recall@5": r5 / n,
        "MRR@10": mrr / n,
        "chunks/sec": len(chunks) / index_secs,
        "query ms": query_ms,
        "MB per 100k": 100_000 * D.shape[1] * 4 / 1e6,
    })

results = pd.DataFrame(rows).round(3)
print(results.to_string(index=False))
results.to_csv("benchmark_results.csv", index=False)