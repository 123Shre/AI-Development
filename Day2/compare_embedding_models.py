import matplotlib.pyplot as plt
import umap
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------------------------
# 1. Labelled data: 4 topics x 10 sentences
# ---------------------------------------------------------------------------
data = {
    "cricket": ["Kohli scored a century in the final", "The bowler took five wickets",
                "India won the test series", "The match was stopped due to rain",
                "He hit a six over long-on", "The captain chose to bat first",
                "A brilliant catch at slip", "The IPL auction starts next week",
                "The pitch is good for spinners", "They need 40 runs from 30 balls"],
    "cooking": ["Add turmeric and cumin to the hot oil", "Knead the dough for ten minutes",
                "Simmer the dal until soft", "Marinate the paneer overnight",
                "Fry the onions until golden brown", "This biryani needs basmati rice",
                "Grind the coconut into a paste", "Bake the cake at 180 degrees",
                "Add salt to taste", "Garnish with fresh coriander"],
    "finance": ["The RBI raised the repo rate", "Sensex fell 500 points today",
                "Start a SIP in an index fund", "Inflation rose to six percent",
                "File your income tax return by July", "The company reported higher profits",
                "Home loan EMIs will increase", "Diversify your investment portfolio",
                "The rupee weakened against the dollar", "Fixed deposit rates are up"],
    "tech": ["Python is great for machine learning", "The API returned a 500 error",
             "Deploy the app with Docker", "This laptop has 16 GB of RAM",
             "Use Git to track your code changes", "The model was trained on GPUs",
             "Clear your browser cache", "The database query is too slow",
             "Update your phone to the latest OS", "Write unit tests for each function"],
}
texts = [t for topic in data.values() for t in topic]
labels = [k for k, v in data.items() for _ in v]

colors = {"cricket": "tab:green", "cooking": "tab:orange",
          "finance": "tab:blue", "tech": "tab:purple"}

# ---------------------------------------------------------------------------
# 2. Settings - keep these identical for every model so the test is fair
# ---------------------------------------------------------------------------
MODELS = ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
PERPLEXITY = 10      # t-SNE: must be smaller than the number of points (40)
N_NEIGHBORS = 10     # UMAP: small = local detail, large = big picture
MIN_DIST = 0.1       # UMAP: how tightly points pack inside a cluster
SEED = 42            # fixed seed so results repeat


def reduce_all(X):
    """Return 2-D points from PCA, t-SNE and UMAP, plus PCA variance kept."""
    pca = PCA(n_components=2).fit(X)
    reductions = {
        "PCA": pca.transform(X),
        "t-SNE": TSNE(n_components=2, perplexity=PERPLEXITY, metric="cosine",
                      random_state=SEED).fit_transform(X),
        "UMAP": umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST,
                          metric="cosine", random_state=SEED).fit_transform(X),
    }
    return reductions, pca.explained_variance_ratio_.sum()


def plot_points(ax, pts, title):
    for topic, c in colors.items():
        idx = [i for i, l in enumerate(labels) if l == topic]
        ax.scatter(pts[idx, 0], pts[idx, 1], c=c, label=topic, s=40)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------
# 3. Embed, score and plot each model
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(len(MODELS), 3, figsize=(18, 5 * len(MODELS)))
scores = {}

for row, name in enumerate(MODELS):
    short = name.split("/")[-1]
    print(f"\nEmbedding with {short} ...")
    model = SentenceTransformer(name)
    X = model.encode(texts, normalize_embeddings=True)
    print("Shape:", X.shape)

    # Tightness measured on the FULL vectors, not the 2-D picture
    s = silhouette_score(X, labels, metric="cosine")
    scores[short] = s

    reductions, pca_var = reduce_all(X)
    print(f"Silhouette: {s:.3f} | PCA variance kept: {pca_var:.1%}")

    for col, (method, pts) in enumerate(reductions.items()):
        plot_points(axes[row, col], pts, f"{method} - {short} (silhouette {s:.2f})")

axes[0, 0].legend(loc="best")
plt.tight_layout()
plt.savefig("compare_models.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------------
# 4. Summary
# ---------------------------------------------------------------------------
print("\n=== Summary (higher silhouette = tighter, better-separated topics) ===")
for short, s in sorted(scores.items(), key=lambda kv: -kv[1]):
    print(f"{short:25s} {s:.3f}")

best, second = sorted(scores.items(), key=lambda kv: -kv[1])[:2]
gap = best[1] - second[1]
verdict = "clear win" if gap > 0.05 else "small difference, close to a tie"
print(f"\n{best[0]} leads by {gap:.3f} -> {verdict}")