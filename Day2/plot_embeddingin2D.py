from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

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


model = SentenceTransformer("all-MiniLM-L6-v2")
X = model.encode(texts, normalize_embeddings=True)
print(X.shape)   # (40, 384)


pca = PCA(n_components=2).fit(X)
print("PCA variance kept:", pca.explained_variance_ratio_.sum())
results = {
    "PCA": pca.transform(X),
    "t-SNE": TSNE(n_components=2, perplexity=3, metric="cosine",
                  random_state=42).fit_transform(X),
    "UMAP": umap.UMAP(n_neighbors=3, min_dist=0.1, metric="cosine",
                      random_state=42).fit_transform(X),
}

colors = {"cricket": "tab:green", "cooking": "tab:orange",
          "finance": "tab:blue", "tech": "tab:purple"}
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, pts) in zip(axes, results.items()):
    for topic, c in colors.items():
        idx = [i for i, l in enumerate(labels) if l == topic]
        ax.scatter(pts[idx, 0], pts[idx, 1], c=c, label=topic, s=40)
    ax.set_title(name)
    ax.set_xticks([]); ax.set_yticks([])
axes[0].legend()
plt.tight_layout()
plt.savefig("embeddings_2d.png", dpi=150)
plt.show()