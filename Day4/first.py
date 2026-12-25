from sentence_transformers import SentenceTransformer

model = SentenceTransformer("IEITYuan/Yuan-embedding-2.0-en")
vecs = model.encode(["How do I reset my password?"], normalize_embeddings=True)
print(vecs.shape)
print(model.prompts)   # shows any built-in query prompt