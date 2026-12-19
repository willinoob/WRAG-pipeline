import json
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [chunk["text"] for chunk in chunks]

model = SentenceTransformer("intfloat/multilingual-e5-small")

passages = [f"passage: {t}" for t in texts]

embeddings = model.encode(passages, normalize_embeddings=True, show_progress_bar=True)
embeddings = np.array(embeddings, dtype=np.float32)

index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)
faiss.write_index(index, "vectorstore/faiss_index.bin")

tokenized_corpus = [t.lower().split() for t in texts]
bm25 = BM25Okapi(tokenized_corpus)
with open("vectorstore/bm25_index.pkl", "wb") as f:
    pickle.dump(bm25, f)

print(f"Indexation terminée : {index.ntotal} vecteurs de dimension {embeddings.shape[1]}.")