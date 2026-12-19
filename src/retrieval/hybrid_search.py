import json
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class HybridRetriever:
    def __init__(self):
        self.faiss_index = faiss.read_index("vectorstore/faiss_index.bin")
        with open("vectorstore/bm25_index.pkl", "rb") as f:
            self.bm25_index = pickle.load(f)
        self.embed_model = SentenceTransformer("intfloat/multilingual-e5-small")
        with open("data/processed/chunks.json", "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

    def search(self, query: str , top_k : int = 15):
        query_text = f"query: {query}"
        query_vec = self.embed_model.encode([query_text],normalize_embeddings=True)
        query_vec = np.array(query_vec, dtype=np.float32)
        _,faiss_indices = self.faiss_index.search(query_vec, top_k)
        faiss_ranks = faiss_indices[0]
        bm25_scores = self.bm25_index.get_scores(query.lower().split())
        bm25_ranks = np.argsort(bm25_scores)[::-1][:top_k]

        rrf_scores = {}
        for rank, idx in enumerate(faiss_ranks):
            idx = int(idx)
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (60 + rank + 1)

        for rank, idx in enumerate(bm25_ranks):
            idx = int(idx)
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (60 + rank + 1)

        sorted_indices = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [self.chunks[idx] for idx, _ in sorted_indices]


"""if __name__ == "__main__":
    retriever = HybridRetriever()
    results = retriever.search("Quels sont les systèmes d'IA interdits ?", top_k=3)
    for res in results:
        print(f"[Page {res['page']}] {res['text'][:150]}...\n")
"""