from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self):
        self.model = CrossEncoder("Alibaba-NLP/gte-multilingual-reranker-base", trust_remote_code=True)

    def rerank(self, query: str, chunks: list[dict], top_k: int = 4):
        if not chunks:
            return []
        pairs = [(query, chunk['text']) for chunk in chunks]
        scores = self.model.predict(pairs)
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)
        return sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)[:top_k]

"""if __name__ == "__main__":
    from hybrid_search import HybridRetriever

    retriever = HybridRetriever()
    reranker = Reranker()

    query = "Quels sont les systèmes d'IA interdits ?"
    candidates = retriever.search(query, top_k=15)
    top_chunks = reranker.rerank(query, candidates, top_k=4)

    for res in top_chunks:
        print(f"[Score: {res['rerank_score']:.4f} | Page {res['page']}] {res['text'][:150]}...\n")"""