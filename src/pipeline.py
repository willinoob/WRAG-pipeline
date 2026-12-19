from retrieval.hybrid_search import HybridRetriever

from retrieval.reranker import Reranker

from generation.prompts import build_rag_prompt

from generation.llm_client import GeminiGenerateur

class RAGPipeline:
    def __init__(self):
        self.retriever = HybridRetriever()
        self.reranker = Reranker()
        self.generator = GeminiGenerateur()

    def ask(self, query: str, retrieve_k: int = 15, top_k: int = 4) -> dict:
        candidates = self.retriever.search(query, top_k=retrieve_k)
        top_chunks = self.reranker.rerank(query, candidates, top_k=top_k)
        prompt = build_rag_prompt(query, top_chunks)
        response = self.generator.generate(prompt)
        return {"réponse": response, "sources": top_chunks}


"""if __name__ == "__main__":
    pipeline = RAGPipeline()
    result = pipeline.ask("Quels sont les systèmes d'IA interdits ?")
    print("\n--- RÉPONSE ---\n")
    print(result["réponse"])
    print("\n--- SOURCES ---\n")
    for s in result["sources"]:
        print(f"- {s['doc_id']}, Page {s['page']} (Score: {s['rerank_score']:.4f})")"""