def build_rag_prompt(query: str, chunks: list[dict]) -> str:
    context_blocks = []
    for chunk in chunks:
        context_blocks.append(
            f"[Source : {chunk['doc_id']}, Page {chunk['page']}]\n{chunk['text']}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)
    example_doc = chunks[0]["doc_id"] if chunks else "document.pdf"

    return f"""Tu es un assistant expert chargé de répondre aux questions en te basant UNIQUEMENT sur les extraits de documents fournis ci-dessous.

Règles strictes :
1. N'utilise aucune connaissance extérieure aux extraits fournis.
2. Cite systématiquement la source exacte entre crochets après chaque affirmation importante (ex. [Source : {example_doc}, Page X]).
3. Si les extraits ne contiennent pas l'information nécessaire pour répondre, réponds exactement : "Les extraits fournis ne permettent pas de répondre à cette question."
4. Réponds dans la même langue que la question de l'utilisateur.

Extraits de référence :
{context_str}

Question de l'utilisateur :
{query}

Réponse :"""