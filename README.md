# WRAG Assistant

Voici WRAG : un assistant documentaire multilingue basé sur une architecture **RAG** (*Retrieval-Augmented Generation*). Il permet d'indexer des documents PDF et permet au LLM de fournir des réponses strictement sourcées et vérifiables.

## Fonctionnalités

- Extraction du texte page par page
- Découpage avec chevauchement pour préserver le contexte
- Recherche sémantique avec FAISS
- Recherche lexicale avec BM25
- Fusion hybride des résultats via Reciprocal Rank Fusion (RRF)
- Reranking avec Cross-Encoder
- Génération des réponses avec citations obligatoires

## Architecture du pipeline

  Ce  projet est séparé en deux phases distinctes.

### 1. Ingestion hors ligne

Script principal : `src/ingest.py`

1. **Extraction** — `parser.py` lit chaque page avec PyMuPDF (`fitz`) et nettoie le texte.
2. **Découpage** — `chunker.py` crée des chunks de 300 mots avec un overlap de 50 mots.
3. **Double indexation** — `indexer.py` génère :
   - un index sémantique FAISS avec `intfloat/multilingual-e5-small` ;
   - un index lexical BM25 avec `rank_bm25` pour les mots-clés exacts, acronymes et références.

### 2. Inférence temps réel

Script principal : `src/pipeline.py`

1. **Recherche hybride** — `hybrid_search.py` interroge simultanément FAISS et BM25, puis fusionne les classements avec RRF.
2. **Reranking** — `reranker.py` réordonne les meilleurs candidats avec `Alibaba-NLP/gte-multilingual-reranker-base` (cross encoding).
3. **Génération contrainte** — `prompts.py` et `llm_client.py` envoient un prompt anti-hallucination à Gemini. Les réponses doivent citer leurs sources . 

## Stack technique

- **Python** — gestionnaire de paquets : `uv`
- **Extraction PDF** — PyMuPDF (`fitz`)
- **Embeddings** — `sentence-transformers` avec `multilingual-e5-small`
- **Reranking** — `gte-multilingual-reranker-base`
- **Recherche** — `faiss-cpu`, `rank_bm25`
- **LLM** — Google GenAI SDK (`google-genai`) avec Gemini
- **API** — FastAPI et Pydantic (prochainement c'est un début)

## utilisation du pipeline 

### 1. Cloner le dépôt

```bash
git clone https://github.com/willinoob/rag-assistant.git
cd rag-assistant
```

### 2. Installer les dépendances

```bash
uv sync
```

### 3. Configurer la clé API

Copiez le fichier d'exemple :

```bash
cp .env.example .env
```

Sous Windows PowerShell :

```powershell
Copy-Item .env.example .env
```

Ouvrez `.env` et remplacez `ta_cle_api_ici` par votre vraie clé

## Utilisation

### Ajouter les documents

Placez un ou plusieurs fichiers PDF dans le dossier `data/raw/`.

### pour lancer l'ingestion et l'indexation du pdf 

ces étapes se faisaient en trois fois dans le dossier src/ingestion mais pour un question de facilité : on réunit les 3 étapes dans ingest.py

```bash
uv run python src/ingest.py
```

Les index FAISS et BM25 sont générés automatiquement dans `vectorstore/`.

### Interroger les documents  (j'ai fiat un test avec un fichier pdf sur les lois de l'ia vous pouvez essayer en elevant les griffes dans /generation/prompt.py)

```bash
uv run python src/pipeline.py
```

## Structure du projet

```text
rag-assistant/
├── data/
│   ├── raw/              # PDF à indexer (dans le gitignore)
│   └── processed/        # Documents extraits et chunks JSON
├── vectorstore/          # Index FAISS et BM25 générés(aussi dans le gitignore)
├── src/
│   ├── ingestion/        # parser.py, chunker.py, indexer.py
│   ├── retrieval/        # hybrid_search.py, reranker.py
│   ├── generation/       # prompts.py, llm_client.py
│   ├── ingest.py         # Script d'ingestion
│   └── pipeline.py       # Orchestrateur RAG de bout en bout
├── .env.example
├── .gitignore
└── README.md
```

## Feuille de route (déjà fait :coché )

- [x] le pipeline d'extraction et d'indexation (avec FAISS et bm25)
- [x]  la recherche hybride avec RRF et le reranking 
- [x] Génération sourcée et multilingue avec Gemini
- [ ] Exposition via API REST (FastAPI + Swagger)
- [x] Interface web simple (Streamlit)
- [ ] Évaluation quantitative du pipeline
- [ ] réecriture en rust (si quelqu'un veut bien m'aider )
