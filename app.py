import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
sys.path.append(str(ROOT / "src"))

from pipeline import RAGPipeline  # noqa: E402

st.set_page_config(page_title="RAG Assistant", page_icon="📄", layout="wide")
st.title("RAG Assistant")
st.caption("Recherche hybride (FAISS + BM25 + RRF) & Reranking avec citations")


@st.cache_resource
def load_pipeline():
    return RAGPipeline()


# --- Barre latérale : gestion des documents ---
with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Ajoutez vos fichiers PDF", type=["pdf"], accept_multiple_files=True
    )

    if uploaded_files:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        for file in uploaded_files:
            (RAW_DIR / file.name).write_bytes(file.getbuffer())
        st.success(f"{len(uploaded_files)} fichier(s) enregistré(s) dans data/raw/.")

    if st.button("Indexer les documents", type="primary", use_container_width=True):
        with st.spinner("Ingestion en cours (extraction, chunking, indexation)..."):
            result = subprocess.run(
                [sys.executable, str(ROOT / "src" / "ingest.py")],
                capture_output=True,
                text=True,
            )
        if result.returncode == 0:
            st.cache_resource.clear()  # Force le rechargement des nouveaux index
            st.success("Indexation terminée !")
        else:
            st.error("Erreur pendant l'ingestion.")
            st.code(result.stderr or result.stdout)

# --- Zone principale : chat ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Posez une question sur vos documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Recherche et génération en cours..."):
            try:
                pipeline = load_pipeline()
                result = pipeline.ask(prompt)
                answer = result["réponse"]
                sources = result.get("sources", [])
            except Exception as e:
                answer = f"Impossible de répondre (vérifie que les index sont bien générés). Détail : `{e}`"
                sources = []

        st.markdown(answer)

        if sources:
            with st.expander(f"Sources utilisées ({len(sources)})"):
                for s in sources:
                    st.markdown(
                        f"**{s['doc_id']} — Page {s['page']}** "
                        f"(score : `{s.get('rerank_score', 0):.2f}`)"
                    )
                    st.caption(s["text"])

        st.session_state.messages.append({"role": "assistant", "content": answer})