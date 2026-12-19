
import json

with open("data/processed/documents.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

chunks = []
chunk_size = 300  #définir la taille des chunks
overlap = 50  #définir la taille du chevauchement
step = chunk_size - overlap

for doc in documents:
    words = doc["text"].split()
    for chunk_idx, i in enumerate(range(0, len(words), step)):
        chunk_words = words[i:i + chunk_size]
        chunk_text = ' '.join(chunk_words)
        chunks.append({
            "chunk_id": f"{doc['doc_id']}_p{doc['page']}_c{chunk_idx}",
            "doc_id": doc["doc_id"],
            "page": doc["page"],
            "text": chunk_text
        })
        if i + chunk_size >= len(words):
            break

with open("data/processed/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print("nombre de chunks créés:", len(chunks))