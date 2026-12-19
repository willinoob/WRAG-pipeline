import fitz
from pathlib import Path
import re
import json

pdf_path = Path("data/raw").glob("*.pdf")

documents = []
for pdf_file in pdf_path:
    doc = fitz.open(pdf_file)

    for page_num, page in enumerate(doc, start=1):
        raw_text = page.get_text()
        clean_text = re.sub(r'\s+', ' ', raw_text).strip()
        if  len(clean_text) < 30: 
            continue
        documents.append({
            "doc_id": pdf_file.name,
            "page": page_num,
            "text": clean_text
        })
        

with open("data/processed/documents.json", "w", encoding="utf-8") as f:
    json.dump(documents, f, ensure_ascii=False, indent=2)
