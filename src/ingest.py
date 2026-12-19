from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

def run_ingestion() -> None:
    pdfs = list(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"Aucun PDF trouvé dans {RAW_DIR}. Ajoute au moins un fichier PDF puis relance.")
        sys.exit(1)

    print(f"{len(pdfs)} PDF trouvé(s) : {[p.name for p in pdfs]}")
    steps = [
        ROOT / "src" / "ingestion" / "parser.py",
        ROOT / "src" / "ingestion" / "chunker.py",
        ROOT / "src" / "ingestion" / "indexer.py",
    ]
    for script in steps:
        print(f"Exécution de {script.name}...")
        subprocess.run([sys.executable, str(script)], check=True)
    print("Ingestion terminée. Les index sont prêts dans vectorstore/.")

if __name__ == "__main__":
    run_ingestion()