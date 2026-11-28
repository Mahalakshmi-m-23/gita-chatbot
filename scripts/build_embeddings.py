"""Train/build the semantic index for GITA (the 'bot training' step for retrieval).

- Embeds every verse with a multilingual sentence-transformer
  (paraphrase-multilingual-MiniLM-L12-v2, 384-dim, via fastembed/ONNX -
  understands English, Hindi and Kannada questions).
- The embedded text is rich: translation + chapter name/topics +
  the project explanation for key verses + the life topics that cite it,
  so a question like "scared of failing" lands near verse 2.47.
- Saves data/embeddings.npy (used by the app - fast, no DB server needed)
  and, if chromadb is installed, a persistent ChromaDB collection in
  chroma_db/ (the vector database from the project blueprint).

Run:  python scripts/build_embeddings.py
"""
import json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("FASTEMBED_CACHE_PATH", str(Path.home() / ".cache" / "fastembed"))
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def verse_text(v, chapters, notes, topics_by_ref):
    parts = [v["translation"], chapters[v["chapter"]]["name"],
             " ".join(chapters[v["chapter"]]["key_topics"])]
    if v["ref"] in notes:
        parts.append(notes[v["ref"]])
    try:
        from gita_engine import explain_verse
        parts.append(explain_verse(v))
    except Exception:
        pass
    parts += topics_by_ref.get(v["ref"], [])
    return ". ".join(parts)

def main():
    from fastembed import TextEmbedding
    from gita_engine import VERSES, CHAPTERS, KEY_VERSE_NOTES, TOPICS
    chapters = {c["chapter"]: c for c in CHAPTERS}
    topics_by_ref = {}
    for t in TOPICS:
        for r in t["key_refs"]:
            topics_by_ref.setdefault(r, []).append(t["label"] + ": " + t["understanding"])
    texts = [verse_text(v, chapters, KEY_VERSE_NOTES, topics_by_ref) for v in VERSES]
    model = TextEmbedding(model_name=MODEL)
    emb = np.array(list(model.embed(texts)), dtype=np.float32)
    emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    np.save(ROOT / "data" / "embeddings.npy", emb)
    (ROOT / "data" / "embedding_meta.json").write_text(json.dumps(
        {"model": MODEL, "dim": int(emb.shape[1]), "count": int(emb.shape[0])}, indent=1))
    print(f"Saved embeddings {emb.shape} -> data/embeddings.npy")
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))
        try:
            client.delete_collection("gita_verses")
        except Exception:
            pass
        col = client.create_collection("gita_verses", metadata={"hnsw:space": "cosine"})
        col.add(ids=[v["ref"] for v in VERSES], embeddings=emb.tolist(),
                documents=texts,
                metadatas=[{"chapter": v["chapter"], "verse": v["verse"]} for v in VERSES])
        print(f"ChromaDB collection 'gita_verses' built in chroma_db/ ({col.count()} vectors)")
    except ImportError:
        print("chromadb not installed - skipped ChromaDB (embeddings.npy is the app index).")

if __name__ == "__main__":
    main()
