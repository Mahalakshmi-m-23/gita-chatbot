"""One-time preparation of the semantic model, run BEFORE the app opens
(by run_gita.bat) so nothing downloads after login.

It triggers exactly the same fastembed model load the engine performs
on the first question - the ~250 MB multilingual MiniLM model is
downloaded once into the user's fastembed cache, and every later run
(including the app itself) reuses it offline. If the preparation
cannot complete (e.g. no internet on the very first run), it prints a
clear note and exits 0: the app still works, falling back to TF-IDF
retrieval, and the download simply happens on the first question
instead, or on the next run of run_gita.bat.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from gita_engine import get_semantic
    sem = get_semantic()
    if sem is None:
        print("Semantic index not found - the app will use TF-IDF retrieval.")
        sys.exit(0)
    print("Downloading / loading the AI model (one time only)...")
    scores = sem.scores("peace of mind")
    if scores is None:
        print("NOTE: the model could not be prepared now (check internet).")
        print("The app will still open and work; the model download will")
        print("happen on your first question, or next time you run this file.")
    else:
        print("AI model is ready - the app will now open instantly, fully offline.")
except Exception as exc:  # never block the app from starting
    print(f"NOTE: model preparation skipped ({exc}). The app will still open.")
sys.exit(0)
