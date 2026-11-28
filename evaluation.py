"""Evaluate GITA the way the blueprint specifies (Phase 9):
for every question in training/gita_eval.jsonl, check
  1. Retrieval: is an expected verse in the top-3 retrieved? (Recall@3)
  2. Citation validity: every cited verse exists in the dataset, Sanskrit exact.
Run:  python evaluation.py
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from gita_engine import answer, get_index, detect_topic, validate_answer, retrieval_mode

def main():
    rows = [json.loads(l) for l in open(ROOT / "training" / "gita_eval.jsonl", encoding="utf-8")]
    hits, valid, topic_ok = 0, 0, 0
    misses = []
    for r in rows:
        a = answer(r["question"])
        got = [a["primary"]["ref"]] + [v["ref"] for v in a["supporting"]]
        hit = any(ref in got for ref in r["expected_any_of"])
        hits += hit
        if not hit:
            misses.append((r["question"][:70], r["expected_any_of"], got))
        ok, _ = validate_answer(a)
        valid += ok
        t = detect_topic(r["question"])
        topic_ok += bool(t and t["id"] == r["topic"])
    n = len(rows)
    print(f"Retrieval mode : {retrieval_mode()}")
    print(f"Questions      : {n}")
    print(f"Recall@3       : {hits}/{n} = {hits/n:.1%}")
    print(f"Topic accuracy : {topic_ok}/{n} = {topic_ok/n:.1%}")
    print(f"Citation valid : {valid}/{n} = {valid/n:.1%} (must be 100%)")
    if misses:
        print("\nMisses:")
        for q, exp, got in misses:
            print(f"  expected {exp} got {got} <- {q}")

if __name__ == "__main__":
    main()
