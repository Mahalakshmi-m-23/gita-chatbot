"""Threshold-triggered learning sync.

Counts chat interactions (lines in every conversations.jsonl: the
global log + each user's private log) and compares them with a
watermark saved in data/learning/auto_learn_state.json. When at least
--threshold NEW chats (default 25) have accumulated since the last
trigger, it runs the daily learning pass, which refreshes
training/gita_sft_learned.jsonl, and advances the watermark.

Honest scope: the triggered pass covers the global chapter study and
the learned-dataset refresh. Per-user chat learning reads ENCRYPTED
chats, so it still runs from inside the app (Learning Dashboard) or
via `python scripts/learn_daily.py <username>` with the password -
this script reports how many unprocessed chats each user has waiting.

Run it periodically (e.g. hourly via Task Scheduler):
  python scripts/auto_learn.py [--threshold 25] [--force]

Exit code is always 0; the last line says TRIGGERED or NOT YET.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import learning
from users import USERS_DIR

ROOT = Path(__file__).resolve().parent.parent
WM_FILE = ROOT / "data" / "learning" / "auto_learn_state.json"


def _count_lines(path):
    if not path.exists():
        return 0
    return sum(1 for l in path.read_text(encoding="utf-8").splitlines() if l.strip())


def _scopes():
    yield None, ROOT / "data" / "learning" / "conversations.jsonl"
    if USERS_DIR.exists():
        for d in sorted(USERS_DIR.iterdir()):
            if d.is_dir():
                yield d.name, d / "conversations.jsonl"


def main():
    threshold = 25
    if "--threshold" in sys.argv:
        threshold = int(sys.argv[sys.argv.index("--threshold") + 1])
    force = "--force" in sys.argv
    wm = json.loads(WM_FILE.read_text(encoding="utf-8")) if WM_FILE.exists() else \
        {"total_conversations": 0, "triggers": 0, "last_trigger": None}
    total = sum(_count_lines(f) for _, f in _scopes())
    new = total - int(wm.get("total_conversations", 0))
    print(f"Chat interactions: {total} total, {new} new since last trigger "
          f"(threshold {threshold}).")
    for name, _ in _scopes():
        if name:
            st_file = USERS_DIR / name / "learn_state.json"
            done = 0
            if st_file.exists():
                done = len(json.loads(st_file.read_text(encoding="utf-8"))
                           .get("processed_conversations", []))
            pending = max(_count_lines(USERS_DIR / name / "conversations.jsonl") - done, 0)
            if pending:
                print(f"  - {name}: ~{pending} chats waiting for in-app learning")
    if not force and new < threshold:
        print("NOT YET - learning sync not triggered.")
        return
    before = _count_lines(ROOT / "training" / "gita_sft_learned.jsonl")
    learning.set_active_user(None)
    summary = learning.run_daily_learning()
    after = _count_lines(ROOT / "training" / "gita_sft_learned.jsonl")
    wm.update({"total_conversations": total,
               "triggers": int(wm.get("triggers", 0)) + 1,
               "last_trigger": summary["date"]})
    WM_FILE.write_text(json.dumps(wm, indent=1), encoding="utf-8")
    print(f"TRIGGERED - studied chapter {summary['chapter_studied']}, "
          f"training/gita_sft_learned.jsonl: {before} -> {after} examples.")


if __name__ == "__main__":
    main()
