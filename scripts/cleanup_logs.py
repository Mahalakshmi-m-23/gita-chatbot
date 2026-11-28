"""Archive older learning-log entries for EVERY scope (global + all
user accounts) so no conversations.jsonl / feedback.jsonl grows
without limit. Keeps the newest --keep lines live (default 500) and
gzips the rest into each scope's archive/ folder. The daily learning
run already rotates its own scope; this script is the periodic
whole-project sweep (safe to schedule, e.g. weekly).

Usage:  python scripts/cleanup_logs.py [--keep 500]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import learning
from users import USERS_DIR


def main():
    keep = 500
    if "--keep" in sys.argv:
        keep = int(sys.argv[sys.argv.index("--keep") + 1])
    scopes = [None]
    if USERS_DIR.exists():
        scopes += sorted(d.name for d in USERS_DIR.iterdir() if d.is_dir())
    total_c = total_f = 0
    for scope in scopes:
        learning.set_active_user(scope)
        r = learning.rotate_logs(keep=keep)
        total_c += r["conversations_archived"]
        total_f += r["feedback_archived"]
        if r["conversations_archived"] or r["feedback_archived"]:
            print(f"{r['scope']}: archived {r['conversations_archived']} "
                  f"conversations, {r['feedback_archived']} feedback entries")
    learning.set_active_user(None)
    print(f"Done. Total archived: {total_c} conversations, "
          f"{total_f} feedback entries (kept newest {keep} per file).")


if __name__ == "__main__":
    main()
