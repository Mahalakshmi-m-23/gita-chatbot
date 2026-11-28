"""Run one day of GITA continuous learning (see learning.py for the design).

Usage:  python scripts/learn_daily.py

What one run does:
  1. Studies today's chapter of the Gita (rotating 1..18, then a new pass)
     and appends validated verse training examples to
     training/gita_sft_learned.jsonl
  2. Learns from new user conversations + feedback: helpful answers become
     new training examples and retrieval associations; 'not accurate'
     answers are demoted and queued for human review
  3. Updates the user profile used for personalised Daily Wisdom

Windows daily automation (Task Scheduler), run once in Command Prompt:
  schtasks /create /tn "GITA Daily Learning" /sc daily /st 07:00 ^
    /tr "python \"C:\\path\\to\\GitaAI\\scripts\\learn_daily.py\""
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from learning import run_daily_learning, set_active_user
import gita_engine
from users import user_dir

if __name__ == "__main__":
    # Optional: python scripts/learn_daily.py <username>
    # learns from THAT user's chats (their private folder) + the global
    # daily chapter study. Without a username, uses the legacy folder.
    # Per-user chats are ENCRYPTED with the user's password (v6.3): the
    # script asks for it (hidden input) to unlock them for this run.
    # Without it, only the global chapter study runs - scheduled,
    # non-interactive runs therefore learn from chats only when the
    # user runs the learning from inside the app while signed in.
    if len(sys.argv) > 1:
        set_active_user(sys.argv[1])
        gita_engine.set_learn_dir(user_dir(sys.argv[1]))
        try:
            import getpass
            import vault
            from users import verify_user, ensure_encryption_salt
            _pw = getpass.getpass(
                f"Password for {sys.argv[1]} (to unlock their encrypted "
                "chats for learning, blank = skip chats): ")
            if _pw and verify_user(sys.argv[1], _pw):
                _salt = ensure_encryption_salt(sys.argv[1])
                vault.unlock(vault.derive_key(_pw, _salt))
                print("  Chats unlocked for this run.")
            elif _pw:
                print("  Wrong password - chats stay locked; study only.")
        except Exception:
            print("  (No interactive input - chats stay locked; study only.)")
    s = run_daily_learning()
    print(f"[{s['date']}] GITA daily learning complete")
    print(f"  Chapter studied today : {s['chapter_studied']} "
          f"(pass {s['study_pass']}, {s['chapters_studied_count']}/18 chapters this pass)")
    print(f"  New study examples    : {s['study_examples']}")
    print(f"  Conversations learned : {s['conversations_processed']} "
          f"(+{s['chat_examples']} training examples, {s['associations_learned']} associations, "
          f"{s['blocked_pairs']} blocked pairs)")
    print(f"  Total learned examples: {s['total_learned_examples']}")
