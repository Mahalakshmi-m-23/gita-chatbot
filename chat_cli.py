"""Command-line version - test the RAG engine without Streamlit.
Usage:
  python chat_cli.py                      (interactive)
  python chat_cli.py "I am afraid of failing my exam"
"""
import sys
from gita_engine import answer, to_markdown, daily_verse

if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(to_markdown(answer(" ".join(sys.argv[1:]))))
    else:
        print("GITA - Guided Intelligence Through Ancient Wisdom")
        print("Type a question, 'daily' for today's shloka, or 'quit'.\n")
        while True:
            try:
                q = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("quit", "exit", "q"):
                break
            if q.lower() == "daily":
                d = daily_verse()
                v = d["verse"]
                print(f"\nToday's shloka {v['ref']}: {v['sanskrit']}\n{v['translation']}\n{d['note']}\n")
            elif q:
                print("\n" + to_markdown(answer(q)) + "\n")
