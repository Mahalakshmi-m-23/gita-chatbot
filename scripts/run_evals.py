"""Periodic independent evaluation with regression tracking.

Runs eval_independent.py (the benchmark whose questions were written
independently of the topic map, so self-learning cannot game it) and
appends the result to data/learning/eval_history.jsonl. If the score
DROPS versus the previous recorded run, it prints a loud REGRESSION
warning and exits 1, so a scheduler/monitor can flag it; otherwise
exits 0. Schedule it weekly, and after any big learning change:

  python scripts/run_evals.py

Windows Task Scheduler (weekly, Sundays 08:00), run once in CMD:
  schtasks /create /tn "GITA Weekly Eval" /sc weekly /d SUN /st 08:00 ^
    /tr "python \\"C:\\\\path\\\\to\\\\GitaAI\\\\scripts\\\\run_evals.py\\""
"""
import json
import re
import subprocess
import sys
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HISTORY = ROOT / "data" / "learning" / "eval_history.jsonl"


def main():
    proc = subprocess.run([sys.executable, "eval_independent.py"],
                          cwd=ROOT, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    m = re.search(r"Independent evaluation: (\d+)/(\d+) = ([\d.]+)%", proc.stdout)
    if not m:
        print("Could not read the evaluation score - see output above.")
        return 2
    passed, total, pct = int(m.group(1)), int(m.group(2)), float(m.group(3))
    prev = None
    if HISTORY.exists():
        rows = [json.loads(l) for l in HISTORY.read_text(encoding="utf-8").splitlines() if l.strip()]
        prev = rows[-1] if rows else None
    rec = {"ts": datetime.datetime.now().isoformat(timespec="minutes"),
           "passed": passed, "total": total, "pct": pct}
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    if prev is None:
        print(f"Baseline recorded: {passed}/{total} = {pct}%.")
        return 0
    if pct < prev["pct"]:
        print(f"*** REGRESSION: score fell from {prev['pct']}% "
              f"({prev['ts']}) to {pct}%. Investigate recent learning "
              f"updates before trusting them. ***")
        return 1
    print(f"No regression: {pct}% (previous {prev['pct']}% on {prev['ts']}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
