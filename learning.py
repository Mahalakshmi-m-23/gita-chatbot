"""
GITA Continuous Learning - how the bot improves day by day.

Three learning layers, with one hard safeguard:

  LAYER 1 - SCRIPTURE CORE (never changes from chats)
    The 701 verses, translations and key-verse explanations are verified
    data. No user chat can ever edit a verse. Accuracy is protected by
    design, not by hoping the model behaves.

  LAYER 2 - DAILY GITA STUDY (the bot 'studies' the Gita every day)
    Each day the system studies ONE chapter in rotation (1 -> 18 -> 1...):
    it generates verse-knowledge training examples for that chapter,
    validates every citation, and appends the new examples to
    training/gita_sft_learned.jsonl. Over 18 days the bot revises the
    entire Gita; the cycle then repeats at a deeper pass. This layer is
    shared by all users (it is scripture study, not personal data).

  LAYER 3 - LEARNING FROM EACH USER'S OWN CHATS (per-user, v6)
    With user accounts (users.py), every signed-in user's conversations,
    feedback, retrieval associations, review queue and profile live in
    THEIR OWN folder - data/users/<username>/ - and learning runs only
    over that user's data:
    - Conversations are logged locally per user, with the question,
      detected topic and cited verses. Local only.
    - Daily learning converts the user's helpful Q&A into training
      examples IN THE USER'S FOLDER (regenerated through the grounded
      pipeline and citation-validated, so a wrong answer can never teach
      a wrong verse), builds question->verse associations that BOOST
      retrieval for that user's similar future questions only, records
      'not accurate' pairs as blocked and queues them for review, and
      updates the user profile that personalises their Daily Wisdom.
    - Without an active user (terminal scripts), Layer 3 uses the legacy
      shared folder data/learning/ exactly as before.

Run it from the app (Learning Dashboard -> 'Run today's learning'),
from the terminal:  python scripts/learn_daily.py [username]
or automatically every day (Windows Task Scheduler - see README).
"""
import json, hashlib, datetime, uuid, re
from pathlib import Path

import vault   # per-user encryption (key derived from the user's password)
from collections import Counter

ROOT = Path(__file__).resolve().parent
LDIR = ROOT / "data" / "learning"
LDIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = LDIR / "learning_state.json"
LEARNED_SFT = ROOT / "training" / "gita_sft_learned.jsonl"

ACTIVE_USER = None


def set_active_user(username):
    """Point Layer-3 learning at one signed-in user's private folder."""
    global ACTIVE_USER
    ACTIVE_USER = (username or "").strip().lower() or None
    if ACTIVE_USER:
        _udir()
    return ACTIVE_USER


def active_user():
    return ACTIVE_USER


def _udir():
    from users import user_dir
    return user_dir(ACTIVE_USER)


def _conv_file():
    return _udir() / "conversations.jsonl" if ACTIVE_USER else LDIR / "conversations.jsonl"


def _feed_file():
    return _udir() / "feedback.jsonl" if ACTIVE_USER else LDIR / "feedback.jsonl"


def _assoc_file():
    return _udir() / "learned_associations.json" if ACTIVE_USER else LDIR / "learned_associations.json"


def _review_file():
    return _udir() / "review_queue.jsonl" if ACTIVE_USER else LDIR / "review_queue.jsonl"


def _chat_sft_file():
    return _udir() / "chat_examples.jsonl" if ACTIVE_USER else LEARNED_SFT


SYSTEM = ("You are GITA (Guided Intelligence Through Ancient Wisdom), an educational "
          "companion for the Bhagavad Gita. Answer only from the Bhagavad Gita. "
          "Always cite chapter and verse, show the Sanskrit, transliteration and "
          "English translation, explain simply, connect to the user's situation, "
          "end with a reflection. Never invent a verse. Never claim to be Krishna. "
          "Be respectful to every faith, person and community; never disparage anyone.")

# -------------------------------------------------- personal memory -----
# A per-user "what GITA remembers about you" store, in the user's own
# folder (data/users/<name>/personal_memory.json). Two parts:
#   * facts  - life context the user STATES about themselves in their
#              questions, extracted by transparent patterns below (never
#              guessed, never inferred from behaviour alone);
#   * themes - the topics their saved questions return to, counted live.
# Uses: the welcome card shows it back to the user; a vague question
# ("I feel lost") is answered leaning on their dominant theme; the
# Learning Dashboard lists it with a one-click clear. Nothing here ever
# leaves the user's folder or affects any other user.

_REL = r"(father|mother|dad|mom|wife|husband|son|daughter|brother|sister)"
_FACT_PATTERNS = [
    (re.compile(r"preparing for (?:my )?(jee|neet|upsc|ssc|gate|cat|board exams?|interviews?|placements?|entrance exams?)", re.I),
     lambda m: "Preparing for " + (m.group(1).upper() if len(m.group(1)) <= 4 else m.group(1).capitalize())),
    (re.compile(r"\bi am in (?:class|grade) (\d{1,2})\b", re.I),
     lambda m: f"Studying in class {m.group(1)}"),
    (re.compile(r"\bi am a (student|teacher|software engineer|engineer|developer|doctor|nurse|farmer|designer|manager|homemaker)\b", re.I),
     lambda m: "A " + m.group(1).lower()),
    (re.compile(r"\bi am (\d{1,2}) years old\b", re.I),
     lambda m: f"Age {m.group(1)}"),
    (re.compile(r"\bi work (?:in |during )?night shifts?\b", re.I),
     lambda m: "Works night shifts"),
    (re.compile(r"\b(lost my job|got fired|was laid off)\b", re.I),
     lambda m: "Recently lost a job"),
    (re.compile(r"\bmy " + _REL + r" is (unwell|sick|ill|in (?:the )?hospital|suffering)", re.I),
     lambda m: f"Your {m.group(1).lower()} is unwell"),
    (re.compile(r"\bmy " + _REL + r" (passed away|died|is no more)", re.I),
     lambda m: f"You recently lost your {m.group(1).lower()}"),
]

def extract_personal_facts(question):
    """Facts a user states about themselves in one question (display text)."""
    out = []
    for rx, fmt in _FACT_PATTERNS:
        m = rx.search(question or "")
        if m:
            t = fmt(m)
            if t not in out:
                out.append(t)
    return out

def _memory_file():
    return _udir() / "personal_memory.json" if ACTIVE_USER else LDIR / "personal_memory.json"

def _load_facts():
    f = _memory_file()
    if f.exists():
        try:
            raw = f.read_text(encoding="utf-8")
            if raw.lstrip().startswith("ENC1:"):
                raw = vault.dec_text(raw.strip())
                if raw is None:
                    return {}
            return json.loads(raw).get("facts", {})
        except Exception:
            return {}
    return {}

def _save_facts(facts):
    text = json.dumps({"facts": facts}, ensure_ascii=False, indent=1)
    if ACTIVE_USER:
        enc = vault.enc_text(text)
        if enc is not None:
            text = enc
    _memory_file().write_text(text, encoding="utf-8")

def note_personal_facts(question):
    """Record any self-stated facts from a question (called on every save)."""
    if not ACTIVE_USER:
        return []
    found = extract_personal_facts(question)
    if not found:
        return []
    facts = _load_facts()
    today = str(datetime.date.today())
    for t in found:
        rec = facts.get(t) or {"first_seen": today, "last_seen": today, "count": 0}
        rec["last_seen"] = today
        rec["count"] += 1
        facts[t] = rec
    _save_facts(facts)
    return found

def personal_memory(min_theme_count=3):
    """Live view for the ACTIVE user: stated facts + recurring themes."""
    facts = [{"text": t, **r} for t, r in _load_facts().items()]
    facts.sort(key=lambda f: (-f["count"], f["text"]))
    themes = Counter(c.get("topic") for c in _read_jsonl(_conv_file()) if c.get("topic"))
    ordered = themes.most_common()
    dominant = ordered[0][0] if ordered and ordered[0][1] >= min_theme_count else None
    return {"facts": facts, "themes": ordered, "dominant_topic": dominant}

def clear_personal_memory():
    """Forget the stated facts (chats and learning are kept)."""
    f = _memory_file()
    if f.exists():
        f.unlink()
    return True

# ------------------------------------------------------------ logging -----
def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")

def log_conversation(question, primary_ref, supporting_refs, topic_id, lang="en"):
    entry = {"id": uuid.uuid4().hex[:12], "ts": _now(), "question": _store_question(question),
             "primary_ref": primary_ref, "supporting_refs": supporting_refs,
             "topic": topic_id, "lang": lang}
    with open(_conv_file(), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    note_personal_facts(question)
    return entry["id"]

def log_feedback(question, primary_ref, helpful, note=""):
    entry = {"ts": _now(), "question": _store_question(question), "primary_ref": primary_ref,
             "helpful": bool(helpful), "note": note}
    with open(_feed_file(), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry

def _read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def _store_question(question):
    """What goes on disk for a user's question: ciphertext when this is a
    per-user file, plaintext only for the legacy global folder."""
    if not ACTIVE_USER:
        return question
    enc = vault.enc_text(question)
    return enc if enc is not None else ""

def _read_user_jsonl(path):
    """Read a per-user jsonl file, decrypting question fields. Entries
    that cannot be decrypted (locked / wrong key) come back with an
    empty question and are skipped by text-based learning."""
    out = []
    for e in _read_jsonl(path):
        if isinstance(e.get("question"), str):
            e["question"] = vault.dec_text(e["question"]) or ""
        out.append(e)
    return out

def _read_assoc_file(path):
    """Associations may be stored encrypted (per-user). Returns
    (assoc_dict, readable_bool)."""
    if not path.exists():
        return {"boosts": [], "blocked": []}, True
    raw = path.read_text(encoding="utf-8")
    if raw.lstrip().startswith("ENC1:"):
        dec = vault.dec_text(raw.strip())
        if dec is None:
            return {"boosts": [], "blocked": []}, False
        return json.loads(dec), True
    return json.loads(raw), True

# -------------------------------------------------------------- state -----
def _state():
    """Global study state (Layer 2) + legacy Layer-3 tracking when no
    user is active."""
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"chapters_studied": [], "study_pass": 1, "last_study_date": None,
            "processed_conversations": [], "processed_feedback": 0,
            "learned_examples": 0, "user_profile": {"topics": {}, "languages": {}},
            "days_learned": []}

def _save_state(s):
    STATE_FILE.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")

def _user_state():
    """Per-user Layer-3 tracking (processed ids, feedback count, profile)."""
    if not ACTIVE_USER:
        st = _state()
        return {"processed_conversations": st.get("processed_conversations", []),
                "processed_feedback": st.get("processed_feedback", 0),
                "topics": st.get("user_profile", {}).get("topics", {}),
                "languages": st.get("user_profile", {}).get("languages", {}),
                "chat_examples": 0}
    f = _udir() / "learn_state.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    return {"processed_conversations": [], "processed_feedback": 0,
            "topics": {}, "languages": {}, "chat_examples": 0}

def _save_user_state(us):
    if not ACTIVE_USER:
        st = _state()
        st["processed_conversations"] = us["processed_conversations"]
        st["processed_feedback"] = us["processed_feedback"]
        st["user_profile"] = {"topics": us["topics"], "languages": us["languages"]}
        _save_state(st)
        return
    (_udir() / "learn_state.json").write_text(
        json.dumps(us, ensure_ascii=False, indent=1), encoding="utf-8")

def _example_hash(user, assistant):
    return hashlib.sha256((user + "||" + assistant).encode()).hexdigest()[:16]

def _existing_hashes(path):
    seen = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                if line.startswith("ENC1:"):
                    line = vault.dec_text(line) or ""
                    if not line:
                        continue
                try:
                    r = json.loads(line)
                    seen.add(_example_hash(r["messages"][1]["content"], r["messages"][2]["content"]))
                except Exception:
                    continue
    return seen

def _append_examples(rows, seen, target, encrypt=False):
    added = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as f:
        for user, assistant, source in rows:
            h = _example_hash(user, assistant)
            if h in seen:
                continue
            seen.add(h)
            line = json.dumps({"messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant}],
                "source": source}, ensure_ascii=False)
            if encrypt:
                enc = vault.enc_text(line)
                if enc is not None:
                    line = enc
            f.write(line + "\n")
            added += 1
    return added

# ------------------------------------------------------- daily learning ---
def _archive_lines(scope_dir, stem, lines):
    """Append lines to the monthly gzip archive for one log file."""
    import gzip
    adir = scope_dir / "archive"
    adir.mkdir(parents=True, exist_ok=True)
    target = adir / f"{stem}-{datetime.date.today():%Y%m}.jsonl.gz"
    existing = []
    if target.exists():
        with gzip.open(target, "rt", encoding="utf-8") as fh:
            existing = [l for l in fh.read().splitlines() if l.strip()]
    with gzip.open(target, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(existing + list(lines)) + "\n")


def rotate_logs(keep=500):
    """Archive older learning-log entries so conversations.jsonl and
    feedback.jsonl never bloat: keeps the newest `keep` lines live and
    gzips the rest into <scope>/archive/. Safe for the pipeline:
    conversations are tracked by id (nothing is lost), and feedback is
    tracked by index, so only ALREADY-PROCESSED feedback entries are
    archived and the stored index shifts by exactly that count.
    Operates on the active user's scope, or the global one. Daily
    learning calls this automatically; scripts/cleanup_logs.py runs it
    for every scope at once."""
    scope = _udir() if ACTIVE_USER else LDIR
    out = {"scope": ACTIVE_USER or "global",
           "conversations_archived": 0, "feedback_archived": 0}
    conv = _conv_file()
    if conv.exists():
        lines = [l for l in conv.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) > keep:
            _archive_lines(scope, "conversations", lines[:-keep])
            conv.write_text("\n".join(lines[-keep:]) + "\n", encoding="utf-8")
            out["conversations_archived"] = len(lines) - keep
    feed = _feed_file()
    if feed.exists():
        lines = [l for l in feed.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) > keep:
            ustate = _user_state()
            dropped = min(len(lines) - keep,
                          int(ustate.get("processed_feedback", 0)))
            if dropped > 0:
                _archive_lines(scope, "feedback", lines[:dropped])
                feed.write_text("\n".join(lines[dropped:]) + "\n",
                                encoding="utf-8")
                ustate["processed_feedback"] = \
                    int(ustate["processed_feedback"]) - dropped
                _save_user_state(ustate)
                out["feedback_archived"] = dropped
    return out


def run_daily_learning(today=None):
    """One day of learning. Idempotent per date: running it twice on the
    same day adds nothing new. Returns a summary dict."""
    from gita_engine import (VERSES, CHAPTER_BY_NUM, explain_verse,
                             answer, to_markdown, validate_answer)
    today = today or datetime.date.today()
    state = _state()
    summary = {"date": str(today), "user": ACTIVE_USER, "chapter_studied": None,
               "study_examples": 0, "chat_examples": 0, "associations_learned": 0,
               "blocked_pairs": 0, "feedback_processed": 0,
               "conversations_processed": 0}

    # ---- Layer 2: today's chapter study (global, one chapter per day) ----
    if state["last_study_date"] != str(today):
        seen = _existing_hashes(LEARNED_SFT)
        studied = state["chapters_studied"]
        next_ch = next((c for c in range(1, 19) if c not in studied), None)
        if next_ch is None:                      # full Gita revised -> new pass
            state["study_pass"] += 1
            studied, next_ch = [], 1
        rows = []
        for v in [x for x in VERSES if x["chapter"] == next_ch]:
            ch = CHAPTER_BY_NUM[next_ch]
            base = (f"**Chapter {v['chapter']}, Verse {v['verse']} — {ch['name']}**\n\n"
                    f"Sanskrit: {v['sanskrit']}\n\nTransliteration: {v['transliteration']}\n\n"
                    f"Translation (Swami Sivananda): {v['translation']}")
            base += f"\n\nExplanation: {explain_verse(v)}"
            rows.append((f"Day-study revision: explain Bhagavad Gita chapter {next_ch} verse {v['verse']}.",
                         base, f"gita_study_pass{state['study_pass']}"))
            rows.append((f"Teach me verse {v['ref']} of the Bhagavad Gita (pass {state['study_pass']} revision).",
                         base, f"gita_study_pass{state['study_pass']}"))
        summary["study_examples"] = _append_examples(rows, seen, LEARNED_SFT)
        state["learned_examples"] += summary["study_examples"]
        studied.append(next_ch)
        state["chapters_studied"] = studied
        state["last_study_date"] = str(today)
        summary["chapter_studied"] = next_ch

    summary["rotation"] = rotate_logs()

    # ---- Layer 3: learn from the ACTIVE USER's conversations + feedback ----
    ustate = _user_state()
    convs = _read_user_jsonl(_conv_file())
    feedback = _read_user_jsonl(_feed_file())
    new_feedback = feedback[ustate["processed_feedback"]:]
    helpful_qs = {f["question"] for f in new_feedback if f["helpful"]}
    blocked = {(f["question"], f["primary_ref"]) for f in new_feedback if not f["helpful"]}

    assoc_file = _assoc_file()
    assoc, assoc_readable = _read_assoc_file(assoc_file)
    known_boosts = {(b["question"], b["ref"]) for b in assoc["boosts"]}
    known_blocked = {(b["question"], b["ref"]) for b in assoc["blocked"]}

    chat_rows = []
    profile_topics = Counter(ustate.get("topics", {}))
    profile_lang = Counter(ustate.get("languages", {}))
    processed = set(ustate.get("processed_conversations", []))
    for c in convs:
        if c["id"] in processed:
            continue
        processed.add(c["id"])
        summary["conversations_processed"] += 1
        if c.get("topic"):
            profile_topics[c["topic"]] += 1
        if c.get("lang"):
            profile_lang[c["lang"]] += 1
        if c["question"] in helpful_qs:
            a = answer(c["question"])                     # regenerate grounded
            ok, _ = validate_answer(a)
            if ok and a.get("primary") and a["primary"]["ref"] == c["primary_ref"]:
                chat_rows.append((c["question"], to_markdown(a), "user_chat_helpful"))
            key = (c["question"], c["primary_ref"])
            if key not in known_boosts:
                assoc["boosts"].append({"question": c["question"], "ref": c["primary_ref"],
                                        "weight": 0.35})
                known_boosts.add(key)
                summary["associations_learned"] += 1
    review_file = _review_file()
    for q, ref in blocked:
        if (q, ref) not in known_blocked:
            assoc["blocked"].append({"question": q, "ref": ref, "weight": -0.4})
            summary["blocked_pairs"] += 1
        with open(review_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": _now(), "question": _store_question(q), "wrong_ref": ref,
                                "status": "needs human review"}, ensure_ascii=False) + "\n")
    chat_target = _chat_sft_file()
    summary["chat_examples"] = _append_examples(
        chat_rows, _existing_hashes(chat_target), chat_target,
        encrypt=bool(ACTIVE_USER))
    if ACTIVE_USER:
        ustate["chat_examples"] = ustate.get("chat_examples", 0) + summary["chat_examples"]
    else:
        state["learned_examples"] += summary["chat_examples"]
    summary["feedback_processed"] = len(new_feedback)
    ustate["processed_feedback"] = len(feedback)
    ustate["processed_conversations"] = sorted(processed)
    for c in convs:
        note_personal_facts(c.get("question", ""))
    ustate["topics"] = dict(profile_topics)
    ustate["languages"] = dict(profile_lang)
    _save_user_state(ustate)
    if assoc_readable:
        assoc_text = json.dumps(assoc, ensure_ascii=False, indent=1)
        if ACTIVE_USER:
            enc = vault.enc_text(assoc_text)
            if enc is not None:
                assoc_text = enc
        assoc_file.write_text(assoc_text, encoding="utf-8")

    if str(today) not in state["days_learned"]:
        state["days_learned"].append(str(today))
    _save_state(state)
    summary["total_learned_examples"] = state["learned_examples"]
    summary["total_conversations"] = len(convs)
    summary["study_pass"] = state["study_pass"]
    summary["chapters_studied_count"] = len(state["chapters_studied"])
    return summary

# -------------------------------------------------------------- stats -----
def get_stats():
    state = _state()
    ustate = _user_state()
    convs = _read_jsonl(_conv_file())
    feedback = _read_jsonl(_feed_file())
    helpful = sum(1 for f in feedback if f["helpful"])
    assoc, _readable = _read_assoc_file(_assoc_file())
    return {
        "user": ACTIVE_USER,
        "conversations": len(convs), "feedback_total": len(feedback),
        "feedback_helpful": helpful,
        "helpful_ratio": (helpful / len(feedback)) if feedback else None,
        "learned_examples": state["learned_examples"],
        "chat_examples": ustate.get("chat_examples", 0),
        "associations": len(assoc["boosts"]), "blocked_pairs": len(assoc["blocked"]),
        "chapters_studied": state["chapters_studied"], "study_pass": state["study_pass"],
        "last_study_date": state["last_study_date"],
        "days_learned": state["days_learned"],
        "user_profile": {"topics": ustate.get("topics", {}),
                         "languages": ustate.get("languages", {})},
        "recent_conversations": convs[-10:][::-1],
        "review_queue": _read_user_jsonl(_review_file())[-10:][::-1],
    }

def next_chapter_focus():
    state = _state()
    studied = state["chapters_studied"]
    return next((c for c in range(1, 19) if c not in studied), 1)

def clear_learning_data():
    """Privacy control: wipe what the bot learned from the ACTIVE user.
    With no active user, wipes the legacy shared learning data. The Gita
    scripture core is untouched (it was never user data)."""
    if ACTIVE_USER:
        for name in ["conversations.jsonl", "feedback.jsonl",
                     "learned_associations.json", "review_queue.jsonl",
                     "learn_state.json", "chat_examples.jsonl"]:
            p = _udir() / name
            if p.exists():
                p.unlink()
        return True
    for p in [LDIR / "conversations.jsonl", LDIR / "feedback.jsonl",
              LDIR / "learned_associations.json", STATE_FILE,
              LDIR / "review_queue.jsonl", LEARNED_SFT]:
        if p.exists():
            p.unlink()
    return True

if __name__ == "__main__":
    print(run_daily_learning())
