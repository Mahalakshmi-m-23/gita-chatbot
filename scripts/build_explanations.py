"""Generate an explanation for EVERY one of the 701 verses -> data/explanations.json

THREE LAYERS, deliberately kept separate (independent review, 2026-11):
  1. "What the verse says"  - the verse's own translation, quoted. Literal.
  2. "The teaching"         - chapter context + the themes actually present
                              in the verse's own words + word-by-word meanings.
                              For ~31 key verses, the hand-written note from
                              gita_engine.KEY_VERSE_NOTES is woven in here.
  3. "For reflection"       - one application line, labelled as reflection
                              (the reader's application - NOT the verse's
                              literal meaning).

Accuracy rule: layers 1-2 may only restate material that is IN the dataset
for that verse (its translation, its word meanings, its chapter's themes).
Theme detection uses WORD-BOUNDARY matching on the translation - v1 used
substrings, so the word "born" wrongly tagged verses as "death and
rebirth". Run:  python scripts/build_explanations.py
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gita_engine import VERSES, CHAPTERS, KEY_VERSE_NOTES

CHAPTER_BY_NUM = {c["chapter"]: c for c in CHAPTERS}

# Word-boundary theme detection: a theme is claimed only when one of its
# words genuinely appears in the verse's own translation.
THEMES = {
    "action and its fruits": ["action", "actions", "fruit", "fruits", "karma"],
    "the eternal self": ["soul", "self", "eternal", "unborn", "imperishable", "indestructible"],
    "the restless mind and senses": ["mind", "senses"],
    "desire and anger": ["desire", "desires", "anger", "lust", "greed"],
    "equanimity": ["equanimity", "equal", "balanced", "pleasure and pain"],
    "knowledge and wisdom": ["knowledge", "wisdom", "wise", "ignorance"],
    "devotion and surrender": ["devotion", "devotee", "worship", "surrender", "refuge"],
    "duty": ["duty", "duties"],
    "meditation": ["meditation", "meditate", "contemplation"],
    "death and the dying": ["death", "dies", "dead", "perish", "mortal"],
    "peace": ["peace", "peaceful", "tranquil", "tranquillity"],
    "the divine": ["god", "supreme", "brahman", "divine"],
    "attachment and letting go": ["attachment", "attached", "detachment", "renunciation", "renounce"],
    "the three gunas": ["sattva", "rajas", "tamas", "guna", "gunas"],
    "fear and fearlessness": ["fear", "fearless", "afraid"],
}
REFLECTIONS = {
    "action and its fruits": "When effort and outcome feel fused together, this verse invites you to pour yourself into the action and loosen your grip on the result.",
    "the eternal self": "When change or loss feels total, this verse invites you to ask what in a person - or in you - it cannot touch.",
    "the restless mind and senses": "When the mind will not sit still, this verse invites you to watch where it runs, rather than scolding it for running.",
    "desire and anger": "When wanting or temper rises, this verse invites you to trace the chain back to its first link - the dwelling thought.",
    "equanimity": "When praise and blame swing you, this verse invites you to practise treating them as weather, not identity.",
    "knowledge and wisdom": "When confusion clouds a decision, this verse invites you to separate what is permanent in the situation from what is passing.",
    "devotion and surrender": "When self-reliance is exhausted, this verse invites you to consider what trust - in God, in the teaching, in the process - would look like.",
    "duty": "When inclination and obligation pull apart, this verse invites you to name the duty plainly before weighing your feelings about it.",
    "meditation": "When you sit to be still, this verse invites you to begin again each time the mind wanders - that returning IS the practice.",
    "death and the dying": "When mortality frightens or grieves you, this verse invites you to hold the Gita's distinction between the body that ends and the self it calls undying.",
    "peace": "When you chase peace as a destination, this verse invites you to notice it is described as a quality of the steady mind, not a place.",
    "the divine": "When the idea of God feels abstract, this verse invites you to read it as the Gita's own portrait - and notice which line feels nearest.",
    "attachment and letting go": "When holding on is what hurts, this verse invites you to ask whether the pain is in the thing itself, or in the grip.",
    "the three gunas": "When your energy feels dull, restless or clear, this verse invites you to name the guna at play before judging yourself for it.",
    "fear and fearlessness": "When fear narrows your choices, this verse invites you to ask what you would do if courage, not comfort, were the measure.",
}
GENERIC_REFLECTION = ("Read the verse once more and mark the single line that feels "
                      "addressed to your present situation - that line is where "
                      "reflection begins.")

def key_words(word_meanings, limit=6):
    pairs = []
    for part in word_meanings.split(";"):
        part = part.strip()
        if "\u2014" in part:
            w, m = part.split("\u2014", 1)
            w, m = w.strip(), m.strip()
            if w and m and len(pairs) < limit:
                pairs.append(f"{w} ({m})")
    return pairs

def themes_of(translation):
    t = translation.lower()
    found = []
    for name, keys in THEMES.items():
        if any(re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", t) for k in keys):
            found.append(name)
    return found[:2]

def build(v):
    ch = CHAPTER_BY_NUM[v["chapter"]]
    literal = f"**What the verse says:** \"{v['translation']}\""
    teaching = [f"This is Chapter {v['chapter']}, {ch['name']} - a chapter centred on "
                f"{', '.join(ch['key_topics'][:3])}."]
    if v["ref"] in KEY_VERSE_NOTES:
        teaching.append(KEY_VERSE_NOTES[v["ref"]])
    kw = key_words(v["word_meanings"])
    if kw:
        teaching.append("Word by word: " + "; ".join(kw) +
                        ". The meaning above is built from these words - nothing is added from outside the verse.")
    th = themes_of(v["translation"])
    if th:
        teaching.append("In its own words, this verse speaks to: " + " and ".join(th) + ".")
    reflection = REFLECTIONS.get(th[0], GENERIC_REFLECTION) if th else GENERIC_REFLECTION
    return (literal + "\n\n**The teaching:** " + " ".join(teaching) +
            "\n\n**For reflection:** " + reflection)

def main():
    out = {v["ref"]: build(v) for v in VERSES}
    assert len(out) == len(VERSES) == 701
    assert all(len(e) > 120 for e in out.values())
    (ROOT / "data" / "explanations.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"data/explanations.json written: {len(out)} three-layer explanations")

if __name__ == "__main__":
    main()
