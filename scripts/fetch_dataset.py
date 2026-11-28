"""Download the open Bhagavad Gita dataset (github.com/gita/gita, the data
behind BhagavadGita.io) and build data/verses.json + data/chapters.json.

English translation used: Swami Sivananda. Hindi: Swami Ramsukhdas.
Run once:  python scripts/fetch_dataset.py
The app itself works offline from the built JSON files.
"""
import json, re, urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/gita/gita/main/data/"
ROOT = Path(__file__).resolve().parent.parent

CHAPTERS = [
    (1, "Arjuna Vishada Yoga", "The Yoga of Arjuna's Dejection", "Arjuna, seeing his own teachers and relatives arrayed for battle, is overwhelmed by grief and drops his bow. This chapter sets up the whole dialogue: even a capable person can be paralysed by attachment and confusion.", ["grief", "confusion", "attachment", "duty"]),
    (2, "Sankhya Yoga", "The Yoga of Knowledge", "Krishna begins teaching: the soul is eternal, the body temporary; do your duty without attachment to results (2.47), and cultivate a steady, balanced mind (Sthitaprajna). The most-quoted chapter of the Gita.", ["soul", "karma yoga", "equanimity", "results", "steady mind", "death"]),
    (3, "Karma Yoga", "The Yoga of Action", "Why action is unavoidable and how selfless action, performed as an offering without selfish desire, purifies the mind. Desire and anger are named as the great inner enemies (3.37).", ["action", "selfless work", "desire", "anger", "duty"]),
    (4, "Jnana Karma Sannyasa Yoga", "The Yoga of Knowledge and Renunciation of Action", "Krishna explains divine incarnation, the nature of true knowledge, and how knowledge burns past karma. 'There is nothing as purifying as knowledge' (4.38).", ["knowledge", "faith", "incarnation", "wisdom"]),
    (5, "Karma Sannyasa Yoga", "The Yoga of Renunciation", "Renunciation and action compared: the true renouncer acts without attachment, remaining untouched like a lotus leaf in water. Equality of vision and inner peace are emphasised.", ["renunciation", "peace", "equality", "detachment"]),
    (6, "Dhyana Yoga", "The Yoga of Meditation", "The practical chapter on meditation and mind control: the mind can be one's friend or enemy (6.6), it is restless but can be trained by practice and detachment (6.35).", ["meditation", "mind control", "concentration", "discipline", "practice"]),
    (7, "Jnana Vijnana Yoga", "The Yoga of Knowledge and Wisdom", "Krishna reveals his higher and lower natures, and how the divine is the thread on which everything is strung. Four kinds of people turn to God.", ["knowledge", "devotion", "nature", "divine"]),
    (8, "Akshara Brahma Yoga", "The Yoga of the Imperishable Brahman", "What happens at the time of death, and how one's last thought shapes the next state. Constant remembrance is the practice Krishna recommends.", ["death", "remembrance", "imperishable", "liberation"]),
    (9, "Raja Vidya Raja Guhya Yoga", "The Yoga of Royal Knowledge and Royal Secret", "The most confidential knowledge: sincere devotion, however simple the offering, reaches the divine (9.26). God sustains all beings yet remains unattached.", ["devotion", "faith", "offering", "secret knowledge"]),
    (10, "Vibhuti Yoga", "The Yoga of Divine Glories", "Arjuna asks to hear Krishna's divine manifestations: 'whatever being is glorious, prosperous or powerful, know it to be a spark of My splendour' (10.41).", ["glory", "divine manifestations", "wonder"]),
    (11, "Vishvarupa Darshana Yoga", "The Yoga of the Vision of the Universal Form", "Krishna grants Arjuna divine sight and shows the cosmic form - all beings, time and death contained in one vision. Awe gives way to a return to the gentle human form.", ["universal form", "awe", "time", "vision"]),
    (12, "Bhakti Yoga", "The Yoga of Devotion", "The qualities of a true devotee: free from hatred, friendly and compassionate, equal in pleasure and pain, forgiving and content (12.13-19). One of the most loved chapters.", ["devotion", "compassion", "forgiveness", "contentment", "kindness"]),
    (13, "Kshetra Kshetrajna Vibhaga Yoga", "The Yoga of the Field and the Knower of the Field", "The body is the 'field', the soul its 'knower'. True knowledge is marked by humility, non-violence, tolerance, simplicity and self-control (13.7-11).", ["body", "soul", "humility", "self-knowledge"]),
    (14, "Gunatraya Vibhaga Yoga", "The Yoga of the Three Gunas", "Sattva (clarity), Rajas (activity/passions) and Tamas (inertia) bind the soul in different ways. Knowing them, one can rise above them.", ["gunas", "sattva", "rajas", "tamas", "qualities of nature"]),
    (15, "Purushottama Yoga", "The Yoga of the Supreme Person", "The upside-down Ashvattha tree of worldly life, to be cut with the axe of detachment. Krishna as the Supreme Person beyond both the perishable and imperishable.", ["detachment", "supreme", "world tree", "liberation"]),
    (16, "Daivasura Sampad Vibhaga Yoga", "The Yoga of Divine and Demoniac Natures", "Two kinds of character: divine qualities begin with fearlessness, purity and non-violence (16.1-3); the demoniac path is marked by arrogance, anger and lust, called the three gates to darkness (16.21).", ["fearlessness", "character", "anger", "lust", "greed", "virtue"]),
    (17, "Shraddhatraya Vibhaga Yoga", "The Yoga of the Threefold Faith", "Faith, food, sacrifice, austerity and charity each take sattvic, rajasic and tamasic forms. 'A person is what their faith is' (17.3).", ["faith", "food", "charity", "austerity"]),
    (18, "Moksha Sannyasa Yoga", "The Yoga of Liberation through Renunciation", "The grand summary: do your own duty rather than another's (18.47), act and surrender the results, and Arjuna's closing words - 'my delusion is destroyed' (18.73).", ["duty", "surrender", "liberation", "summary", "own work"]),
]

# Two records in the upstream dataset have corrupted transliteration fields
# (Devanagari fragments inside them). Verified against the independent Vedic
# Scriptures dataset on 2026-10-31 and replaced with clean IAST.
TRANSLITERATION_FIXES = {
  "10.33": "akṣarāṇām akāro ’smi dvandvaḥ sāmāsikasya ca aham evākṣayaḥ kālo dhātāhaṁ viśvato-mukhaḥ",
  "11.19": "anādimadhyāntam anantavīryam anantabāhuṁ śaśisūryanetram paśyāmi tvāṁ dīptahutāśavaktraṁ svatejasā viśvam idaṁ tapantam",
}

def clean(s):
    return re.sub(r"\s+", " ", (s or "")).strip()

def main():
    verses_raw = json.loads(urllib.request.urlopen(BASE + "verse.json").read())
    trans_raw = json.loads(urllib.request.urlopen(BASE + "translation.json").read())
    en, hi = {}, {}
    for t in trans_raw:
        if t["authorName"] == "Swami Sivananda":
            en[t["verse_id"]] = clean(t["description"])
        if t["authorName"] == "Swami Ramsukhdas":
            hi[t["verse_id"]] = clean(re.sub(r"।।[0-9.]+।।", "", t["description"]))
    out = []
    for v in verses_raw:
        out.append({
            "id": v["id"],
            "chapter": v["chapter_number"],
            "verse": v["verse_number"],
            "ref": f"{v['chapter_number']}.{v['verse_number']}",
            "sanskrit": clean(v["text"]),
            "transliteration": TRANSLITERATION_FIXES.get(f"{v['chapter_number']}.{v['verse_number']}", clean(v["transliteration"])),
            "word_meanings": clean(v.get("word_meanings", "")),
            "translation": en.get(v["id"], ""),
            "translation_hi": hi.get(v["id"], ""),
        })
    (ROOT / "data" / "verses.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    chapters = [{"chapter": n, "name": name, "meaning": meaning, "summary": summary,
                 "key_topics": topics, "verses_count": sum(1 for v in out if v["chapter"] == n)}
                for n, name, meaning, summary, topics in CHAPTERS]
    (ROOT / "data" / "chapters.json").write_text(json.dumps(chapters, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {len(out)} verses, {len(chapters)} chapters")

if __name__ == "__main__":
    main()
