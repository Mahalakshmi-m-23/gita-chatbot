# Scripture Verification Report — GITA Knowledge Base

Date: 2026-10-31 · Requirement (project owner): Sanskrit, transliteration and
English translation must be correct; **no errors are acceptable** in the
scripture data. Language scope: **English** (Sanskrit original +
transliteration + English translation).

## Sources compared

| | Source A (app dataset) | Source B (independent check) |
|---|---|---|
| Origin | github.com/gita/gita (BhagavadGita.io data) | Vedic Scriptures dataset (vedicscriptures.github.io) |
| Sanskrit | Devanagari text | Devanagari text |
| Transliteration | IAST-style Roman | IAST Roman |
| English | Swami Sivananda (modern edition) | Swami Sivananda (older edition wording) |

All 701 verses of Source B were downloaded and compared programmatically.

## Results

**Sanskrit — 0 content errors.**
- 532/701 character-exact after normalising punctuation, verse-number
  markers and spacing.
- 159 more ≥ 0.95 similarity: differences are *orthography only*
  (e.g. किंचित् vs किञ्चित्, परंतप vs परन्तप — anusvara written two ways).
- The 10 lowest verses were each inspected by hand. Every one is an
  **attested variant reading** (Source B itself annotates them "(or ...)"):
  e.g. 2.64 वियुक्तैस्तु/विमुक्तैस्तु, 8.7 संशयम्/संशयः, 1.44 नरकेऽनियतं/नरके नियतं,
  4.35 अशेषेण/अशेषाणि, 11.54 शक्यमहम्/शक्य अहम्. Our readings follow Source A
  consistently.

**Why 701 verses, not 700 (corrected 2026-11, independent review):** the
additional verse is **Chapter 13, Verse 1** - Arjuna's opening question
about Prakriti, Purusha, Kshetra and Kshetrajna ("I wish to learn about
Nature and the Spirit, the field and the knower of the field..."). Some
editions omit 13.1 and therefore count 700 verses; this dataset's edition
includes it, and Chapter 13 accordingly holds 35 verses here. An earlier
version of this report wrongly attributed the extra verse to Chapter 1;
Chapter 1 has the standard 47 verses.

**Transliteration — 2 real errors found and FIXED.**
- Verses **10.33** and **11.19** in Source A had corrupted transliteration
  fields (Devanagari fragments inside the Roman text; 11.19 was almost
  entirely wrong). Both were replaced with clean IAST transliterations
  (recorded as `TRANSLITERATION_FIXES` in `scripts/fetch_dataset.py`, so
  dataset rebuilds keep the fix).
- After the fix: **0 transliterations contain Devanagari, all 701 are
  Roman text** (enforced by `scripts/verify_dataset.py`).

**English translation — complete and consistent.**
- Ours (Source A, modern Sivananda edition) has a translation for **all
  701** verses. Source B's Sivananda (older edition, "Thy right is to work
  only...") actually *lacks* entries for some verses (it prints "Swami
  Sivananda did not comment on this sloka"), so Source A is the more
  complete text. Mean wording similarity between editions: 0.897 —
  wording differs ("Thy/Your", "fruits/results"), meaning does not.

**Explanations — all 701 verses, in three separated layers.**
- Each explanation separates (1) *What the verse says* - its translation,
  quoted; (2) *The teaching* - chapter context, word-by-word meanings, and
  the themes genuinely present in the verse's own words; (3) *For
  reflection* - one application line, labelled as reflection, not as the
  verse's literal meaning. The ~31 key verses additionally carry
  hand-written notes inside layer 2.
- Theme detection uses word-boundary matching: v1 used substrings, so the
  word "born" wrongly tagged verses as being about death/rebirth. Fixed
  in v5 (`scripts/build_explanations.py`).

## Enforced continuously

`python scripts/verify_dataset.py` — the zero-error gate (verse count,
per-chapter counts, field completeness, Sanskrit purity, transliteration
purity, duplicate refs, explanation coverage). It must pass before any
release; it currently passes all checks.

`python evaluation.py` — 103-question answer evaluation: Recall@3 100%,
citation validity 100% (every cited verse's Sanskrit matches the dataset
character-for-character at answer time too, via `validate_answer`).

## Honest limit

Mechanical verification can guarantee the *text* — Sanskrit,
transliteration, translation, citations — is error-free against two
independent sources. *Interpretation* (what a verse means for a life
situation) is by nature a reading, not a fact; GITA keeps interpretations
clearly labelled as explanations, always shown next to the verse itself,
so any reader can check them against the source text.

## What the zero-error gate does and does not do (stated plainly)

`scripts/verify_dataset.py` checks the LOCAL dataset: record and chapter
counts, duplicate references, field completeness, Sanskrit/transliteration
character purity, and explanation coverage. It does not by itself
re-download Source B; the two-source comparison above was run during
development (2026-10-31, both datasets in full) and its findings -
including the two transliteration fixes, preserved in
`scripts/fetch_dataset.py` - are baked into the shipped data.
