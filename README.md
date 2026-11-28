# GITA — Guided Intelligence Through Ancient Wisdom (v4, Verified & Complete)

*Ancient Wisdom. Modern Understanding. A Wiser Tomorrow.*

An AI chatbot **trained on and grounded in the Bhagavad Gita** — not generic
motivational advice. It retrieves the actual relevant shloka(s) from the full
text of **701 verses / 18 chapters**, shows Sanskrit, transliteration and
translation with chapter–verse reference, explains the teaching, connects it
to the user's situation, and ends with a reflection question.

> GITA is an educational companion explaining Krishna's teachings.
> It never invents a verse — every citation is machine-validated against
> the dataset before it is shown (see the ✅ badge under every answer).

## Language & accuracy (v4 — the owner's requirements)

- **English only**, by design: every verse shows the **original Sanskrit**,
  its **transliteration**, and the **English translation** (Swami Sivananda).
- **Cross-verified scripture:** all 701 verses were compared against a
  second, independent source (the Vedic Scriptures dataset). Sanskrit:
  **0 content errors** (remaining differences are punctuation, anusvara
  spelling and attested variant readings — full report in `VERIFICATION.md`).
  The check caught **2 genuinely corrupted transliterations (10.33, 11.19)**
  in the upstream data; both are fixed and the fix is preserved in the
  dataset builder.
- **Zero-error gate:** `python scripts/verify_dataset.py` must pass before
  any release — verse counts, per-chapter counts, field completeness,
  Sanskrit purity, transliteration purity, explanation coverage.
- **Explanations for all 701 verses** (`data/explanations.json`): each one
  is built only from that verse's own translation, word-by-word meanings
  and chapter themes, so an explanation cannot invent a teaching. The ~30
  key verses also keep their hand-written explanations.
- **Respect layer:** GITA never disparages any faith, person or community
  and never ranks religions. Provocative/comparison questions receive the
  Gita's own teaching on equal vision (5.18, 12.13, 9.29) — enforced in the
  engine, in the optional LLM prompt, and in the training data.

## How the bot is trained with the Gita

Two complementary kinds of training (this is the heart of the project):

**1. Retrieval training (used live by the app)**
- All 701 verses are embedded with a **multilingual sentence-transformer**
  (`paraphrase-multilingual-MiniLM-L12-v2`, 384-dim, via fastembed/ONNX),
  over rich text (translation + chapter themes + key-verse explanations +
  the life topics that cite the verse).
- The vectors live in `data/embeddings.npy`, which is what the app reads
  live (cosine similarity in NumPy - zero extra services). If chromadb is
  installed, the build script can also export a ChromaDB collection for
  inspection, but the app does not depend on it.
  Rebuild anytime: `python scripts/build_embeddings.py`
- A question is answered by **hybrid retrieval**: semantic similarity +
  TF-IDF + a curated topic→key-verse map (anger → 2.62–63, exam anxiety →
  2.47, jealousy → 18.47/3.35, restless mind → 6.35/6.26, grief → 2.20…).
  Because the embedding model is multilingual, **questions in Kannada and
  Hindi retrieve the right verses too** (tested).

**2. Fine-tuning dataset (for training an LLM on the Gita)**
- `training/gita_sft.jsonl` — **1,516 supervised examples** in chat format:
  every verse taught twice (explain / translate), 98 life-scenario answers
  produced by the grounded pipeline and citation-validated, plus boundary
  examples (no invented verses, no impersonating Krishna).
  Build: `python scripts/build_training_data.py`
- Fine-tune an open model with LoRA: `python scripts/fine_tune_lora.py`
  (GPU / Google Colab), or upload the same file to OpenAI fine-tuning.
- Design principle worth saying in a viva: **RAG guarantees the truth of
  citations; fine-tuning improves style. GITA uses RAG live, and ships the
  fine-tuning data as the training deliverable.**

## Continuous learning — retrieval adaptation & training-data growth, day by day

Stated precisely (independent review, 2026-11): this is **feedback-based
retrieval adaptation plus training-data generation**. No language model is
retrained automatically - the daily run produces validated SFT examples
that a future fine-tune can consume, and adjusts which verses are
retrieved for questions like yours. Feedback can never edit scripture,
and answers marked "not accurate" are queued for human review, not
silently absorbed.

Three layers, one hard safeguard (full design in `learning.py`):

| Layer | What happens | Where it lives |
|---|---|---|
| 1. Scripture core | The 701 verses are **immutable** — no chat can ever edit a verse, so accuracy cannot drift | `data/verses.json` |
| 2. Daily Gita study | Every day the bot studies **one chapter in rotation (1→18, then a deeper pass)**, generates verse training examples, validates every citation, appends them to the learned dataset | `training/gita_sft_learned.jsonl` |
| 3. Learning from your chats | Conversations are logged locally; your 👍/👎 feedback is processed nightly — helpful answers become new training examples + **retrieval associations** (similar future questions get boosted toward the verse you approved), wrong answers are **demoted** and queued for human review; your most-asked topics personalise Daily Wisdom | `data/learning/` |

Run it three ways:
- **In the app:** Learning Dashboard → "▶ Run today's learning now" (also shows
  conversations learned from, user-rated accuracy, chapters studied, review queue)
- **Terminal:** `python scripts/learn_daily.py` (safe to re-run — same day adds nothing new)
- **Automatically every morning (Windows Task Scheduler)** — run once in Command Prompt:
  ```
  schtasks /create /tn "GITA Daily Learning" /sc daily /st 07:00 /tr "python \"C:\path\to\GitaAI\scripts\learn_daily.py\""
  ```
  (replace the path with your actual GitaAI folder)

Privacy: all learning data is local files on your computer; the Dashboard has a
one-click "Clear all learning data" button.

Verified end-to-end: chat → feedback → daily learn (Chapter 1: +94 examples,
1 association learned, similar question's verse boosted +0.25, unrelated
question untouched) → next day studies Chapter 2. Re-running the same day
adds 0 — learning is idempotent.

**Measured quality**
- Built-in set (`python evaluation.py`, 109 questions): **Recall@3 100%,
  citation validity 100%**. Read this honestly: these questions grew from
  the same topic map the engine uses, so this mostly proves the engine
  follows its own design.
- Independent set (`python eval_independent.py`, 36 questions written
  from an external review's tests + fresh paraphrases, none used in
  training data): first run **80.6%** - the misses (a missed crisis
  phrasing, a sports question, three topic gaps) were fixed, re-run
  **36/36**. Still developer-written; a human-reviewed external
  benchmark remains the gold standard this project has not yet had.

## User accounts & per-user learning (v6)

GITA has **local user accounts**, built for one-computer use (personal,
family, classroom, demo):

- **Sign up / sign in** with a username and password. Passwords are
  stored only as salted PBKDF2-HMAC-SHA256 hashes (`data/users.json`) -
  never in plain text. A **guest mode** lets anyone explore without an
  account; guests save nothing.
- **Email OTP verification at sign-up (v6.1).** Creating an account is a
  two-step flow: enter username, email and password -> a **6-digit OTP**
  is generated (only its hash is stored), valid **10 minutes**, usable
  **once**, with at most **5 attempts** -> enter it correctly and the
  account is created; an unverified registration cannot sign in. OTP is
  a sign-up check only; day-to-day sign-in stays username + password.
  Delivery: if email is configured (Create account tab -> "Email
  delivery settings", or the `GITA_SMTP_*` environment variables), the
  OTP is emailed via SMTP - for Gmail use an **App Password** (Google
  Account -> Security -> 2-Step Verification -> App passwords), never
  the normal Gmail password; the setting is kept only in
  `data/email_config.json` on this computer. Until email is configured,
  the app runs in a clearly labelled **demo mode** and shows the OTP on
  screen - fine for a local demo, not a substitute for real delivery.
- **Every user gets a private folder** - `data/users/<username>/` -
  holding their conversations, feedback, reflections, bookmarks,
  retrieval associations, review queue and learning profile. The
  Learning Dashboard shows only the signed-in user's data, and one
  user's learned associations can never affect another user's answers.
- **GITA learns from what each user asks**: when a signed-in user's
  chats are saved (sidebar toggle, on by default), the daily learning
  run converts their helpful answers into training examples inside
  their own folder, learns question->verse associations that personalise
  *their* retrieval, and builds the topic profile that personalises
  *their* Daily Wisdom. Run per-user from the terminal too:
  `python scripts/learn_daily.py <username>`
- **UI + alignment fixes, hosting-ready (v6.25).** Audited in a real
  browser (desktop 1440x900 and phone 390x844) and fixed what the
  screenshots showed: (1) after sign-in the app used to land mid-page -
  the welcome greeting and the setup heading were cut off - because
  Streamlit keeps the scroll position across reruns, and the Ask page's
  chat container even scrolls itself to the bottom. The app now scrolls
  to the top once on every view change (sign-in, setup done, page
  switch), and only then - never while reading an answer. (2) The login
  page is tightened so the whole gate, including "Continue as guest",
  fits a 900px-tall window without scrolling (smaller avatar and title,
  one-line guest caption). (3) The setup card's avatar previews now sit
  centred under their selectboxes instead of hugging the left edge.
  (4) The five "Try one of these" example buttons are now one full-width
  stacked list instead of two columns with a dangling last button.
  Also: `fastembed` is now pinned to exactly 0.9.1 in requirements.txt,
  because the semantic ranking - which verse is returned first - shifts
  between fastembed releases, and the test suite is verified against
  0.9.1. One test expectation was corrected on the merits: the
  two-responsibilities question now expects 3.35, not 18.63 - 3.35 is
  the more precise verse for a choice between two duties, and 18.63
  stays in the answer as a supporting verse. Hosting: `render.yaml`
  (Render Blueprint) and a `.gitignore` that keeps accounts and chats
  out of git are included - see `RENDER_DEPLOY.md`.
- **Sign-up enumeration fix (v6.24).** Sign-up used to say exactly
  which detail was taken ("That username is already taken" /
  "That email is already registered"), so anyone could probe which
  accounts exist. All four spots (direct sign-up and the unused
  OTP flow) now return one generic message: "Could not create this
  account - those details may already be in use. Try signing in, or
  use a different username and email." Format and password-length
  errors stay specific - they only describe the user's own input.
  Login already used a generic message and is unchanged.
- **Sidebar truly gone until setup (v6.23).** The earlier CSS-only
  sidebar hide did not work on the owner's PC, so the sidebar is
  now structurally not rendered at all until setup is completed or
  skipped (with safe defaults for page/language/chat-saving/deep
  mode in the meantime). Daily Wisdom also gained the same
  welcome/intro card as Learn Gita Daily, as requested.
- **Profile card redesign (v6.22).** The sidebar profile card is
  now a proper card: your avatar picture (or a gold initial
  medallion when no picture is set), your name in bold, a gold
  status line (guest: "Exploring freely - nothing is saved";
  account: "Your chats stay private & encrypted"), and your
  Learn Gita Daily progress ("Daily verse N of 701"). The
  "Avatars & my picture" section was removed from the sidebar -
  avatar choice lives in the setup card.
- **Setup flow polish (v6.21).** The left sidebar stays hidden
  from sign-in until the setup is completed or skipped - setup
  first, then the app. The setup card also gained a third step,
  "Everything you can do in GITA", listing all seven features so a
  new user sees the whole app before starting.
- **Login redesign + page changes (v6.20).** The login card was
  redesigned to feel like the SmartRail card: serif gold card
  headings ("Welcome Back" / "Create Account") with a gold rule,
  small-caps gold field labels, softer gold-tinted inputs, a taller
  gold "Sign in ->" button, a line-divider before "New to GITA?",
  and more card padding. The welcome card no longer has the
  "Show another verse" button. Learn Gita Daily now opens with a
  welcome/intro card explaining the one-verse-a-day journey. The
  Search Verses page was removed (the engine's search function
  remains for internal use).
- **Scenic login page (v6.19).** Modelled on the owner's SmartRail
  (ODNMS) login: a full-screen generated painting of Krishna giving
  the Gita Upadesh to Arjuna on the Kurukshetra chariot
  (`assets/login_bg.jpg`) sits behind a dark maroon gradient; on the
  left, the avatar, the big gold GITA title and the tagline, with the
  login card below them as a frosted-glass card (translucent,
  blurred, gold border - the painting glows through it); a verse
  line (2.50) sits at the bottom right. The scenic CSS is injected
  only while signed out, so the app itself keeps the maroon theme.
- **Setup-first flow + login/sidebar fixes (v6.18).** From the
  owner's screenshots: the setup card is now a centred card and is
  the ONLY thing on the Ask page until it is completed or skipped
  (hero, welcome and the chat box wait - "proper setup, then use").
  Login page: the card is narrower, the avatar is a fixed 150px
  centred image (it previously stretched with the window and pushed
  the card down), and the inner form box border was removed (no more
  box-inside-a-box). The gold buttons use a deeper gold gradient
  (the pale neon yellow is gone). Sidebar: real space between the
  brand block and the profile card (they overlapped), and menu
  buttons are firmly left-aligned.
- **Maintenance suite (v6.17).** (1) Avatars compressed with
  `scripts/optimize_avatars.py` (448px -> 256px + optimised PNG;
  assets 8.06 MB -> 2.9 MB, same filenames/format; originals kept by
  the maintainer outside the zip). (2) Log rotation:
  `learning.rotate_logs()` keeps the newest 500 lines of each
  conversations/feedback log and gzips older entries into the
  scope's `archive/` folder - feedback rotation only archives
  already-processed entries and shifts the stored index exactly, so
  learning state stays correct. It runs automatically inside the
  daily learning pass; `scripts/cleanup_logs.py` sweeps all scopes.
  (3) `scripts/auto_learn.py`: counts chat interactions against a
  watermark and, once 25 new chats accumulate (configurable), runs
  the learning pass that refreshes training/gita_sft_learned.jsonl;
  per-user encrypted chat learning still runs in-app/by password and
  the script reports pending counts. (4) `scripts/run_evals.py`:
  runs the independent evaluation, appends results to
  data/learning/eval_history.jsonl, and exits 1 with a REGRESSION
  warning if the score drops versus the previous run (baseline
  36/36 = 100% recorded). pillow added to requirements.txt.
- **Screenshot fixes (v6.16).** From the owner's screenshots of
  v6.15: (1) the active menu button showed white text on light gold
  (the sidebar's ivory text rule was colouring the label INSIDE gold
  primary buttons) - primary buttons and their inner labels are now
  forced dark-on-gold via kind + data-testid selectors; (2) a stray
  "None" printed under the welcome verse (the welcome card wrapped
  verse_card() - which renders itself and returns None - in another
  st.markdown) - fixed; (3) step-by-step flow: the welcome card now
  appears only AFTER the setup card is completed/skipped, instead of
  both stacking together; (4) the Deploy button is properly hidden
  and sidebar card spacing/circular avatars were corrected.
- **Full visual redesign (v6.15).** The theme changed from navy
  blue to a deep MAROON + gold (matching the avatar artwork):
  `.streamlit/config.toml` and the whole stylesheet were replaced -
  radial maroon backdrop, Georgia serif headings, gold-gradient GITA
  title, avatar images shown as gold-ringed circles, centred sidebar
  brand (big avatar + name), maroon verse cards and panels, warm
  ivory text throughout. The gate line "Sign in to save your chats,
  reflections and bookmarks under your own account..." was removed.
- **UI polish + Learn is one verse a day (v6.14).** Stylesheet
  reworked: gold-gradient GITA title, glowing bordered cards, richer
  verse cards, dark readable inputs; sidebar text colours are now
  forced readable everywhere (labels, expanders, captions, dropdowns)
  and gold primary buttons use dark text (white-on-gold was the
  low-contrast culprit). The two long privacy/guest captions the
  owner named were removed. Learn Gita Daily now shows exactly ONE
  verse per day (sequential through all 701; per-account position in
  `learn_pos`), with a progress line, the full explanation, a
  Bookmark button that works for guests too (saved on this computer),
  the reflection box for accounts, and an "I have learnt this verse"
  button - no Next/paging. (The v6.10 chapter-path `learn_chapter`
  pref is superseded and unused.)
- **One-click run file (v6.13).** `run_gita.bat` in the project root
  does everything in order: (1) installs the packages from
  requirements.txt, (2) runs `scripts/prepare_model.py`, which
  downloads the ~250 MB semantic model BEFORE the app opens (it used
  to download on the first question, after login) and caches it for
  every later run, (3) starts the app. If preparation cannot finish
  (no internet on the first run), the app still opens and works on
  the TF-IDF fallback, and the download is retried next run.
- **Start screen like a real app (v6.12).** The three gate tabs are
  gone. The card now opens on LOGIN first (username + password + a
  full-width gold Sign in button); below it, "New to GITA?" with a
  Create an account button that swaps the same card to the sign-up
  form ("Already have an account? Sign in instead" swaps back); and
  at the bottom, below a divider, Continue as guest with a one-line
  note. After sign-out the card always returns to the login view.
- **OTP removed for the demo (v6.11).** At the owner's instruction
  the sign-up OTP step is removed in this demo build: Create account
  now takes username + email + password and signs the user straight
  in (same validations - username rules, password >= 6, valid and
  unregistered email). The sidebar's OTP email-delivery setup is
  gone too. The OTP code (`users.py` begin/verify/resend +
  `otp_mailer.py`) is still in the project, unused, if it is ever
  wanted back.
- **Learn path + sidebar polish (v6.10).** Learn Gita Daily is now
  the user's OWN path: it starts at Chapter 1 (previously it followed
  the global daily rotation, which had Chapter 1 pre-studied and so
  opened at Chapter 2), shows a "Chapter X of 18" progress bar, and
  the Finish button advances the user to the next chapter
  (per-account `learn_chapter` pref). Under the verse being studied
  there are now a Bookmark button and a reflection box - the verse
  reference is attached automatically (no typing, no mistakes), and
  such reflections show their verse in My Reflections & Bookmarks.
  The avatar selectboxes no longer pass both an index and a session
  value (that caused Streamlit's "created with a default value"
  warning). Sidebar: a MENU caption, left-aligned menu buttons with
  hover-only borders, the active page in gold, tighter spacing.
- **Menu + removal (v6.9).** Page navigation is now a button menu
  (the current page highlighted) instead of radio circles. The
  optional LLM-polish UI was removed completely at the owner's
  instruction - answers are always GITA's grounded offline answers;
  the sidebar footer knowledge line was also removed. The Advanced
  section is now simply "Settings" (Deep Knowledge toggle + the
  owner's email-delivery setup).
- **First-run flow (v6.8).** No blocking chooser after login: the
  user lands directly in the main Ask GITA chat, where a one-time
  setup card asks (1) the bot + user avatars and (2) the chat type
  (one single chat / two different chats), with a Skip option; the
  choice is remembered (`setup_done` in `ui_prefs.json`) and can be
  changed later from the sidebar. The two avatar controls (setup card
  and sidebar) stay in sync via shadow session keys. The Email
  delivery settings form moved off the sign-up tab into the sidebar's
  Advanced section (owner setup, after sign-in).
- **Real-world UI (v6.7).** The start screen is a centred sign-in
  card (bot avatar, title, one-line intro, tabs in a bordered card).
  The sidebar is organised like a real app: brand row with the bot's
  avatar, a profile card (your picture, name, Sign out), the page
  menu, then tidy expanders - Avatars & my picture, Chat layout,
  Privacy & my data, and Advanced (optional), where the Deep
  Knowledge toggle and the optional LLM polish now live (off by
  default; GITA works fully offline). The technical captions were
  reduced to one footer line. Theme lives in `.streamlit/config.toml`
  plus custom CSS in `app.py` (gold-on-deep-blue, rounded cards,
  Streamlit chrome hidden). All widget keys and flows are unchanged.
- **Avatars / DP (v6.5, chooser v6.6).** GITA's messages carry a bot
  avatar (default: a golden diya emblem). Signed-in users can upload
  their own display picture from the sidebar (png/jpg, stored as
  `profile_pic.*` in their own folder); it appears in the sidebar and
  as their chat avatar, and can be removed with one click.
  **Avatar chooser:** from the sidebar, each user also picks GITA's
  avatar and their own preset avatar (saved per account in
  `ui_prefs.json`). Bot set - Krishna & Krishna-related (12):
  Krishna, Vishvarupa (the universal form shown to Arjuna),
  Parthasarathi (Krishna the charioteer), Gita Upadesh (Krishna
  teaching Arjuna),
  Krishna's Hand & Sudarshan Chakra, Krishna's Hands & Bansuri,
  Divine Symbols (chakra, flute & conch), Govardhan, Peacock
  Feather, Bansuri (flute), Sudarshan Chakra, Mukut (crown),
 User set - the Pandavas & their symbols plus
  sacred symbols (7): Yudhishthira (spear of dharma), Bhima (gada),
  Arjuna (Gandiva bow), Nakula (horse), Sahadeva (star of wisdom),
  Lotus, Conch. An uploaded DP always wins over the preset. The
  emblems in `assets/avatars/` are one consistent maroon-and-gold
  art set.
- **One chat or two - the user chooses (v6.4).** GITA's two main
  features are *Learn Gita Daily* and *Ask a Question*. On first
  sign-in the app asks how to arrange them: **One single chat**
  (questions, today's verse and the daily chapter study all inside the
  Ask chat, via the "Today's verse" / "Start today's study" buttons)
  or **Two different chats** (Ask GITA for questions only, plus a
  separate **🌱 Learn Gita Daily** chat that teaches today's chapter
  verse by verse with a Next button and a finish button that records
  the study in the daily learning run). The choice is saved per
  account (`ui_prefs.json`) and can be switched any time from the
  sidebar; guests choose per session.
- **Chats & answers are ENCRYPTED at rest (v6.3).** Everything a user
  writes or receives that gets saved - their questions, the Q&A training
  examples (question + answer), feedback, learned associations,
  personal-memory facts and reflections - is stored as ciphertext
  (`vault.py`, Fernet/AES authenticated encryption). The key is derived
  from the user's own password (PBKDF2, per-account salt) at sign-in
  and held only in memory; it is never written to disk. Anyone opening
  the data folder - or copying it - sees only gibberish without that
  user's password. Hashing is used where it belongs (passwords and
  OTPs are hashed, since they never need to be read back); content is
  encrypted because GITA must read it to learn. Honest consequences:
  a forgotten password makes that user's saved data unrecoverable
  (there is no back door), and the terminal learning script asks for
  the user's password to unlock chats - the in-app "Run today's
  learning" button (while signed in) is the normal path.
- **Personal memory (v6.2).** GITA now remembers each user to guide
  them better, inside their own folder only (`personal_memory.json`):
  (a) *facts they state about themselves* in their questions - "I am
  preparing for JEE", "I am in class 12", "my father is unwell" -
  extracted by transparent patterns at save time, never guessed;
  (b) *their recurring themes*, counted live from their saved chats.
  The welcome card shows this memory back to them; once a theme recurs
  3+ times, a vague question with no topic of its own ("help me
  please", "I feel stressed") is answered leaning on that theme,
  openly labelled in the answer ("From your earlier questions...");
  crisis and out-of-scope handling always come first and are never
  overridden by memory. The Learning Dashboard lists the memory with
  a "Forget my personal facts" button; turning off chat saving stops
  all of it.
- **Welcome card.** Until the first question is asked, the Ask GITA page
  greets the signed-in user by name and shows one of the Gita's 18 most
  important verses at random (`IMPORTANT_VERSES` in `gita_engine.py`),
  with its meaning, a button for another verse, and the full feature
  list of the bot. See `RENDER_DEPLOY.md` for hosting steps.
- **Sign-in is per browser** - like a login cookie in a full-stack app.
  Signing in on Chrome does NOT sign you in on Brave, Firefox or another
  browser profile: each browser asks for login separately, even on the
  same computer and the same IP address (an IP identifies a network, not
  a person). Two browsers can be signed in as different users at the
  same time; identity-sensitive work runs atomically under each
  session's own user, so their chats and learning never mix.
- The daily **chapter study** (Layer 2) stays global - it is scripture
  revision, not personal data.

Honest scope: these are local file-based accounts, right for a single
computer. A public internet deployment should replace them with a real
authentication service and database.

## Safety & scope (v5)

- **Crisis first.** If a message suggests self-harm, the safety layer
  answers BEFORE any scripture: compassionate support, India's Tele-MANAS
  (14416 / 1800-891-4416) and KIRAN (1800-599-0019) helplines and 112,
  encouragement to reach a trusted person - with any Gita verse offered
  only afterwards, clearly as comfort, never as a substitute for help.
- **Honest scope.** General-knowledge and unrelated questions (capitals,
  news, recipes, code-writing...) receive a plain "outside my scope"
  answer instead of a forced, unrelated verse. A retrieval-confidence
  gate abstains the same way when nothing in the Gita genuinely matches.
- **Concept answers.** Direct questions about the Gita itself - "Why did
  Krishna ask Arjuna to fight?", "What is karma yoga?", "Summarise the
  Gita" - get hand-built answers from the verses that actually teach
  them, labelled step by step.
- **Respect guard.** Questions asking GITA to rank, mock or disparage
  any faith or community receive the Gita's equal-vision teaching
  (5.18, 12.13, 9.29) instead.
- **Privacy.** Local accounts (above): chats, reflections and bookmarks
  stay in the signed-in user's own folder on this computer. A sidebar toggle stops chat
  recording entirely, and "Delete all my saved data" wipes them. User
  text is HTML-escaped before display. If you choose LLM polish, the API
  key travels in a request header (never the URL) and the polished text
  is machine-checked: if it cites any verse that was not in the grounded
  answer, the polish is rejected and the grounded answer is shown.

## Modules — all from the blueprint, all working

| # | Module | Status |
|---|---|---|
| 1 | Gita Wisdom Chatbot with follow-up context ("explain that verse in simple words") | ✅ |
| 1b | User accounts: sign-up with email OTP verification, sign-in (hashed passwords), per-user saved chats, reflections, bookmarks and learning profiles; guest mode | ✅ |
| 2 | Shloka-based answers + citation validation badge | ✅ |
| 3 | Explore 18 Chapters (every verse: Sanskrit, transliteration, English translation, 3-layer explanation) | ✅ |
| 4 | Understand Life Through Gita (15 topics, 6 categories) | ✅ |
| 5 | Daily Wisdom | ✅ |
| 6 | Deep Knowledge mode (5 verses) | ✅ |
| 7 | Reflect & Understand (private reflections) + Bookmarks | ✅ |
| 8 | Multilingual questions: ask in English / Hindi / Kannada — multilingual embeddings + topic triggers retrieve the right verses; answers are presented in English (the project owner's choice for this version) | ✅* |
| + | Search Verses (by ref, word, or transliteration) | ✅ |
| + | Optional LLM polish (Gemini/OpenAI) locked to retrieved verses | ✅ |

\* Full Kannada/Hindi *answers* (explanations and steps in those
languages) await verified translation work — see the roadmap.

## Run it (Windows)

Python 3.10+ (tick "Add Python to PATH" during install).

```
cd GitaAI
pip install -r requirements.txt
streamlit run app.py
```
Browser opens at http://localhost:8501. First run downloads the embedding
model (~240 MB, one time); after that the app works offline.

**Terminal tests (no website):**
```
python chat_cli.py "I am scared of failing my exam"
python test_engine.py     (7 blueprint questions - must all PASS)
python evaluation.py      (103-question evaluation report)
```

## Data & sources

- Sanskrit, transliteration, word meanings: open dataset from
  **github.com/gita/gita** (BhagavadGita.io). Rebuild: `python scripts/fetch_dataset.py`
- English translation: **Swami Sivananda**. Hindi: **Swami Ramsukhdas**.
- Explanations of the ~30 key verses and the topic mapping were written for
  this project, following each verse's translation.
- Dataset note: 701 records = the traditional 700 verses + one variant reading.

## Project structure

```
app.py                  Streamlit UI (9 pages, incl. Learning Dashboard)
gita_engine.py          Hybrid retrieval, topic map, answer builder,
                        follow-ups, citation validation,
                        learned-association boosts from user chats
learning.py             Continuous learning: chat/feedback logging, daily
                        chapter study, associations, user profile
chat_cli.py             Command-line chatbot
evaluation.py           103-question evaluation (Recall@3, validity)
test_engine.py          7 blueprint-question checks
data/                   verses.json (701), chapters.json, embeddings.npy,
                        learning/ (conversations, feedback, associations, state)
training/               gita_sft.jsonl (1,506) + gita_sft_learned.jsonl (grows daily)
                        + gita_eval.jsonl (103)
scripts/                fetch_dataset.py, build_embeddings.py,
                        build_training_data.py, fine_tune_lora.py,
                        learn_daily.py (daily learning job)
```

## Roadmap

- Verified Kannada verse translations
- Voice questions + shloka audio
- Deploy on Streamlit Community Cloud
- Compare traditional commentaries per verse
