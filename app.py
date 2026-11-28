"""
GITA - Guided Intelligence Through Ancient Wisdom  (v2, full version)
Streamlit app: hybrid semantic RAG chatbot (multilingual MiniLM embeddings +
TF-IDF + curated topic map, ChromaDB vector store), chapter explorer, daily
wisdom, life topics, verse search, bookmarks and
private reflections. The app language is English: every verse shows the
original Sanskrit, its transliteration, and the English translation.

Run:  streamlit run app.py
Fully functional offline (grounded template answers). Optional: a Gemini /
Answers are always the grounded offline ones.
"""
import json, datetime, html, threading, secrets, base64
from pathlib import Path
import streamlit as st

from gita_engine import (VERSES, CHAPTERS, BY_REF, CHAPTER_BY_NUM, TOPICS,
                         KEY_VERSE_NOTES, STRINGS, answer, answer_with_context, explain_verse,
                         to_markdown, daily_verse,
                         validate_answer, search_verses,
                         retrieval_mode, set_learn_dir, IMPORTANT_VERSES)
from learning import (log_conversation, log_feedback, run_daily_learning,
                      get_stats, next_chapter_focus, clear_learning_data,
                      personal_memory, clear_personal_memory,
                      set_active_user)

from users import (create_user, verify_user, user_dir as _user_dir,
                   ensure_encryption_salt, register_user)
import vault

st.set_page_config(page_title="GITA - Guided Intelligence Through Ancient Wisdom",
                   page_icon="🪔", layout="wide")

st.markdown("""
<style>
  .stApp { background: radial-gradient(1100px 560px at 50% -10%, #3d1b2d 0%, #170c12 62%); }
  h1, h2, h3 { color: #eec95f !important; font-family: Georgia, "Times New Roman", serif;
      letter-spacing: .02em; }
  #MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stAppDeployButton"], .stDeployButton { display: none !important; }
  header[data-testid="stHeader"] { background: transparent; }
  .block-container { padding-top: 2rem; }
  .hero { text-align: center; padding: .4rem 0 .2rem 0; }
  .hero .name { font-family: Georgia, "Times New Roman", serif; font-size: 3.6rem;
      letter-spacing: .3em; font-weight: 700;
      background: linear-gradient(180deg, #ffedb0 15%, #d4af37 90%);
      -webkit-background-clip: text; background-clip: text; color: transparent;
      filter: drop-shadow(0 3px 12px rgba(212,175,55,.35)); }
  .hero .tag { color: #ffd98a; font-style: italic; letter-spacing: .05em; }
  img { border-radius: 50%; }
  [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] { margin-top: 1rem !important; }
  [data-testid="stImage"] img { border-radius: 50% !important;
      border: 3px solid rgba(212,175,55,.9);
      box-shadow: 0 0 0 5px rgba(212,175,55,.14), 0 10px 26px rgba(0,0,0,.55); }
  .verse-card { background: linear-gradient(180deg, #2e1a26, #20101a);
      border: 1px solid rgba(212,175,55,.6); border-left: 4px solid #d4af37;
      border-radius: 14px; padding: 1rem 1.2rem; margin: .6rem 0;
      box-shadow: 0 8px 24px rgba(0,0,0,.45); }
  .sanskrit { font-size: 1.25rem; color: #ffd98a; line-height: 1.7;
      font-family: Georgia, "Times New Roman", serif; }
  .small { color: #cdb59d; font-size: .85rem; }
  [data-testid="stVerticalBlockBorderWrapper"] {
      border: 1px solid rgba(212,175,55,.55) !important; border-radius: 18px;
      background: linear-gradient(180deg, rgba(48,27,40,.94), rgba(21,10,17,.97));
      box-shadow: 0 16px 48px rgba(0,0,0,.55); }
  [data-testid="stChatMessage"] {
      border: 1px solid rgba(212,175,55,.22); border-radius: 14px;
      background: rgba(255,236,200,.03); padding: .35rem .6rem; }
  [data-testid="stChatInput"] textarea { border-radius: 12px; }
  [data-testid="stForm"] { border: none !important; padding: 0 !important;
      background: transparent !important; }
  [data-testid="stTextInput"] input { padding: .55rem .8rem; }
  img { display: block; margin-left: auto; margin-right: auto; }
  [data-testid="stImage"] { margin-left: auto !important; margin-right: auto !important; }
  [data-testid="stElementContainer"]:has([data-testid="stImage"]) { margin-left: auto !important; margin-right: auto !important; }
  .stButton button { border-radius: 10px; }
  button[kind="primary"], button[kind="primaryFormSubmit"],
  [data-testid="stBaseButton-primary"],
  [data-testid="stBaseButton-primaryFormSubmit"] {
      background: linear-gradient(180deg, #dcb84a, #b8860b) !important;
      color: #241703 !important; font-weight: 700; border: none;
      box-shadow: 0 3px 14px rgba(212,175,55,.4); }
  button[kind="primary"] p, button[kind="primaryFormSubmit"] p,
  [data-testid="stBaseButton-primary"] p,
  [data-testid="stBaseButton-primaryFormSubmit"] p {
      color: #241703 !important; font-weight: 700; }
  [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
      background: #1e0f18; color: #f7ecd2;
      border: 1px solid rgba(212,175,55,.4); border-radius: 10px; }
  /* ---------------- sidebar ---------------- */
  [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #351b2b 0%, #180b13 78%);
      border-right: 1px solid rgba(212,175,55,.5); color: #f7ecd2; }
  [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .45rem; }
  [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
  [data-testid="stSidebar"] label, [data-testid="stSidebar"] li,
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
      color: #f7ecd2; }
  [data-testid="stSidebar"] .small { color: #dcc7ac; }
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
      letter-spacing: .13em; font-size: .72rem; color: #eec95f !important; }
  [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
      color: #f7ecd2 !important; font-weight: 600; }
  [data-testid="stSidebar"] [data-testid="stExpander"] {
      background: rgba(255,240,210,.05);
      border: 1px solid rgba(212,175,55,.32); border-radius: 12px; }
  [data-testid="stSidebar"] [data-testid="stExpander"] summary p {
      color: #ffd98a !important; font-weight: 600; }
  [data-testid="stSidebar"] [data-testid="stTextInput"] input {
      background: #150a10; color: #f7ecd2; }
  [data-testid="stSidebar"] [data-baseweb="select"] > div {
      background: #150a10; color: #f7ecd2;
      border-color: rgba(212,175,55,.45); }
  [data-testid="stSidebar"] .stButton > button {
      justify-content: flex-start !important; text-align: left;
      padding: .5rem .85rem; border-radius: 10px; font-weight: 500; }
  [data-testid="stSidebar"] button[kind="secondary"] {
      background: transparent; border: 1px solid transparent; color: #f7ecd2; }
  [data-testid="stSidebar"] button[kind="secondary"]:hover {
      background: rgba(212,175,55,.16); border-color: rgba(212,175,55,.5);
      color: #ffd98a; }
  [data-testid="stSidebar"] button[kind="primary"] {
      justify-content: center; text-align: center; }
  [data-testid="stSidebar"] .stButton > button p { text-align: left; }
</style>""", unsafe_allow_html=True)

BASE = Path(__file__).parent

def _ufile(name):
    """Per-user file: everything a user saves lives in their own folder
    (data/users/<username>/), never in a file shared with other users."""
    return _user_dir(st.session_state.get("user") or "guest") / name

def _reflections_file():
    return _ufile("my_reflections.json")

def _bookmarks_file():
    return _ufile("my_bookmarks.json")

def _load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
    except Exception:
        return default

_AV_DIR = Path(__file__).resolve().parent / "assets" / "avatars"
BOT_AVATARS = {
    "Krishna": "bot_krishna.png",
    "Vishvarupa - The Universal Form": "bot_vishvarupa.png",
    "Parthasarathi - Krishna the Charioteer": "bot_charioteer.png",
    "Gita Upadesh - Krishna Teaching Arjuna": "bot_upadesh.png",
    "Krishna's Hand & Sudarshan Chakra": "bot_hand_chakra.png",
    "Krishna's Hands & Bansuri": "bot_hands_flute.png",
    "Divine Symbols - Chakra, Flute & Conch": "bot_divine_symbols.png",
    "Govardhan - The Lifted Mountain": "bot_govardhan.png",
    "Peacock Feather": "bot_peacock_feather.png",
    "Bansuri - Krishna's Flute": "bot_bansuri.png",
    "Sudarshan Chakra": "bot_chakra.png",
    "Mukut - The Crown": "bot_mukut.png",
}
USER_AVATARS = {
    "Yudhishthira - Spear of Dharma": "user_yudhishthira.png",
    "Bhima - Gada (Mace)": "user_bhima.png",
    "Arjuna - Gandiva Bow": "user_arjuna.png",
    "Nakula - The Horse": "user_nakula.png",
    "Sahadeva - Star of Wisdom": "user_sahadeva.png",
    "Lotus - Purity": "user_lotus.png",
    "Conch - Shankha": "user_conch.png",
}

def _prefs():
    if st.session_state.get("is_guest"):
        return st.session_state.setdefault("guest_prefs", {})
    return _load_json(_ufile("ui_prefs.json"), {})

def _save_pref(key, value):
    if st.session_state.get("is_guest"):
        st.session_state.setdefault("guest_prefs", {})[key] = value
        return
    prefs = _prefs()
    prefs[key] = value
    _ufile("ui_prefs.json").write_text(json.dumps(prefs), encoding="utf-8")

def _scroll_to_top_on_view_change():
    """Streamlit keeps the main pane's scroll position across reruns, so
    after the gate -> setup -> Ask transitions the user landed mid-page and
    missed the welcome greeting and the setup heading. When the view
    (user / setup done / page) changes, scroll the main pane to the top
    once - only on that transition render, never while the user is reading
    an answer or scrolling a long page."""
    import streamlit.components.v1 as _components
    _key = (st.session_state.get("user"), bool(_prefs().get("setup_done")),
            st.session_state.get("page"))
    if st.session_state.get("_last_view") != _key:
        st.session_state["_last_view"] = _key
        _components.html(
            "<script>(function(){"
            "function t(){var m=window.parent.document.querySelector('[data-testid=\"stMain\"], [data-testid=\"stAppScrollToBottomContainer\"]');"
            "if(m){m.scrollTop=0;} try{window.parent.scrollTo(0,0);}catch(e){}}"
            "t(); setTimeout(t,200); setTimeout(t,600);"
            "})();</script>", height=0)

def _bot_avatar():
    chosen = _prefs().get("bot_avatar")
    if chosen in BOT_AVATARS and (_AV_DIR / BOT_AVATARS[chosen]).exists():
        return str(_AV_DIR / BOT_AVATARS[chosen])
    return str(Path(__file__).resolve().parent / "assets" / "bot_avatar.png")

def _dp_path():
    """This user's display picture, if they uploaded one (any image type)."""
    for ext in ("png", "jpg", "jpeg"):
        f = _ufile(f"profile_pic.{ext}")
        if f.exists():
            return f
    return None

def _user_avatar():
    dp = None if st.session_state.get("is_guest") else _dp_path()
    if dp:
        return str(dp)
    chosen = _prefs().get("user_avatar")
    if chosen in USER_AVATARS and (_AV_DIR / USER_AVATARS[chosen]).exists():
        return str(_AV_DIR / USER_AVATARS[chosen])
    return "\U0001F464"

def verse_card(v, lang="en", note=None):
    ch = CHAPTER_BY_NUM[v["chapter"]]
    translation = v["translation_hi"] if (lang == "hi" and v.get("translation_hi")) else v["translation"]
    st.markdown(f"""<div class="verse-card">
      <div class="small">Chapter {v['chapter']} · Verse {v['verse']} — {ch['name']} · Ref {v['ref']}</div>
      <div class="sanskrit">{v['sanskrit']}</div>
      <div class="small"><i>{v['transliteration']}</i></div>
      <div style="color:#f3e9cf; margin-top:.4rem;">{translation}</div>
    </div>""", unsafe_allow_html=True)
    if note:
        st.markdown(note)

def render_answer(a, lang="en", body=True):
    s = STRINGS[lang]
    if a.get("crisis"):
        st.error("If you may act on these thoughts, please call Tele-MANAS "
                 "14416 / 1800-891-4416 (free, 24x7) or emergency 112 now - "
                 "and tell a person near you.")
    if a.get("abstain") or not a.get("primary"):
        st.markdown(f"#### Understanding your question\n{a['understanding']}")
        st.markdown("#### You could ask")
        for step in a["steps"]:
            st.markdown(f"- {step}")
        st.markdown(f"#### {s['reflection']}\n*{a['reflection']}*")
        return
    if not body:
        # LLM polish already showed the full text: show only the verse card,
        # its validation and the bookmark button (no duplicated answer).
        st.markdown(f"#### {s['teaching']}")
        verse_card(a["primary"], lang=lang)
        ok, _ = validate_answer(a)
        if ok:
            st.success(f"✅ {s['validated']}: " +
                       ", ".join([a['primary']['ref']] + [v['ref'] for v in a['supporting']]))
        if not st.session_state.get("is_guest") and st.button(f"⭐ Bookmark verse {a['primary']['ref']}", key="bm_" + a['primary']['ref'] + str(id(a))):
            marks = _load_json(_bookmarks_file(), [])
            if a["primary"]["ref"] not in marks:
                marks.append(a["primary"]["ref"])
                _bookmarks_file().write_text(json.dumps(marks, indent=1), encoding="utf-8")
            st.toast(f"Bookmarked {a['primary']['ref']}")
        return
    st.markdown(f"#### {s['understanding']}\n{a['understanding']}")
    st.markdown(f"#### {s['teaching']}")
    verse_card(a["primary"], lang=lang)
    st.markdown(f"#### {s['explanation']}\n{a['explanation']}")
    if a["steps"]:
        st.markdown(f"#### {s['practical']}")
        for step in a["steps"]:
            st.markdown(f"- {step}")
    if a["supporting"]:
        st.markdown(f"#### {s['supporting']}")
        for v in a["supporting"]:
            with st.expander(f"Verse {v['ref']} — {CHAPTER_BY_NUM[v['chapter']]['name']}"):
                verse_card(v, lang=lang)
    st.markdown(f"#### {s['reflection']}\n*{a['reflection']}*")
    ok, _ = validate_answer(a)
    if ok:
        st.success(f"✅ {s['validated']}: " +
                   ", ".join([a['primary']['ref']] + [v['ref'] for v in a['supporting']]))
    st.caption("GITA is an educational companion explaining the Bhagavad Gita's teachings. "
               "It is not Krishna, and its explanations are study aids, not religious authority. "
               "It presents these teachings respectfully, without disparaging any faith, "
               "person or community.")
    if not st.session_state.get("is_guest") and st.button(f"⭐ Bookmark verse {a['primary']['ref']}", key="bm_" + a['primary']['ref'] + str(id(a))):
        marks = _load_json(_bookmarks_file(), [])
        if a["primary"]["ref"] not in marks:
            marks.append(a["primary"]["ref"])
            _bookmarks_file().write_text(json.dumps(marks, indent=1), encoding="utf-8")
        st.toast(f"Bookmarked {a['primary']['ref']}")


# ---------------------------------------------------------- sign-in -----
def _sign_in(username):
    st.session_state.user = username
    st.session_state.is_guest = (username == "guest")
    set_active_user(username)
    set_learn_dir(_user_dir(username))
    st.session_state.history = []
    st.session_state.last_answer = None


def _gate_bg_css() -> str:
    """Scenic gate: full-screen Gita Upadesh painting + glass login card.
    Injected only while signed out (SmartRail-style login page)."""
    bg = BASE / "assets" / "login_bg.jpg"
    if not bg.exists():
        return ""
    b64 = base64.b64encode(bg.read_bytes()).decode()
    return (
        "<style>"
        ".stApp { background: linear-gradient(90deg, rgba(19,8,13,.90) 0%, "
        "rgba(19,8,13,.62) 46%, rgba(19,8,13,.30) 100%), "
        'url("data:image/jpeg;base64,' + b64 + '") center / cover fixed no-repeat !important; }'
        "[data-testid=\"stVerticalBlockBorderWrapper\"] { "
        "background: rgba(22,10,16,.60) !important; "
        "backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); "
        "border: 1px solid rgba(212,175,55,.55) !important; "
        "box-shadow: 0 24px 60px rgba(0,0,0,.55); }"
        "[data-testid=\"stImage\"] img { margin-left: 0 !important; }"
        "[data-testid=\"stImage\"] { margin-left: 0 !important; }"
        "[data-testid=\"stElementContainer\"]:has([data-testid=\"stImage\"]) { margin-left: 0 !important; margin-right: 0 !important; }"
        ".block-container { padding-top: 1vh; }"
        "[data-testid=\"stWidgetLabel\"] p { text-transform: uppercase; "
        "letter-spacing: .14em; font-size: .75rem !important; "
        "color: #ffd98a !important; font-weight: 600; }"
        "[data-testid=\"stTextInput\"] [data-baseweb=\"input\"] { "
        "background-color: rgba(255,240,200,.07) !important; "
        "border-color: rgba(212,175,55,.5) !important; }"
        "[data-testid=\"stVerticalBlockBorderWrapper\"] { padding: .5rem .7rem; }"
        ".stButton button, .stFormSubmitButton button { padding-top: .5rem !important; "
        "padding-bottom: .5rem !important; }"
        "</style>"
    )


if not st.session_state.get("user"):
    st.markdown(_gate_bg_css(), unsafe_allow_html=True)
    _l, _r = st.columns([1, 1.45], gap="large")
    with _l:
        st.markdown("<div style='height:0vh'></div>", unsafe_allow_html=True)
        st.image(str(BASE / "assets" / "bot_avatar.png"), width=60)
        st.markdown('<div style="text-align:left"><div style="font-family:Georgia,serif;font-size:2.8rem;letter-spacing:.22em;color:#f3d27a;font-weight:700;text-shadow:0 4px 26px rgba(0,0,0,.75)">GITA</div><div style="color:#ffd98a;font-style:italic;font-size:1.05rem;text-shadow:0 2px 10px rgba(0,0,0,.8)">Ancient Wisdom. Modern Understanding.</div><p style="color:#f7ecd2;max-width:34rem;margin-top:.5rem;text-shadow:0 2px 10px rgba(0,0,0,.85)">Guidance from the Bhagavad Gita for exams, anger, fear, duty and purpose - grounded in the actual verses, with Sanskrit, transliteration and meaning.</p></div>', unsafe_allow_html=True)
        with st.container(border=True):
            _mode = st.session_state.get("gate_mode", "login")
            if _mode == "login":
                st.markdown("<div style='font-family:Georgia,serif;font-size:1.45rem;color:#f3d27a;font-weight:700'>Welcome Back</div><div style='height:2px;background:linear-gradient(90deg,#d4af37,transparent);margin:.45rem 0 .35rem'></div><p class='small' style='margin-bottom:.7rem'>Sign in to your account to continue.</p>", unsafe_allow_html=True)
                with st.form("signin_form"):
                    u = st.text_input("Username", key="si_user")
                    pw = st.text_input("Password", type="password", key="si_pass")
                    if st.form_submit_button("Sign in \u2192", type="primary", use_container_width=True):
                        if verify_user(u, pw):
                            _uname = u.strip().lower()
                            _salt = ensure_encryption_salt(_uname)
                            st.session_state["enc_key"] = (
                                vault.derive_key(pw, _salt) if _salt else None)
                            vault.unlock(st.session_state["enc_key"])
                            st.session_state.gate_mode = "login"
                            _sign_in(_uname)
                            st.rerun()
                        else:
                            st.error("Wrong username or password.")
                st.markdown("<div style='display:flex;align-items:center;gap:.7rem;margin:.35rem 0 .25rem'><div style='flex:1;height:1px;background:rgba(212,175,55,.4)'></div><span class='small'>New to GITA?</span><div style='flex:1;height:1px;background:rgba(212,175,55,.4)'></div></div>",
                            unsafe_allow_html=True)
                if st.button("Create an account", key="gate_to_signup", use_container_width=True):
                    st.session_state.gate_mode = "signup"
                    st.rerun()
            else:
                st.markdown("<div style='font-family:Georgia,serif;font-size:1.55rem;color:#f3d27a;font-weight:700'>Create Account</div><div style='height:2px;background:linear-gradient(90deg,#d4af37,transparent);margin:.45rem 0 .35rem'></div><p class='small' style='margin-bottom:.7rem'>Your own private space - chats, bookmarks and reflections stay yours.</p>", unsafe_allow_html=True)
                with st.form("signup_form"):
                    u2 = st.text_input("Choose a username (small letters, digits, _)", key="su_user")
                    em = st.text_input("Your email", key="su_email")
                    pw2 = st.text_input("Choose a password (at least 6 characters)", type="password", key="su_pass")
                    pw3 = st.text_input("Repeat the password", type="password", key="su_pass2")
                    if st.form_submit_button("Create my account", type="primary", use_container_width=True):
                        if pw2 != pw3:
                            st.error("The two passwords do not match.")
                        else:
                            ok, msg = register_user(u2, pw2, em)
                            if ok:
                                _u = u2.strip().lower()
                                _salt = ensure_encryption_salt(_u)
                                st.session_state["enc_key"] = (
                                    vault.derive_key(pw2, _salt) if _salt else None)
                                vault.unlock(st.session_state["enc_key"])
                                st.session_state.gate_mode = "login"
                                _sign_in(_u)
                                st.rerun()
                            else:
                                st.error(msg)
                st.markdown("<p style='text-align:center' class='small'>Already have an account?</p>",
                            unsafe_allow_html=True)
                if st.button("Sign in instead", key="gate_to_login", use_container_width=True):
                    st.session_state.gate_mode = "login"
                    st.rerun()
            st.divider()
            st.caption("Just looking around? Guest mode explores everything - "
                       "nothing is saved.")
            if st.button("Continue as guest", key="gate_guest", use_container_width=True):
                st.session_state.pop("enc_key", None)
                vault.lock()
                st.session_state.gate_mode = "login"
                _sign_in("guest")
                st.rerun()
    with _r:
        st.markdown("<div style='height:56vh'></div>", unsafe_allow_html=True)
        st.markdown("<p style='text-align:right;color:#ffe9a8;font-style:italic;text-shadow:0 2px 14px rgba(0,0,0,.9);font-size:1.02rem'>योगः कर्मसु कौशलम् - Yoga is excellence in action &middot; Gita 2.50</p>", unsafe_allow_html=True)
    st.caption("701 verses · 18 chapters · Sanskrit text cross-verified "
               "· English translation: Swami Sivananda")
    st.stop()

# Re-assert this session's identity on every rerun, so learning and
# retrieval always use THIS user's folder.
set_active_user(st.session_state["user"])
set_learn_dir(_user_dir(st.session_state["user"]))

# Sign-in belongs to the BROWSER SESSION - exactly like a login cookie in
# a full-stack web app. Opening the same address in another browser (or
# another browser profile) starts signed-out and asks for login again,
# even on the same computer and the same IP address: an IP identifies a
# network, never a person. The lock below makes identity-sensitive work
# (answering with learned associations, logging, learning, stats) run
# atomically under THIS session's identity, so two browsers signed in as
# different users at the same time can never mix each other's data.
_IDENTITY_LOCK = threading.Lock()

def _as_session_user(fn, *args, **kwargs):
    with _IDENTITY_LOCK:
        set_active_user(st.session_state["user"])
        set_learn_dir(_user_dir(st.session_state["user"]))
        if st.session_state.get("enc_key"):
            vault.unlock(st.session_state["enc_key"])
        return fn(*args, **kwargs)

# ------------------------------------------- chat layout preference -----
# The two main features - Learn Gita Daily and Ask-a-Question - can live
# in ONE single chat or in TWO different chats. The user chooses once
# (chooser screen below); the choice is remembered per account in
# ui_prefs.json and can be changed any time from the sidebar.
def _layout():
    if "chat_layout" not in st.session_state:
        st.session_state.chat_layout = _prefs().get("chat_layout")
    return st.session_state.chat_layout

def _set_layout(value):
    st.session_state.chat_layout = value
    _save_pref("chat_layout", value)

# ------------------------------------------------------------- sidebar ----
# The sidebar does not exist until setup is finished: hiding it with
# CSS alone did not work reliably, so it simply is not rendered.
_setup_pending = (not _prefs().get("setup_done")) and \
    st.session_state.get("page", "\U0001F4AC Ask GITA") == "\U0001F4AC Ask GITA"
if _setup_pending:
    page = "\U0001F4AC Ask GITA"
    lang = "en"
    store_chats = not st.session_state.get("is_guest")
    deep = False
else:
    with st.sidebar:
        _x1, _x2, _x3 = st.columns([1, 1.15, 1])
        with _x2:
            st.image(_bot_avatar(), use_container_width=True)
        st.markdown("<div style='text-align:center;padding-bottom:14px'>"
                    "<div style='font-family:Georgia,serif;font-size:1.55rem;"
                    "letter-spacing:.3em;color:#eec95f;font-weight:700'>GITA</div>"
                    "<div class='small'>Ancient Wisdom. Modern Understanding.</div>"
                    "</div>", unsafe_allow_html=True)
        with st.container(border=True):
            _uc1, _uc2 = st.columns([1, 2.7])
            with _uc1:
                _ua = _user_avatar()
                if isinstance(_ua, str) and _ua.endswith((".png", ".jpg", ".jpeg")):
                    st.image(_ua, width=54)
                else:
                    _ini = ("G" if st.session_state.get("is_guest")
                            else (st.session_state.get("user") or "G")[:1].upper())
                    st.markdown(
                        f"<div style='width:54px;height:54px;border-radius:50%;'"
                        "background:radial-gradient(circle at 35% 30%,#f0cd62,#b8860b);"
                        "display:flex;align-items:center;justify-content:center;"
                        "font-family:Georgia,serif;font-size:1.5rem;font-weight:700;"
                        f"color:#241703;border:2px solid rgba(255,217,138,.85)'>{_ini}</div>",
                        unsafe_allow_html=True)
            with _uc2:
                if st.session_state.get("is_guest"):
                    st.markdown("<span style='font-size:1.12rem;font-weight:700'>"
                                "\U0001F64F Guest</span>", unsafe_allow_html=True)
                    st.markdown("<span class='small' style='color:#ffd98a'>"
                                "Exploring freely \u00b7 nothing is saved</span>",
                                unsafe_allow_html=True)
                else:
                    st.markdown(f"<span style='font-size:1.12rem;font-weight:700'>"
                                f"{html.escape(st.session_state.get('user') or '')}</span>",
                                unsafe_allow_html=True)
                    st.markdown("<span class='small' style='color:#ffd98a'>"
                                "\U0001F510 Your chats stay private & encrypted</span>",
                                unsafe_allow_html=True)
                _lpos = int(_prefs().get("learn_pos") or 0)
                st.markdown(f"<span class='small'>\U0001F331 Daily verse "
                            f"{min(_lpos + 1, 701)} of 701</span>", unsafe_allow_html=True)
            if st.button("Sign out", use_container_width=True):
                for _k in ["user", "is_guest", "history", "last_answer", "enc_key"]:
                    st.session_state.pop(_k, None)
                vault.lock()
                set_active_user(None)
                set_learn_dir(None)
                st.rerun()
        _pages = ["\U0001F4AC Ask GITA"]
        if _layout() == "two":
            _pages.append("\U0001F331 Learn Gita Daily")
        _pages += ["\U0001F4D6 Explore 18 Chapters", "\U0001F305 Daily Wisdom",
                   "\U0001F9ED Life Through Gita",
                   "\U0001F9E0 Learning Dashboard", "\u270D\uFE0F My Reflections & Bookmarks"]
        st.caption("MENU")
        if st.session_state.get("page") not in _pages:
            st.session_state.page = _pages[0]
        for _pg in _pages:
            if st.button(_pg, key=f"nav_{_pg}", use_container_width=True,
                         type="primary" if _pg == st.session_state.page else "secondary"):
                st.session_state.page = _pg
                st.rerun()
        page = st.session_state.page
        lang = "en"
        with st.expander("\U0001F4AC Chat layout"):
            _cur = _layout()
            _choice = st.radio("How should the two main features be arranged?",
                               ["One single chat", "Two different chats"],
                               index=0 if _cur == "single" else 1,
                               key="layout_switch")
            _want = "single" if _choice == "One single chat" else "two"
            if _want != _cur:
                _set_layout(_want)
                st.rerun()
        with st.expander("\U0001F512 Privacy & my data"):
            if st.session_state.get("is_guest"):
                store_chats = False
            else:
                store_chats = st.toggle(
                    "Save my chats so GITA can learn from them", value=True,
                    help="Chats and feedback are stored ONLY in your own account "
                         "folder on this computer (data/users/<your name>/), and "
                         "are used by the learning run to improve retrieval for "
                         "you. Turn this off and nothing is recorded.")
            if st.button("\U0001F5D1\uFE0F Delete all my saved data"):
                for _f in [_reflections_file(), _bookmarks_file()]:
                    try:
                        _f.unlink(missing_ok=True)
                    except Exception:
                        pass
                clear_learning_data()
                st.success("Deleted your reflections, bookmarks, chat history and "
                           "learning data from this computer.")
        with st.expander("\u2699\uFE0F Settings"):
            deep = st.toggle("Deep Knowledge mode (5 verses)", value=False)

def ask(question, context=None, hint_topic_id=None):
    a = (answer_with_context(question, context=context, deep=deep, hint_topic_id=hint_topic_id)
         if context else answer(question, deep=deep, hint_topic_id=hint_topic_id))
    render_answer(a, lang=lang)
    return a

# ------------------------------------------------------- layout chooser --

# ---------------------------------------------------------------- pages ---
_scroll_to_top_on_view_change()

if page == "💬 Ask GITA":

    # --------------------------------------------- first-run setup card --
    # No blocking chooser: the user lands in the main chat first, and this
    # card (shown until setup is done) asks for the bot/user avatars and
    # the chat type, right here inside the chat.
    if not _prefs().get("setup_done"):
        st.markdown("<style>[data-testid='stSidebar'] { display: none !important; } "
                    "[data-testid='stSidebarCollapsedControl'], "
                    "[data-testid='collapsedControl'] { display: none !important; }</style>",
                    unsafe_allow_html=True)
        _sg1, _sg2, _sg3 = st.columns([1, 2.6, 1])
        with _sg2:
            with st.container(border=True):
                st.markdown("### \U0001F44B Set up your GITA")
                st.markdown("**1 \u00b7 Choose the avatars**")
                _s1, _s2 = st.columns(2)
                with _s1:
                    _sb_cur = _prefs().get("bot_avatar")
                    if st.session_state.get("setup_bot_av") == st.session_state.get("_setup_bot_shadow") \
                            and _sb_cur in BOT_AVATARS:
                        st.session_state["setup_bot_av"] = _sb_cur
                    _sb = st.selectbox(
                        "GITA's avatar", list(BOT_AVATARS),
                        key="setup_bot_av")
                    st.image(str(_AV_DIR / BOT_AVATARS[_sb]), width=72)
                    st.session_state["_setup_bot_shadow"] = _sb
                    if _sb != _sb_cur:
                        _save_pref("bot_avatar", _sb)
                        st.rerun()
                with _s2:
                    _su_opts = ["Default \U0001F464"] + list(USER_AVATARS)
                    _su_cur = _prefs().get("user_avatar")
                    _su_disp = _su_cur if _su_cur in _su_opts else "Default \U0001F464"
                    if st.session_state.get("setup_user_av") == st.session_state.get("_setup_user_shadow"):
                        st.session_state["setup_user_av"] = _su_disp
                    _su = st.selectbox(
                        "Your avatar", _su_opts,
                        key="setup_user_av")
                    if _su != "Default \U0001F464":
                        st.image(str(_AV_DIR / USER_AVATARS[_su]), width=72)
                    _su_val = None if _su == "Default \U0001F464" else _su
                    st.session_state["_setup_user_shadow"] = _su
                    if _su_val != _su_cur:
                        _save_pref("user_avatar", _su_val)
                        st.rerun()
                st.markdown("**2 \u00b7 How do you want to chat?**")
                _t1, _t2 = st.columns(2)
                with _t1:
                    with st.container(border=True):
                        st.markdown("**\U0001FAB9 One single chat**")
                        st.caption("Questions, today's verse and daily study - "
                                   "all in this one chat.")
                        if st.button("Use one single chat", key="setup_single"):
                            _set_layout("single")
                            _save_pref("setup_done", True)
                            st.rerun()
                with _t2:
                    with st.container(border=True):
                        st.markdown("**\U0001F4DA Two different chats**")
                        st.caption("Ask GITA for questions, plus a separate "
                                   "Learn Gita Daily chat for study.")
                        if st.button("Use two different chats", key="setup_two"):
                            _set_layout("two")
                            _save_pref("setup_done", True)
                            st.rerun()
                st.markdown("**3 \u00b7 Everything you can do in GITA**")
                st.markdown(
                    "- \U0001F4AC **Ask GITA** \u2014 questions about exams, anger, "
                    "fear, duty and purpose, answered from real verses\n"
                    "- \U0001F331 **Learn Gita Daily** \u2014 one verse a day, in "
                    "order, through all 701 verses\n"
                    "- \U0001F4D6 **Explore 18 Chapters** \u2014 the complete Gita, "
                    "chapter by chapter\n"
                    "- \U0001F305 **Daily Wisdom** \u2014 a verse chosen for your day\n"
                    "- \U0001F9ED **Life Through Gita** \u2014 15 life topics with "
                    "guidance and reflection\n"
                    "- \U0001F9E0 **Learning Dashboard** \u2014 watch GITA learn from "
                    "your chats\n"
                    "- \u270D\uFE0F **Reflections & Bookmarks** \u2014 save verses and "
                    "write your thoughts")
                if st.button("Skip for now", key="setup_skip"):
                    if _layout() is None:
                        _set_layout("two")
                    _save_pref("setup_done", True)
                    st.rerun()

        st.stop()
    st.markdown("""<div class="hero"><div class="name">GITA</div>
    <div class="tag">Ancient Wisdom. Modern Understanding. A Wiser Tomorrow.</div>
    <p style="color:#f3e9cf">Ask in English — about exams, anger, fear,
    relationships, duty, concentration — and receive an answer grounded in an actual
    shloka, with chapter and verse reference. Follow-ups work too:
    try "explain that verse in simple words".</p></div>""", unsafe_allow_html=True)

    # ------------------------------------------------ welcome card -------
    # Shown until the first question is asked: a personal greeting, one
    # of the Gita's most important verses chosen at random (with its
    # meaning), and the list of what this bot can do.
    if not st.session_state.get("history") and _prefs().get("setup_done"):
        if st.session_state.get("welcome_ref") not in IMPORTANT_VERSES:
            st.session_state.welcome_ref = secrets.choice(IMPORTANT_VERSES)
        wv = BY_REF[st.session_state.welcome_ref]
        who = ("guest" if st.session_state.get("is_guest")
               else st.session_state["user"])
        with st.container(border=True):
            st.markdown(f"### 🙏 Welcome, {who}")
            st.markdown("**A verse to begin with** — one of the Bhagavad "
                        "Gita's most important verses, chosen for you:")
            verse_card(wv)
            _paras = explain_verse(wv["ref"]).split("\n\n")
            st.markdown("**Its meaning:**\n\n" + "\n\n".join(_paras[:2]))
            st.markdown("---")
            st.markdown(
                "**What GITA can do — the features of this bot:**\n\n"
                "- 💬 **Ask GITA** — ask about exams, anger, fear, duty, "
                "relationships, purpose; every answer is grounded in a real "
                "verse with its chapter–verse reference (Sanskrit, "
                "transliteration and English).\n"
                "- 📖 **Explore 18 Chapters** — the complete Bhagavad Gita: "
                "all 701 verses, chapter by chapter.\n"
                "- 🌅 **Daily Wisdom** — a verse for today, plus one chosen "
                "from the topics you ask about most.\n"
                "- \U0001F331 **Learn Gita Daily** \u2014 one verse a day, "
                "in order, until you complete all 701 verses.\n"
                "- 🧭 **Life Through Gita** — 15 ready life topics, from exam "
                "stress to forgiveness and finding your purpose.\n"
                "- 🧠 **It learns from you** — GITA remembers your questions "
                "inside your own private account and improves its answers "
                "for you; no other user can see or affect them.\n"
                "- ✍️ **Reflections & Bookmarks** — save verses and write "
                "your own reflections.\n"
                "- 🛡️ **Safety & honesty first** — a message about self-harm "
                "gets helpline support before anything else, and if the "
                "Gita does not cover a question, GITA says so honestly "
                "instead of forcing a verse.")
            if not st.session_state.get("is_guest"):
                _pm = _as_session_user(personal_memory)
                _bits = [f["text"] for f in _pm["facts"][:3]]
                if _pm["themes"]:
                    _top = next((t["label"] for t in TOPICS
                                 if t["id"] == _pm["themes"][0][0]), None)
                    if _top:
                        _bits.append(f"Often asks about: {_top}")
                if _bits:
                    st.markdown("**\U0001F9E0 GITA remembers about you** "
                                "(only inside your account): " + " \u00B7 ".join(_bits))
                else:
                    st.caption("\U0001F9E0 As you chat, GITA will remember your "
                               "themes and what you share about yourself - "
                               "only inside your account - to guide you better.")

    examples = [
        "I'm studying hard for my exams but I'm scared of failure. I keep thinking about the results instead of studying.",
        "I get angry very quickly, even over small things. How can I control it?",
        "I'm jealous of my friend's success and losing motivation.",
        "My mind keeps wandering when I try to concentrate.",
        "I have two important responsibilities. Whichever I choose, someone will be disappointed. What should I do?",
    ]
    st.markdown("**Try one of these:**")
    clicked = None
    for i, ex in enumerate(examples):
        if st.button(ex, key=f"ex{i}", use_container_width=True):
            clicked = ex

    if "history" not in st.session_state:
        st.session_state.history = []
    if _layout() == "single":
        _skey = f"study_{datetime.date.today()}"
        if st.session_state.get("study_key") != _skey:
            st.session_state.study_key = _skey
            st.session_state.study_idx = 0
            _st_stats = _as_session_user(get_stats)
            _st_today = str(datetime.date.today())
            st.session_state.study_ch = (
                _st_stats["chapters_studied"][-1]
                if _st_stats["last_study_date"] == _st_today
                and _st_stats["chapters_studied"] else next_chapter_focus())
        _sv = [v for v in VERSES if v["chapter"] == st.session_state.study_ch]
        _si = st.session_state.study_idx
        _tc1, _tc2 = st.columns(2)
        if _tc1.button("🌅 Today's verse", key="chat_today_verse"):
            _dv = daily_verse()
            st.session_state.history.append({
                "q": "", "primary_ref": _dv["verse"]["ref"], "topic": None,
                "md": (f"### 🌅 Today's verse - {_dv['verse']['ref']}\n\n"
                       f"**Sanskrit:** {_dv['verse']['sanskrit']}\n\n"
                       f"**Transliteration:** {_dv['verse']['transliteration']}\n\n"
                       f"**Translation:** {_dv['verse']['translation']}\n\n"
                       f"**Explanation:** {_dv['note']}\n\n"
                       f"**One practical lesson for today:** {_dv['lesson']}\n\n"
                       f"*Reflect: {_dv['reflection']}*")})
            st.rerun()
        _lbl = (f"📖 Start today's study - Chapter {st.session_state.study_ch}"
                if _si == 0 else
                f"📖 Continue today's study ({_si}/{len(_sv)} verses)")
        if _si < len(_sv) and _tc2.button(_lbl, key="chat_study_next"):
            _batch = _sv[_si:_si + 3]
            _parts = [f"### 📖 Today's Gita study - Chapter "
                      f"{st.session_state.study_ch} "
                      f"({CHAPTER_BY_NUM[st.session_state.study_ch]['name']}), "
                      f"verses {_si + 1}-{_si + len(_batch)} of {len(_sv)}"]
            for _v in _batch:
                _ps = explain_verse(_v["ref"]).split("\n\n")
                _parts.append(
                    f"**{_v['ref']}**\n\n**Sanskrit:** {_v['sanskrit']}\n\n"
                    f"**Transliteration:** {_v['transliteration']}\n\n"
                    f"**Translation:** {_v['translation']}\n\n"
                    + "\n\n".join(_ps[:2]))
            st.session_state.history.append({
                "q": "", "primary_ref": _batch[0]["ref"], "topic": None,
                "md": "\n\n".join(_parts)})
            st.session_state.study_idx = _si + len(_batch)
            st.rerun()
    q = st.chat_input("Ask your question in English…")
    question = clicked or q
    for h in st.session_state.history:
        if h["q"]:
            with st.chat_message("user", avatar=_user_avatar()): st.markdown(h["q"])
        with st.chat_message("assistant", avatar=_bot_avatar()): st.markdown(h["md"])
    if question:
        with st.chat_message("user", avatar=_user_avatar()): st.markdown(question)
        ctx = None
        if st.session_state.history:
            last = st.session_state.history[-1]
            ctx = {"primary_ref": last["primary_ref"], "topic": last["topic"],
                   "question": last["q"]}
        with _IDENTITY_LOCK:
            set_active_user(st.session_state["user"])
            set_learn_dir(_user_dir(st.session_state["user"]))
            if st.session_state.get("enc_key"):
                vault.unlock(st.session_state["enc_key"])
            _hint = None
            if not st.session_state.get("is_guest"):
                _hint = personal_memory()["dominant_topic"]
            with st.chat_message("assistant", avatar=_bot_avatar()):
                a = ask(question, context=ctx, hint_topic_id=_hint)
            _pref = a["primary"]["ref"] if a.get("primary") else None
            if store_chats and _pref:
                log_conversation(question, _pref,
                                 [v["ref"] for v in a["supporting"]],
                                 a["topic"]["id"] if a["topic"] else None, lang=lang)
        st.session_state.history.append({
            "q": question, "md": to_markdown(a), "primary_ref": _pref,
            "topic": a["topic"]["label"] if a["topic"] else None})
        st.session_state.history = st.session_state.history[-20:]
        st.session_state.last_answer = {"q": question, "ref": _pref,
                                        "feedback": None}
        st.rerun()   # welcome card gives way to the chat immediately
    last = st.session_state.get("last_answer")
    if last and last.get("ref") and st.session_state.history and not st.session_state.get("is_guest"):
        st.divider()
        if last["feedback"] is None:
            st.markdown("**Was this answer accurate and helpful?** Your feedback trains GITA — "
                        "it is processed in the daily learning run.")
            c1, c2 = st.columns(2)
            if c1.button("👍 Helpful & accurate", key="fb_yes"):
                _as_session_user(log_feedback, last["q"], last["ref"], True)
                last["feedback"] = "helpful"
                st.success("Thank you — this answer will become a training example in tonight's learning.")
            if c2.button("👎 Not accurate", key="fb_no"):
                _as_session_user(log_feedback, last["q"], last["ref"], False)
                last["feedback"] = "not_accurate"
                st.warning("Recorded. This verse will be demoted for similar questions and queued for review. "
                           "The Gita text itself is never changed by feedback.")
        else:
            st.caption(f"Feedback recorded for the last answer: {last['feedback']}")

elif page == "🌱 Learn Gita Daily":
    st.title("🌱 Learn Gita Daily")
    with st.container(border=True):
        st.markdown("### \U0001F64F Welcome to your daily Gita journey")
        st.markdown("This page takes you through the **whole Bhagavad Gita, "
                      "one verse a day**, in order - Chapter 1, Verse 1 first, "
                      "and a new verse each day until all **701 verses** are complete.")
        st.markdown("**How it works**\n\n"
                    "- \U0001F4D6 Read today's verse with its meaning, in three parts\n"
                    "- \u2705 Press **I have learnt this verse** when you are done - "
                      "tomorrow brings the next one\n"
                    "- \U0001F516 Bookmark the verses you love; \u270D\uFE0F add a "
                      "reflection to make the teaching yours")
    st.write("One verse a day - the whole Gita, in order, at your own pace.")
    _today = str(datetime.date.today())
    _pos = int(_prefs().get("learn_pos") or 0)
    if _prefs().get("learn_done_on") == _today and _prefs().get("learn_today_ref") in BY_REF:
        _v = BY_REF[_prefs()["learn_today_ref"]]
        _done = True
    elif _pos >= len(VERSES):
        st.success("🎉 You have completed all 701 verses of the Gita, "
                   "one day at a time. You can begin the journey again "
                   "whenever you wish.")
        if st.button("Start again from verse 1.1", key="learn_restart"):
            _save_pref("learn_pos", 0)
            _save_pref("learn_done_on", "")
            _save_pref("learn_today_ref", "")
            st.rerun()
        st.stop()
    else:
        _v = VERSES[_pos]
        _done = False
    _num = _pos if _done else _pos + 1
    st.progress(min(_num / len(VERSES), 1.0),
                text=f"Today's verse: {_num} of 701 \u00b7 Chapter {_v['chapter']} of 18")
    with st.chat_message("assistant", avatar=_bot_avatar()):
        st.markdown(f"**Today's verse - {_v['ref']}** "
                    f"(Chapter {_v['chapter']}: {CHAPTER_BY_NUM[_v['chapter']]['name']})")
        verse_card(_v)
        st.markdown(explain_verse(_v["ref"]))
    _marks = _load_json(_bookmarks_file(), [])
    if _v["ref"] in _marks:
        if st.button("⭐ Bookmarked - tap to remove", key="learn_bm"):
            _marks.remove(_v["ref"])
            _bookmarks_file().write_text(json.dumps(_marks, indent=1), encoding="utf-8")
            st.rerun()
    else:
        if st.button(f"🔖 Bookmark this verse ({_v['ref']})", key="learn_bm"):
            _marks.append(_v["ref"])
            _bookmarks_file().write_text(json.dumps(_marks, indent=1), encoding="utf-8")
            st.toast(f"Bookmarked {_v['ref']} - find it in My Reflections & Bookmarks")
            st.rerun()
    if not st.session_state.get("is_guest"):
        _refl = st.text_area(f"✍️ Your reflection on verse {_v['ref']} "
                             "(the verse is attached automatically)",
                             key=f"learn_ref_{_v['ref']}", height=80)
        if st.button("Save reflection", key="learn_ref_save") and _refl.strip():
            _saved = _load_json(_reflections_file(), [])
            _saved.append({"date": datetime.datetime.now().isoformat(timespec="minutes"),
                           "text": vault.enc_text(_refl.strip()) or "",
                           "ref": _v["ref"]})
            _reflections_file().write_text(json.dumps(_saved, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
            st.success(f"Reflection saved under verse {_v['ref']}.")
    if _done:
        st.success("✅ You have learnt today's verse. Come back tomorrow "
                   "for the next one.")
    else:
        if st.button("✅ I have learnt this verse", key="learn_done_btn",
                     type="primary"):
            _save_pref("learn_pos", _pos + 1)
            _save_pref("learn_done_on", _today)
            _save_pref("learn_today_ref", _v["ref"])
            st.rerun()

elif page == "📖 Explore 18 Chapters":
    st.title("Explore the 18 Chapters")
    names = [f"Chapter {c['chapter']} — {c['name']}" for c in CHAPTERS]
    sel = st.selectbox("Choose a chapter", names)
    ch = CHAPTERS[names.index(sel)]
    st.markdown(f"### {ch['name']}  \n*{ch['meaning']}* · {ch['verses_count']} verses")
    st.write(ch["summary"])
    st.markdown("**Key topics:** " + ", ".join(ch["key_topics"]))
    st.progress((CHAPTERS.index(ch) + 1) / 18, text=f"Chapter {ch['chapter']} of 18")
    for v in [x for x in VERSES if x["chapter"] == ch["chapter"]]:
        with st.expander(f"Verse {v['ref']}"):
            verse_card(v)
            st.markdown("**Explanation:** " + explain_verse(v))

elif page == "🌅 Daily Wisdom":
    st.title("Daily Wisdom")
    with st.container(border=True):
        st.markdown("### \U0001F64F Welcome to Daily Wisdom")
        st.markdown("A fresh verse every day - **today's shloka** with its "
                      "meaning, one practical lesson and a reflection to carry "
                      "with you through the day.")
        st.markdown("**How it works**\n\n"
                    "- \U0001F305 A new verse is chosen for you each day, with "
                      "its meaning\n"
                    "- \U0001F4A1 Each verse comes with one practical lesson for "
                      "today and a reflection\n"
                    "- \U0001F331 The more you chat, the more a personalised "
                      "teaching appears below, based on the topics you ask "
                      "about most")
    d = daily_verse()
    st.markdown(f"#### Today's shloka — {datetime.date.today().strftime('%d %B %Y')}")
    verse_card(d["verse"], lang=lang)
    st.markdown(f"**Explanation:** {d['note']}")
    st.markdown(f"**One practical lesson for today:** {d['lesson']}")
    st.markdown(f"**Reflect:** *{d['reflection']}*")
    prof = _as_session_user(get_stats)["user_profile"].get("topics", {})
    if prof:
        top_id = max(prof, key=prof.get)
        top_topic = next((t for t in TOPICS if t["id"] == top_id), None)
        if top_topic:
            st.divider()
            st.markdown(f"#### 🌱 Personalised for you")
            st.write(f"You have asked most often about **{top_topic['label']}** "
                     f"({prof[top_id]} times), so today's personal teaching is:")
            verse_card(BY_REF[top_topic["key_refs"][0]], lang=lang,
                       note="**Explanation:** " + explain_verse(top_topic["key_refs"][0]))

elif page == "🧭 Life Through Gita":
    st.title("Understand Life Through Gita")
    st.write("Pick a situation. GITA will open the teaching that speaks to it.")
    cats = {}
    for t in TOPICS:
        cats.setdefault(t["category"], []).append(t)
    for cat, items in cats.items():
        st.markdown(f"### {cat}")
        cols = st.columns(3)
        for i, t in enumerate(items):
            if cols[i % 3].button(t["label"], key=t["id"]):
                st.session_state["life_topic"] = t
    t = st.session_state.get("life_topic")
    if t:
        st.divider()
        st.markdown(f"## {t['label']}")
        st.write(t["understanding"])
        for ref in t["key_refs"]:
            verse_card(BY_REF[ref], lang=lang, note="**Explanation:** " + explain_verse(ref))
        st.markdown("#### Practical application")
        for s in t["steps"]: st.markdown(f"- {s}")
        st.markdown(f"#### Reflection\n*{t['reflection']}*")

elif page == "🧠 Learning Dashboard":
    st.title("🧠 Learning Dashboard — how GITA improves every day")
    st.caption("Honest scope: this system adapts RETRIEVAL (which verses are "
               "suggested for questions like yours) and collects training "
               "examples for a future fine-tune. It does not retrain a language "
               "model by itself, and feedback can never change the scripture "
               "text - it only flags answers for review and adjusts which "
               "verses are retrieved.")
    st.write("**Layer 1 — Scripture core:** the 701 verses never change from chats, so accuracy "
             "cannot drift. **Layer 2 — Daily Gita study:** every day the bot studies one chapter "
             "(rotating 1→18) and adds validated training examples. **Layer 3 — Your chats:** "
             "helpful answers become training examples and retrieval associations; 'not accurate' "
             "answers are demoted and queued for review. All learning data stays on this computer.")
    stats = _as_session_user(get_stats)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Conversations learned from", stats["conversations"])
    m2.metric("Learned training examples", stats["learned_examples"])
    m3.metric("Retrieval associations", stats["associations"])
    m4.metric("Chapters studied (this pass)", f"{len(stats['chapters_studied'])}/18",
              f"Pass {stats['study_pass']} · next: Ch {next_chapter_focus()}")
    if stats["helpful_ratio"] is not None:
        st.metric("User-rated accuracy (helpful feedback)",
                  f"{stats['helpful_ratio']:.0%} of {stats['feedback_total']} ratings")
    if stats["last_study_date"]:
        st.caption(f"Last daily learning run: {stats['last_study_date']} · "
                   f"Days learned: {len(stats['days_learned'])}")
    pm = _as_session_user(personal_memory)
    st.markdown("#### \U0001F9E0 What GITA remembers about you")
    st.caption("Facts you stated about yourself in your questions, plus the "
               "themes your questions return to. This memory guides vague "
               "questions (like \'help me\') and your Daily Wisdom - and it "
               "never leaves your account or affects any other user.")
    if pm["facts"]:
        for _f in pm["facts"]:
            st.markdown(f"- {_f['text']}  \u00B7  mentioned {_f['count']}x  "
                        f"\u00B7  since {_f['first_seen']}")
    else:
        st.caption("No personal facts yet - they appear when you mention "
                   "things like \'I am preparing for JEE\'.")
    if pm["themes"]:
        _labels = {t["id"]: t["label"] for t in TOPICS}
        st.markdown("**Your recurring themes:** " + " \u00B7 ".join(
            f"{_labels.get(tid, tid)} ({n})" for tid, n in pm["themes"][:5]))
    if pm["facts"] and st.button("Forget my personal facts"):
        _as_session_user(clear_personal_memory)
        st.success("Personal facts forgotten. Your chats and learning are unchanged.")
        st.rerun()
    if st.button("▶ Run today's learning now"):
        s = _as_session_user(run_daily_learning)
        st.success(f"Learning complete for {s['date']}: studied Chapter {s['chapter_studied']}, "
                   f"+{s['study_examples']} study examples, +{s['chat_examples']} chat examples, "
                   f"{s['associations_learned']} new associations, {s['blocked_pairs']} blocked pairs. "
                   f"Total learned examples: {s['total_learned_examples']}.")
        st.rerun()
    prof = stats["user_profile"].get("topics", {})
    if prof:
        st.markdown("### What you ask about most")
        for tid, count in sorted(prof.items(), key=lambda kv: -kv[1]):
            label = next((t["label"] for t in TOPICS if t["id"] == tid), tid)
            st.markdown(f"- {label}: {count}")
    if stats["recent_conversations"]:
        st.markdown("### Recent conversations (learning input)")
        for c in stats["recent_conversations"]:
            st.markdown(f"- `{c['ts'][:16].replace('T', ' ')}` {c['question'][:90]} → **{c['primary_ref']}**")
    if stats["review_queue"]:
        st.markdown("### ⚠ Answers marked 'not accurate' (review queue)")
        for r in stats["review_queue"]:
            st.markdown(f"- {r['question'][:90]} → wrong verse claimed: {r['wrong_ref']}")
    st.divider()
    if st.button("🗑 Clear all learning data (privacy)"):
        clear_learning_data()
        st.success("Learning data cleared. The Gita scripture core is untouched.")
        st.rerun()

elif page == "✍️ My Reflections & Bookmarks":
    st.title("My Reflections & Bookmarks")
    marks = _load_json(_bookmarks_file(), [])
    if marks:
        st.markdown("### ⭐ Bookmarked verses")
        for ref in marks:
            if ref in BY_REF:
                with st.expander(f"Verse {ref}"):
                    verse_card(BY_REF[ref], lang=lang)
    st.markdown("### ✍️ Reflections")
    if st.session_state.get("is_guest"):
        st.info("You are browsing as a guest - reflections and bookmarks are "
                "saved only for signed-in accounts, in your own private folder.")
    st.write("Private notes, saved only in your account folder on this computer. "
             "The Gita's purpose is not just answers — it is the wisdom to understand them.")
    saved = _load_json(_reflections_file(), [])
    txt = st.text_area("Write today's reflection…", height=140)
    if not st.session_state.get("is_guest") and st.button("Save reflection") and txt.strip():
        saved.append({"date": datetime.datetime.now().isoformat(timespec="minutes"),
                      "text": vault.enc_text(txt.strip()) or ""})
        _reflections_file().write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
        st.success("Saved.")
    for r in reversed(saved):
        st.markdown(f"<div class='verse-card'><div class='small'>"
                    f"{html.escape(str(r['date']))}"
                    f"{' \u00b7 Verse ' + html.escape(str(r['ref'])) if r.get('ref') else ''}</div>"
                    f"{html.escape(str(vault.dec_text(r['text']) or ''))}</div>",
                    unsafe_allow_html=True)
