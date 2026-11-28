"""
GITA local user accounts.

Sign-up / sign-in for the local app, so that every person's chats,
reflections, bookmarks and learning profile live in THEIR OWN folder
(data/users/<username>/) and no user can see or influence another's data.

Passwords are never stored: only a PBKDF2-HMAC-SHA256 hash with a random
per-user salt (200,000 iterations) is kept in data/users.json.

Honest scope: these are LOCAL accounts on one computer - right for a
personal / classroom / demo installation. A public internet deployment
should use a real authentication service and database instead.
"""
import json, re, secrets, hashlib, hmac, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
USERS_FILE = ROOT / "data" / "users.json"
USERS_DIR = ROOT / "data" / "users"
_USERNAME_RE = re.compile(r"^[a-z0-9_]{3,20}$")
_ITERATIONS = 200_000

_TAKEN_MSG = ("Could not create this account - those details may "
              "already be in use. Try signing in, or use a different "
              "username and email.")



def _load():
    if USERS_FILE.exists():
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    return {}


def _save(users):
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    USERS_FILE.write_text(json.dumps(users, indent=1), encoding="utf-8")


def _hash(password, salt_hex):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                               bytes.fromhex(salt_hex), _ITERATIONS).hex()


def valid_username(username):
    return bool(_USERNAME_RE.match((username or "").strip().lower()))


def user_exists(username):
    return (username or "").strip().lower() in _load()


def create_user(username, password):
    """Returns (ok, message). Creates the account and its private folder."""
    u = (username or "").strip().lower()
    if not valid_username(u):
        return False, ("Username must be 3-20 characters: small letters, "
                       "digits or underscore only.")
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters."
    users = _load()
    if u in users:
        return False, _TAKEN_MSG
    salt = secrets.token_hex(16)
    users[u] = {"salt": salt, "hash": _hash(password, salt),
                "enc_salt": secrets.token_hex(16),
                "created": datetime.datetime.now().isoformat(timespec="seconds")}
    _save(users)
    user_dir(u).mkdir(parents=True, exist_ok=True)
    return True, f"Account created. Welcome, {u}!"


def register_user(username, password, email):
    """Direct sign-up without an OTP step (demo build). Returns (ok, msg).
    Same validations as the OTP flow: username rules, password >= 6,
    valid + unregistered email; the email is stored on the account."""
    e = (email or "").strip().lower()
    if not _EMAIL_RE.match(e):
        return False, "Enter a valid email address."
    if email_taken(e):
        return False, _TAKEN_MSG
    ok, msg = create_user(username, password)
    if not ok:
        return False, msg
    users = _load()
    users[(username or "").strip().lower()]["email"] = e
    _save(users)
    return True, msg


def ensure_encryption_salt(username):
    """The account's encryption salt, created on first use (accounts made
    before v6.3 have none). The vault key is derived from the password +
    this salt at sign-in and is never stored."""
    u = (username or "").strip().lower()
    users = _load()
    rec = users.get(u)
    if not rec:
        return None
    if not rec.get("enc_salt"):
        rec["enc_salt"] = secrets.token_hex(16)
        users[u] = rec
        _save(users)
    return rec["enc_salt"]


def verify_user(username, password):
    u = (username or "").strip().lower()
    rec = _load().get(u)
    if not rec:
        return False
    return hmac.compare_digest(_hash(password or "", rec["salt"]), rec["hash"])


def user_dir(username):
    """The private folder holding everything this user generates."""
    u = re.sub(r"[^a-z0-9_]", "", (username or "").strip().lower()) or "guest"
    d = USERS_DIR / u
    d.mkdir(parents=True, exist_ok=True)
    return d

# ------------------------------------------------- OTP registration -----
# Sign-up is a two-step flow: begin_registration validates the details,
# generates a 6-digit OTP (only its hash is stored), and emails it.
# verify_registration checks the code (10-minute validity, one-time use,
# max 5 attempts) and only then creates the real account.
import time
import otp_mailer

PENDING_FILE = ROOT / "data" / "pending_users.json"
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
OTP_TTL_SECONDS = 600
OTP_MAX_ATTEMPTS = 5


def _load_pending():
    if PENDING_FILE.exists():
        return json.loads(PENDING_FILE.read_text(encoding="utf-8"))
    return {}


def _save_pending(p):
    PENDING_FILE.parent.mkdir(parents=True, exist_ok=True)
    PENDING_FILE.write_text(json.dumps(p, indent=1), encoding="utf-8")


def _otp_hash(otp, salt_hex):
    return hashlib.sha256((salt_hex + ":" + otp).encode()).hexdigest()


def email_taken(email):
    e = (email or "").strip().lower()
    return any(rec.get("email") == e for rec in _load().values())


def _issue_otp(u, email, pw_salt, pw_hash):
    otp = f"{secrets.randbelow(1_000_000):06d}"
    salt = secrets.token_hex(16)
    pending = _load_pending()
    pending[u] = {"email": email, "pw_salt": pw_salt, "pw_hash": pw_hash,
                  "otp_salt": salt, "otp_hash": _otp_hash(otp, salt),
                  "expires": time.time() + OTP_TTL_SECONDS, "attempts": 0}
    _save_pending(pending)
    sent, demo, err = otp_mailer.send_otp_email(email, otp, u)
    if err:
        return False, err, {"demo": False, "dev_otp": None}
    msg = ("OTP sent to your email." if sent else
           "Demo mode: email is not configured, so your OTP is shown on screen.")
    return True, msg, {"demo": demo, "dev_otp": otp if demo else None}


def begin_registration(username, password, email):
    """Step 1 of sign-up. Returns (ok, message, info)."""
    u = (username or "").strip().lower()
    e = (email or "").strip().lower()
    if not valid_username(u):
        return False, ("Username must be 3-20 characters: small letters, "
                       "digits or underscore only."), {}
    if not _EMAIL_RE.match(e):
        return False, "Enter a valid email address - your OTP is sent there.", {}
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters.", {}
    if user_exists(u):
        return False, _TAKEN_MSG, {}
    if email_taken(e):
        return False, _TAKEN_MSG, {}
    salt = secrets.token_hex(16)
    return _issue_otp(u, e, salt, _hash(password, salt))


def resend_otp(username):
    u = (username or "").strip().lower()
    pending = _load_pending()
    rec = pending.get(u)
    if not rec:
        return False, "No pending registration for that username - start again.", {}
    return _issue_otp(u, rec["email"], rec["pw_salt"], rec["pw_hash"])


def pending_for(username):
    return (username or "").strip().lower() in _load_pending()


def verify_registration(username, otp):
    """Step 2 of sign-up. Returns (ok, message). On success the account
    is created and the pending entry (and its OTP) is destroyed."""
    u = (username or "").strip().lower()
    pending = _load_pending()
    rec = pending.get(u)
    if not rec:
        return False, "No pending registration found - please start sign-up again."
    if time.time() > rec["expires"]:
        del pending[u]
        _save_pending(pending)
        return False, "That OTP has expired (10 minutes). Please request a new one."
    rec["attempts"] += 1
    if rec["attempts"] > OTP_MAX_ATTEMPTS:
        del pending[u]
        _save_pending(pending)
        return False, "Too many wrong attempts - registration cancelled. Start again."
    if not hmac.compare_digest(_otp_hash((otp or "").strip(), rec["otp_salt"]), rec["otp_hash"]):
        _save_pending(pending)
        left = OTP_MAX_ATTEMPTS - rec["attempts"]
        return False, f"Wrong OTP. {left} attempt(s) left."
    users = _load()
    users[u] = {"salt": rec["pw_salt"], "hash": rec["pw_hash"],
                "enc_salt": secrets.token_hex(16),
                "email": rec["email"],
                "created": datetime.datetime.now().isoformat(timespec="seconds")}
    _save(users)
    del pending[u]
    _save_pending(pending)
    user_dir(u).mkdir(parents=True, exist_ok=True)
    return True, f"Email verified - account created. Welcome, {u}!"
