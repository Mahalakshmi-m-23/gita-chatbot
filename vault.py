"""Encryption vault for GITA's per-user data (v6.3).

Why encryption, not hashing: a hash is one-way - hashed chats could
never be read back, so GITA could not learn from them at all. Passwords
and OTPs are hashed (users.py); chat CONTENT is encrypted instead, so
only the right key can read it and nobody else can.

Design:
  * Each account has a random `enc_salt` (stored in data/users.json).
  * The encryption key is derived from the user's PASSWORD with
    PBKDF2-HMAC-SHA256 (200k rounds) when they sign in. The key itself
    is never written to disk - it lives only in memory.
  * Cipher: Fernet (AES-128-CBC + HMAC-SHA256, authenticated) from the
    `cryptography` package. Every encrypted value is prefixed "ENC1:"
    so readers can tell ciphertext from legacy plaintext.
  * Consequence, stated honestly: the whole data/ folder without the
    password is unreadable gibberish - and a forgotten password means
    the saved chats cannot be recovered. That is what real encryption
    means; there is no back door.
"""
import base64, hashlib

_PREFIX = "ENC1:"
_FERNET = None
_ITERS = 200_000
_EPOCH = 0


def epoch():
    """Changes on every unlock/lock, so caches keyed by it never serve
    data decrypted under a previous key state."""
    return _EPOCH


def _fernet_from_key(key_b64):
    from cryptography.fernet import Fernet
    return Fernet(key_b64.encode() if isinstance(key_b64, str) else key_b64)


def derive_key(password, salt_hex):
    """Password + per-user salt -> Fernet key (base64 text)."""
    raw = hashlib.pbkdf2_hmac("sha256", (password or "").encode(),
                              bytes.fromhex(salt_hex), _ITERS, dklen=32)
    return base64.urlsafe_b64encode(raw).decode()


def unlock(key_b64):
    global _FERNET, _EPOCH
    _FERNET = _fernet_from_key(key_b64) if key_b64 else None
    _EPOCH += 1
    return _FERNET is not None


def lock():
    global _FERNET, _EPOCH
    _FERNET = None
    _EPOCH += 1


def is_unlocked():
    return _FERNET is not None


def enc_text(plain):
    """Encrypt a string -> 'ENC1:<token>', or None when locked."""
    if plain is None:
        return None
    if _FERNET is None:
        return None
    return _PREFIX + _FERNET.encrypt(str(plain).encode()).decode()


def dec_text(value):
    """Decrypt an 'ENC1:' value. Legacy plaintext passes through
    unchanged; an undecryptable value (locked / wrong key) -> None."""
    if value is None or not isinstance(value, str):
        return value
    if not value.startswith(_PREFIX):
        return value
    if _FERNET is None:
        return None
    try:
        from cryptography.fernet import InvalidToken
        return _FERNET.decrypt(value[len(_PREFIX):].encode()).decode()
    except Exception:
        return None
