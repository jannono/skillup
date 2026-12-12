"""Student accounts: email and password, or "Sign in with Google", and a signed login cookie.

Email and password: the password is never stored, only a salted scrypt hash of it.
Google: the browser gets a Google ID token from Google's button; the server checks
its signature, audience and expiry with Google's public keys, then starts a session.

Settings (environment variables):
    GOOGLE_CLIENT_ID        public OAuth client ID. Unset = the Google button is
                            hidden (email and password still work).
    SKILLUP_SESSION_SECRET  signs the login cookie. Unset = a random one per
                            start (everyone is logged out when the server restarts).
"""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time

COOKIE = "skillup_session"
SESSION_DAYS = 30
_RANDOM_SECRET = secrets.token_bytes(32)

PASSWORD_MIN, PASSWORD_MAX = 8, 128
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}
MAX_FAILURES, FAILURE_WINDOW = 5, 600     # 5 wrong passwords per 10 minutes


class AuthError(ValueError):
    """A sign-in that can't be accepted; the message is shown to the student."""


def clean_email(email: str) -> str:
    email = (email or "").strip().lower()
    if len(email) > 254 or not EMAIL_RE.match(email):
        raise AuthError("Enter a valid email address.")
    return email


def check_password_rules(password: str) -> None:
    if not PASSWORD_MIN <= len(password) <= PASSWORD_MAX:
        raise AuthError(f"Choose a password of {PASSWORD_MIN} to {PASSWORD_MAX} characters.")


def hash_password(password: str) -> str:
    """Salted scrypt hash, stored as 'scrypt$n$r$p$salt$hash'."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT, dklen=32)
    return f"scrypt${_SCRYPT['n']}${_SCRYPT['r']}${_SCRYPT['p']}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str | None) -> bool:
    """Constant-time check. A missing hash still costs one hash, so timing doesn't reveal accounts."""
    try:
        _, n, r, p, salt, digest = (stored or "").split("$")
        expected = _unb64(digest)
        got = hashlib.scrypt(password.encode(), salt=_unb64(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(expected))
        return hmac.compare_digest(got, expected)
    except (ValueError, TypeError):
        hashlib.scrypt(password.encode(), salt=b"\0" * 16, **_SCRYPT, dklen=32)
        return False


class LoginThrottle:
    """Slows down password guessing: too many wrong tries for one email and address, wait."""

    def __init__(self, limit: int = MAX_FAILURES, window: int = FAILURE_WINDOW):
        self.limit, self.window, self._fails = limit, window, {}

    def _recent(self, key, now):
        self._fails[key] = [t for t in self._fails.get(key, []) if now - t < self.window]
        return self._fails[key]

    def blocked(self, key, now: float | None = None) -> bool:
        return len(self._recent(key, now or time.time())) >= self.limit

    def fail(self, key, now: float | None = None) -> None:
        self._recent(key, now or time.time()).append(now or time.time())

    def clear(self, key) -> None:
        self._fails.pop(key, None)


throttle = LoginThrottle()


def client_id() -> str:
    return os.environ.get("GOOGLE_CLIENT_ID", "").strip()


def _secret() -> bytes:
    configured = os.environ.get("SKILLUP_SESSION_SECRET", "")
    return configured.encode() if configured else _RANDOM_SECRET


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign_session(user_id: int, now: float | None = None) -> str:
    payload = _b64(json.dumps({"uid": user_id, "exp": int((now or time.time()) + SESSION_DAYS * 86400)}).encode())
    mac = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{mac}"


def read_session(token: str | None, now: float | None = None) -> int | None:
    """The user id in a valid, unexpired cookie, else None."""
    if not token or "." not in token:
        return None
    payload, _, mac = token.partition(".")
    expected = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(mac, expected):
        return None
    try:
        data = json.loads(_unb64(payload))
        uid, exp = int(data["uid"]), float(data["exp"])
    except (ValueError, KeyError, TypeError):
        return None
    return uid if exp > (now or time.time()) else None


def verify_google_token(credential: str) -> dict:
    """Check a Google ID token and return {sub, email, name, picture}.

    Raises AuthError if sign-in is off, or the token is forged, expired or
    meant for another site.
    """
    cid = client_id()
    if not cid:
        raise AuthError("Sign-in isn't set up on this site yet.")
    try:
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token
        claims = id_token.verify_oauth2_token(credential, google_requests.Request(), cid,
                                              clock_skew_in_seconds=10)
    except Exception:
        raise AuthError("Google sign-in couldn't be verified. Try again.")
    if claims.get("iss") not in ("accounts.google.com", "https://accounts.google.com"):
        raise AuthError("Google sign-in couldn't be verified. Try again.")
    if not claims.get("email_verified"):
        raise AuthError("Your Google email isn't verified. Verify it with Google, then try again.")
    return {"sub": claims["sub"], "email": claims.get("email", ""),
            "name": claims.get("name") or claims.get("email", "").split("@")[0],
            "picture": claims.get("picture", "")}
