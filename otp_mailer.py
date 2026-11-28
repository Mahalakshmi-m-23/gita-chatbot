"""
OTP email delivery for GITA sign-up verification.

Real delivery needs an SMTP account. Configure it once, in either of:
  1. The app: sign-in screen -> Create account tab -> "Email delivery
     settings" (saved to data/email_config.json on this computer), or
  2. Environment variables: GITA_SMTP_HOST, GITA_SMTP_PORT,
     GITA_SMTP_SENDER, GITA_SMTP_APP_PASSWORD.

For Gmail: enable 2-Step Verification on the Google account, then create
an "App password" (Google Account -> Security -> App passwords) and use
that 16-character password here - NOT the normal Gmail password.

If no email is configured, send_otp_email reports demo mode: the caller
shows the OTP on screen, clearly labelled as a demo. That keeps the
project runnable anywhere, and is honest about not being real delivery.
"""
import json, os, smtplib
from email.message import EmailMessage
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "data" / "email_config.json"


def load_config():
    cfg = {}
    if CONFIG_FILE.exists():
        try:
            cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    return {
        "smtp_host": os.environ.get("GITA_SMTP_HOST", cfg.get("smtp_host", "smtp.gmail.com")),
        "smtp_port": int(os.environ.get("GITA_SMTP_PORT", cfg.get("smtp_port", 587))),
        "sender": os.environ.get("GITA_SMTP_SENDER", cfg.get("sender", "")),
        "app_password": os.environ.get("GITA_SMTP_APP_PASSWORD", cfg.get("app_password", "")),
    }


def save_config(sender, app_password, smtp_host="smtp.gmail.com", smtp_port=587):
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(
        {"smtp_host": smtp_host, "smtp_port": int(smtp_port),
         "sender": sender.strip(), "app_password": app_password.strip()},
        indent=1), encoding="utf-8")


def is_configured():
    cfg = load_config()
    return bool(cfg["sender"] and cfg["app_password"])


def send_otp_email(to_email, otp, username):
    """Returns (sent, demo, error). sent=True means the email left via
    SMTP. demo=True means email is not configured, so the caller should
    show the OTP on screen as a clearly labelled demo."""
    cfg = load_config()
    if not (cfg["sender"] and cfg["app_password"]):
        return False, True, None
    msg = EmailMessage()
    msg["Subject"] = "Your GITA verification code"
    msg["From"] = cfg["sender"]
    msg["To"] = to_email
    msg.set_content(
        f"Namaste {username},\n\n"
        f"Your GITA - Guided Intelligence Through Ancient Wisdom - "
        f"verification code is:\n\n    {otp}\n\n"
        f"It is valid for 10 minutes and can be used only once.\n"
        f"If you did not try to create a GITA account, ignore this email.\n")
    try:
        with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"], timeout=30) as server:
            server.starttls()
            server.login(cfg["sender"], cfg["app_password"])
            server.send_message(msg)
        return True, False, None
    except Exception as e:
        return False, False, f"Email could not be sent ({type(e).__name__}). Check the email settings and connection."
