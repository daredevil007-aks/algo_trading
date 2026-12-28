import functools, json, smtplib, time, urllib.parse, urllib.request
from email.message import EmailMessage
import firebase_admin
from firebase_admin import credentials, firestore
from google.api_core.exceptions import Conflict
from core.config import E

@functools.cache
def db():
    firebase_admin.initialize_app(credentials.Certificate(json.loads(E["FIREBASE_JSON"])))
    return firestore.client()

def run_ref(day):
    return db().collection("runs").document(day)

def lock(day):
    """Only one runner handles each trading day. A lock older than 45 minutes is a crashed run."""
    ref = run_ref(day)
    s = ref.get().to_dict()
    if s and s["status"] == "RUNNING" and time.time() - s["at"] > 2700:
        ref.delete()
    try:
        ref.create({"status": "RUNNING", "at": time.time()})
        return ref
    except Conflict:
        return None

def trades():
    return [d.to_dict() for d in db().collection("trades").stream()]

def save(t, **changes):
    t.update(changes)
    db().collection("trades").document(t["id"]).set(t)

def alert(title, body=""):
    print(title, body, sep="\n")
    try:
        data = urllib.parse.urlencode({"chat_id": E["TELEGRAM_CHAT_ID"], "text": f"{title}\n{body}"[:4000]}).encode()
        urllib.request.urlopen(f"https://api.telegram.org/bot{E['TELEGRAM_TOKEN']}/sendMessage", data, timeout=20)
    except Exception:
        print("Telegram failed")
    try:
        m = EmailMessage()
        m["Subject"], m["From"], m["To"] = title, E["GMAIL_USER"], E["GMAIL_USER"]
        m.set_content(body or title)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as s:
            s.login(E["GMAIL_USER"], E["GMAIL_APP_PASSWORD"])
            s.send_message(m)
    except Exception:
        print("Email failed")
