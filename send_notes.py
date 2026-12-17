# send_notes.py
# SEND the notes to the students automatically, for every saved page:
#   - EMAIL to the students: the clean board picture + the recognized text (one email per page),
#     and at the end of the lecture one email with the whole lecture as a PDF
#   - lecture_notes.txt  (text)
#   - lecture_notes.html (one page: picture + text of all pages)
#   - pages/page_N.txt   (the text of one page; copy it to page_N_color.gt.txt and
#                         correct it to measure the accuracy with accuracy_report.py)
#
# Test the email alone (no camera):   python send_notes.py
#
# EMAIL SETUP (once, about 3 minutes) - Gmail does NOT accept your normal password here:
#   1. Google Account -> Security -> turn on 2-Step Verification
#   2. Google Account -> Security -> App passwords -> create one called "Smart Board Notes"
#   3. Google shows a 16-letter code: put it in a file called email_password.txt
#      (this file is in .gitignore: it is never uploaded with the code)
#   4. Write the sending Gmail address in EMAIL_FROM below

import os
import html
import time
import base64
import smtplib
from email.message import EmailMessage
from email.utils import make_msgid

# ============================ SETTINGS ============================
EMAIL_TO        = ["kenanbasketball@gmail.com"]   # the students; more: ["a@gmail.com", "b@uvt.ro"]
EMAIL_FROM      = "thbeankenan@gmail.com"                  # the Gmail address that sends the notes (the teacher's)
PASSWORD_FILE   = "email_password.txt"  # the 16-letter Gmail APP password (not the normal one)
SMTP_SERVER     = "smtp.gmail.com"
SMTP_PORT       = 465                 # 465 = encrypted connection (SSL)
SEND_EVERY_PAGE = True                # True: one email per page | False: only the PDF at the end
COURSE_NAME     = "Computer Vision"   # appears in the email subject

NOTES_TXT  = "lecture_notes.txt"
NOTES_HTML = "lecture_notes.html"
LOW_CONFIDENCE = 0.35

_pages = []             # (number, image path, results)
_warned = False         # print the "email not set up" message only once


def start_new_lecture():
    """Empty the notes at the start of a new lecture."""
    _pages.clear()
    open(NOTES_TXT, "w", encoding="utf-8").close()
    _write_html()


def _line_text(r):
    star = "⭐ " if r["important"] else ""
    unsure = " (?)" if r["confidence"] < LOW_CONFIDENCE else ""
    return f"{star}{r['text']}{unsure}"


def _image_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def _write_html():
    """Rebuild the students' page with all pages so far."""
    parts = ["<html><head><meta charset='utf-8'><title>Lecture notes</title>"
             "<style>body{font-family:sans-serif;max-width:900px;margin:auto;padding:16px}"
             "img{width:100%;border:1px solid #ccc;border-radius:8px}"
             ".imp{background:#fff3c4;font-weight:bold} .unsure{color:#999}</style>"
             "</head><body><h1>Lecture notes</h1>"
             f"<p>{time.strftime('%d.%m.%Y %H:%M')} - clean board pictures + recognized text. "
             "Lines in yellow were underlined by the teacher (important).</p>"]
    if not _pages:
        parts.append("<p>No pages yet.</p>")
    for number, image_path, results in _pages:
        parts.append(f"<h2>Page {number}</h2>")
        if os.path.exists(image_path):
            parts.append(f"<img src='data:image/png;base64,{_image_base64(image_path)}'>")
        parts.append("<ul>")
        for r in results:
            css = "imp" if r["important"] else ("unsure" if r["confidence"] < LOW_CONFIDENCE else "")
            parts.append(f"<li class='{css}'>{html.escape(_line_text(r))}</li>")
        if not results:
            parts.append("<li class='unsure'>(no text recognized - see the picture)</li>")
        parts.append("</ul>")
    parts.append("</body></html>")
    with open(NOTES_HTML, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


# ============================ EMAIL ============================

def _password():
    """The app password: from the environment variable, or from email_password.txt."""
    secret = os.environ.get("SMART_BOARD_EMAIL_PASSWORD", "")
    if not secret and os.path.exists(PASSWORD_FILE):
        with open(PASSWORD_FILE, encoding="utf-8") as f:
            secret = f.read().strip()
    return secret.replace(" ", "")           # Google shows it as "abcd efgh ijkl mnop"


def email_ready():
    """True if everything needed to send emails is filled in."""
    global _warned
    missing = [name for name, value in (("EMAIL_FROM", EMAIL_FROM), ("EMAIL_TO", EMAIL_TO),
                                        (PASSWORD_FILE, _password())) if not value]
    if missing and not _warned:
        print("Email not set up yet (missing: " + ", ".join(missing) + ") - the notes are saved "
              "in files only. See the top of send_notes.py.")
        _warned = True
    return not missing


def _send_email(subject, text, html_body=None, image_path=None, attachments=()):
    """Build one email (text + optional HTML with the picture inside + files) and send it."""
    if not email_ready():
        return False
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = EMAIL_FROM
    if len(EMAIL_TO) == 1:
        msg["To"] = EMAIL_TO[0]
    else:                                     # many students: hidden copy, so nobody sees the
        msg["To"] = EMAIL_FROM                # other students' addresses
        msg["Bcc"] = ", ".join(EMAIL_TO)
    msg.set_content(text)                     # plain text for every email program
    if html_body:
        image_id = make_msgid()
        msg.add_alternative(html_body.replace("IMAGE_ID", image_id[1:-1]), subtype="html")
        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as f:   # the picture INSIDE the email (not only attached)
                msg.get_payload()[1].add_related(f.read(), "image", "png", cid=image_id)
    for path in attachments:
        if os.path.exists(path):
            with open(path, "rb") as f:
                kind = ("application", "pdf") if path.endswith(".pdf") else ("image", "png")
                msg.add_attachment(f.read(), maintype=kind[0], subtype=kind[1],
                                   filename=os.path.basename(path))
    try:
        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT, timeout=30) as server:
            server.login(EMAIL_FROM, _password())
            server.send_message(msg)
        return True
    except smtplib.SMTPAuthenticationError:
        print("Email error: Gmail refused the password. Use an APP password (Google Account -> "
              "Security -> 2-Step Verification -> App passwords), not your normal password.")
    except Exception as error:
        print("Email error:", error, "(is the internet on?)")
    return False


def _send_page_email(number, image_path, results):
    """One email per page: the clean board picture + the text."""
    date = time.strftime("%d.%m.%Y")
    lines = [_line_text(r) for r in results] or ["(no text recognized - see the picture)"]
    text = (f"Lecture notes - {COURSE_NAME} - {date}\nPage {number}\n\n" + "\n".join(lines) +
            "\n\n⭐ = underlined by the teacher (important), (?) = the program is not sure.\n"
            "Sent automatically by Smart Board Notes.")
    items = "".join(
        f"<li style='{'background:#fff3c4;font-weight:bold' if r['important'] else ''}'>"
        f"{html.escape(_line_text(r))}</li>" for r in results) or \
        "<li style='color:#999'>(no text recognized - see the picture)</li>"
    html_body = (f"<html><body style='font-family:sans-serif'>"
                 f"<h2>{html.escape(COURSE_NAME)} - page {number}</h2><p>{date}</p>"
                 f"<img src='cid:IMAGE_ID' style='max-width:100%;border:1px solid #ccc'>"
                 f"<h3>Text on the board</h3><ul>{items}</ul>"
                 f"<p style='color:#888'>⭐ / yellow = underlined by the teacher (important). "
                 f"Sent automatically by Smart Board Notes.</p></body></html>")
    return _send_email(f"Lecture notes - {COURSE_NAME} - page {number} ({date})",
                       text, html_body, image_path)


def publish_page(number, image_path, results):
    """Called by board_memory.py for every saved page."""
    _pages.append((number, image_path, results))
    with open(f"pages/page_{number}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(r["text"] for r in results) + "\n")
    with open(NOTES_TXT, "a", encoding="utf-8") as f:
        f.write(f"=== Page {number} ===\n")
        for r in results:
            f.write(_line_text(r) + "\n")
        f.write("\n")
    _write_html()
    sent = SEND_EVERY_PAGE and _send_page_email(number, image_path, results)
    print(f"Page {number} published -> {NOTES_TXT}, {NOTES_HTML}" +
          (f", email to {len(EMAIL_TO)} student(s)" if sent else ""))


def send_pdf(pdf_path):
    """At the end of the lecture: one email with the whole lecture (PDF + all the text)."""
    if not os.path.exists(pdf_path):
        return
    date = time.strftime("%d.%m.%Y")
    with open(NOTES_TXT, encoding="utf-8") as f:
        all_text = f.read()
    text = (f"Full lecture notes - {COURSE_NAME} - {date}\n{len(_pages)} page(s), the PDF is "
            f"attached.\n\n{all_text}\nSent automatically by Smart Board Notes.")
    if _send_email(f"Full lecture notes - {COURSE_NAME} ({date})", text,
                   attachments=[pdf_path]):
        print(f"PDF emailed to {len(EMAIL_TO)} student(s).")


# ============================ TEST (python send_notes.py) ============================
if __name__ == "__main__":
    print(f"Sending a test email from {EMAIL_FROM or '(EMAIL_FROM is empty)'} to {EMAIL_TO} ...")
    ok = _send_email("Smart Board Notes - test email",
                     "If you can read this, the email settings work.\n"
                     "The lecture notes will arrive like this after every page.",
                     "<html><body><h2>Smart Board Notes</h2>"
                     "<p>If you can read this, the email settings work. ✅</p></body></html>")
    print("Test email sent - check the inbox (and the spam folder)." if ok else "Not sent.")
