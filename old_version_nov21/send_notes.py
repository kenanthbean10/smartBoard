# send_notes.py
# SEND the notes to the students automatically, for every saved page:
#   - lecture_notes.txt  (text)
#   - lecture_notes.html (one page: picture + text of all pages)
#   - Telegram group (if TELEGRAM_TOKEN and TELEGRAM_CHAT_ID are set)

import os
import html
import base64

TELEGRAM_TOKEN   = ""   # from @BotFather (leave "" = no Telegram)
TELEGRAM_CHAT_ID = ""   # your class group id, e.g. "-1001234567890"
NOTES_TXT  = "lecture_notes.txt"
NOTES_HTML = "lecture_notes.html"
LOW_CONFIDENCE = 0.35

_pages = []             # (number, image path, results)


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
             "</head><body><h1>Lecture notes</h1>"]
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


def _send_telegram_page(number, image_path, results):
    """Send the picture + text to the Telegram group."""
    if not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
        return False
    import requests
    api = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"
    text = f"📝 Page {number}\n" + ("\n".join(_line_text(r) for r in results)
                                   or "(no text recognized - see the picture)")
    try:
        with open(image_path, "rb") as photo:
            reply = requests.post(f"{api}/sendPhoto",
                                  data={"chat_id": TELEGRAM_CHAT_ID, "caption": text[:1024]},
                                  files={"photo": photo}, timeout=30)
        if len(text) > 1024:
            requests.post(f"{api}/sendMessage",
                          data={"chat_id": TELEGRAM_CHAT_ID, "text": text[:4096]}, timeout=30)
        if not reply.ok:
            print("Telegram error:", reply.text)
        return reply.ok
    except Exception as error:
        print("Telegram error:", error)
        return False


def publish_page(number, image_path, results):
    """Called by board_memory.py for every saved page."""
    _pages.append((number, image_path, results))
    with open(NOTES_TXT, "a", encoding="utf-8") as f:
        f.write(f"=== Page {number} ===\n")
        for r in results:
            f.write(_line_text(r) + "\n")
        f.write("\n")
    _write_html()
    sent = _send_telegram_page(number, image_path, results)
    print(f"Page {number} published -> {NOTES_TXT}, {NOTES_HTML}" + (", Telegram" if sent else ""))


def send_pdf(pdf_path):
    """At the end, send the full PDF to the group."""
    if not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID) or not os.path.exists(pdf_path):
        return
    import requests
    try:
        with open(pdf_path, "rb") as f:
            requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendDocument",
                          data={"chat_id": TELEGRAM_CHAT_ID, "caption": "Full lecture notes"},
                          files={"document": f}, timeout=60)
        print("PDF sent to Telegram.")
    except Exception as error:
        print("Telegram error:", error)