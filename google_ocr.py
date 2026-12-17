# google_ocr.py
# OPTIONAL reader: Google Cloud Vision DOCUMENT_TEXT_DETECTION (strong on handwriting).
# Needs internet + an API key. Turn it on in board_memory.py: OCR_ENGINE = "google"

import base64
import cv2
import requests

API_KEY = ""            # your Google Cloud Vision API key
LOW_CONFIDENCE = 0.35


def read_text(board, debug_name=None, settings=None):
    """Send the image to Google Vision -> one result per text line."""
    if not API_KEY:
        print("*** google_ocr: put your API key in google_ocr.py ***")
        return []
    ok, png = cv2.imencode(".png", board)
    body = {"requests": [{
        "image": {"content": base64.b64encode(png.tobytes()).decode("ascii")},
        "features": [{"type": "DOCUMENT_TEXT_DETECTION"}],
        "imageContext": {"languageHints": ["en"]}}]}
    try:
        reply = requests.post(f"https://vision.googleapis.com/v1/images:annotate?key={API_KEY}",
                              json=body, timeout=30).json()
    except Exception as error:
        print("Google Vision error:", error)
        return []
    answer = reply.get("responses", [{}])[0]
    if "error" in answer or "error" in reply:
        print("Google Vision error:", answer.get("error") or reply.get("error"))
        return []
    text = answer.get("fullTextAnnotation", {}).get("text", "")
    return [{"text": line.strip(), "confidence": 1.0, "important": False, "box": None}
            for line in text.splitlines() if line.strip()]
