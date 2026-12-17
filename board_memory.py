# board_memory.py
# Smart Board Notes: camera -> clean board -> text -> sent to the students.
# ONE window: left = live camera, right = clean board, bottom = text sent to the students.
#
#   METHOD = "median" -> Method 1: temporal median (old baseline)
#   METHOD = "mask"   -> Method 2: AI person mask only
#   METHOD = "hybrid" -> Method 3: person mask + cell age
#   METHOD = "final"  -> Method 4: hybrid + "thin ink" rule (hands, arms, eraser, shadows)
#
# Keys: t = read text now        n = new page now (save + read + send)
#       m = detection view       s = save images     g = ground truth picture
#       r = reset corners        q = quit (last page + PDF are sent)
#
# The computer vision itself is in board_core.py (also used by benchmark.py).

import os
import sys
import csv
import glob
import json
import time
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image

import board_core as core
import send_notes

# ============================ SETTINGS ============================
VIDEO_SOURCE    = 0        # 0 = laptop webcam, 1 = phone webcam, or "lecture.mp4"
OCR_ENGINE      = "local"  # "local" (CRAFT + TrOCR) or "google" (needs a key in google_ocr.py)
METHOD          = "final"  # "median", "mask", "hybrid" or "final"
CORNERS_FILE    = "corners.json"
REUSE_CORNERS   = False    # True = use the corners from last time (same camera position)
CLEAR_OLD_PAGES = True

TEST_MODE      = False     # True = accuracy test: the screen tells you what to write,
TEST_SENTENCES = "test_sentences.txt"   # and the real text is saved next to every page
                                        # ("* " in front of a sentence = underline it)

SNAPSHOT_TIMES = [15, 30, 45]   # video file only: save the memory at these seconds
GT_TIME = None                  # video file only: save the real board at this second

MODEL_PATH       = "models/selfie_segmenter_landscape.tflite"
PERSON_THRESHOLD = 0.5
DILATE_SIZE      = 12
WORK_WIDTH       = 600

WINDOW           = "Smart Board Notes"
LIVE_MAX_WIDTH   = 640      # smaller window: fits a laptop screen at 150% zoom
LIVE_MAX_HEIGHT  = 560
PANEL_WIDTH      = 520
TEXT_LINES_SHOWN = 5
LOG_FILE         = "session_log.csv"

if OCR_ENGINE == "google":
    from google_ocr import read_text, LOW_CONFIDENCE
else:
    from ocr_reader import read_text, LOW_CONFIDENCE


def stop(message):
    print("\n*** PROBLEM:", message, "***\n")
    sys.exit(1)


# ===================== CHECKS AND A FRESH START =====================
if not os.path.exists(MODEL_PATH):
    stop(f"model file not found: {MODEL_PATH}. Run this from the CuriousMonkey folder.")
if isinstance(VIDEO_SOURCE, str) and not os.path.exists(VIDEO_SOURCE):
    stop(f"video file not found: {VIDEO_SOURCE}.")

os.makedirs("pages", exist_ok=True)
if CLEAR_OLD_PAGES and glob.glob("pages/page_*"):       # keep old pages: move, don't delete
    archive = os.path.join("pages_old", time.strftime("lecture_%Y%m%d_%H%M%S"))
    os.makedirs(archive, exist_ok=True)
    for old in glob.glob("pages/page_*"):
        os.replace(old, os.path.join(archive, os.path.basename(old)))
    print("Old pages moved to", archive)
send_notes.start_new_lecture()

sentences = []
if TEST_MODE:
    if not os.path.exists(TEST_SENTENCES):
        stop(f"{TEST_SENTENCES} not found (needed for TEST_MODE).")
    with open(TEST_SENTENCES, encoding="utf-8") as f:
        blocks = f.read().strip().split("\n\n")          # sentences are separated by empty lines
    sentences = [b.strip() for b in blocks if b.strip()]

with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(["seconds", "event", "page", "detail"])


def log(now, event, page="", detail=""):
    """Write every decision in session_log.csv (to count correct / false pages later)."""
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([f"{now:.1f}", event, page, detail])


# ===================== LOAD THE PERSON MODEL (once) =====================
options = mp.tasks.vision.ImageSegmenterOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    output_confidence_masks=True)
segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)


# ======================== HELPER FUNCTIONS ========================

def order_points(pts):
    """Sort 4 clicks: top-left, top-right, bottom-right, bottom-left."""
    pts = np.float32(pts)
    s = pts.sum(axis=1)                 # x + y: smallest = top-left, biggest = bottom-right
    d = pts[:, 1] - pts[:, 0]           # y - x: smallest = top-right, biggest = bottom-left
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)],
                       pts[np.argmax(s)], pts[np.argmax(d)]])


def get_person_mask(frame_bgr, timestamp_ms):
    """AI (MediaPipe selfie segmenter): 255 where a person is."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = segmenter.segment_for_video(mp_image, timestamp_ms)
    conf = np.squeeze(result.confidence_masks[-1].numpy_view())
    mask = (conf > PERSON_THRESHOLD).astype(np.uint8) * 255
    if mask.shape[:2] != frame_bgr.shape[:2]:
        mask = cv2.resize(mask, (frame_bgr.shape[1], frame_bgr.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DILATE_SIZE, DILATE_SIZE))
    return cv2.dilate(mask, kernel)


def tint(image, mask, color):
    """Color the pixels of a mask (50% transparent)."""
    out = image.copy()
    sel = mask > 0
    out[sel] = (0.5 * out[sel] + 0.5 * np.array(color)).astype(np.uint8)
    return out


def to_display(results):
    return [(r["text"] + ("  (?)" if r["confidence"] < LOW_CONFIDENCE else ""), r["important"])
            for r in results]


def save_page(color_board, number):
    color_path = f"pages/page_{number}_color.png"
    cv2.imwrite(color_path, core.normalize_colors(color_board))
    cv2.imwrite(f"pages/page_{number}_bw.png", 255 - core.find_ink(color_board))
    cv2.imwrite(f"pages/page_{number}_important.png", core.mark_important(color_board)[0])
    return color_path


def new_page(image, reason, now):
    """Save the page, read the text, send it to the students."""
    global text_lines, last_page
    number = len(pages) + 1
    path = save_page(image, number)
    print(f"Page {number} saved ({reason}). Reading the text (a few seconds)...")
    results = read_text(image)
    send_notes.publish_page(number, path, results)
    text_lines = to_display(results)
    pages.append(path)
    last_page = image.copy()
    log(now, "page_saved", number, reason)
    if TEST_MODE and number <= len(sentences):          # the real text, for accuracy_report.py
        with open(f"pages/page_{number}_color.gt.txt", "w", encoding="utf-8") as f:
            f.write(sentences[number - 1] + "\n")


def is_new_page(image):
    """A page is worth saving if it has writing and is not the same as the last page."""
    if not core.has_writing(image):
        return False, "nothing written"
    if last_page is not None and core.ink_overlap(image, last_page) >= core.DUPLICATE_OVERLAP:
        return False, "same writing as the last page"
    return True, ""


def make_dashboard(display, panel, panel_name, text_lines):
    live = cv2.resize(display, (live_w, live_h))
    if panel is None:
        right = np.full((live_h, PANEL_WIDTH, 3), 40, np.uint8)
        cv2.putText(right, "Click the 4 corners", (20, live_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(right, "on the LEFT image", (20, live_h // 2 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    else:
        scale = min(live_h / panel.shape[0], PANEL_WIDTH / panel.shape[1])
        new_w = max(1, int(panel.shape[1] * scale))
        new_h = max(1, int(panel.shape[0] * scale))
        right = cv2.resize(panel, (new_w, new_h))
        right = cv2.copyMakeBorder(right, 0, live_h - new_h, 0, PANEL_WIDTH - new_w,
                                   cv2.BORDER_CONSTANT, value=(40, 40, 40))
    cv2.putText(live, "LIVE", (10, live_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(right, panel_name, (10, live_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 2)
    top_row = np.hstack([live, right])

    shown = text_lines[-TEXT_LINES_SHOWN:]
    text_h = 45 + 32 * max(1, len(shown))
    text_area = np.full((text_h, top_row.shape[1], 3), 255, np.uint8)
    if TEST_MODE:                        # the instruction is the FIRST line: always visible
        k = len(pages)
        if k < len(sentences):
            text = sentences[k].replace("* ", "").replace("\n", " / ")
            underline = "* " in sentences[k]           # "* " in test_sentences.txt = important
            header = (f"TEST {k + 1}/{len(sentences)} - WRITE: {text}"
                      + ("  + UNDERLINE IT" if underline else "") + "  (hand away, then n)")
        else:
            header = "TEST DONE - press q"
        cv2.putText(text_area, header, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 0, 0), 2)
    else:
        cv2.putText(text_area, "TEXT SENT TO STUDENTS  (t = read now, n = new page, * = important)",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 90), 2)
    if not shown:
        cv2.putText(text_area, "(nothing yet)", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 150, 150), 2)
    for i, (text, important) in enumerate(shown):
        color = (0, 0, 220) if important else (0, 0, 0)
        cv2.putText(text_area, ("* " if important else "  ") + text, (10, 65 + 32 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return np.vstack([top_row, text_area])


# ============================ INPUT ============================
IS_FILE = isinstance(VIDEO_SOURCE, str)
if IS_FILE:
    cap = cv2.VideoCapture(VIDEO_SOURCE)
else:
    cap = cv2.VideoCapture(VIDEO_SOURCE, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    stop(f"cannot open {VIDEO_SOURCE}.")

ok, frame = cap.read()
if not ok:
    stop(f"no image from {VIDEO_SOURCE}.")

display_scale = min(LIVE_MAX_WIDTH / frame.shape[1], LIVE_MAX_HEIGHT / frame.shape[0])
live_w = int(frame.shape[1] * display_scale)
live_h = int(frame.shape[0] * display_scale)

# ========================= CORNERS =========================
points = []
if REUSE_CORNERS and os.path.exists(CORNERS_FILE):
    with open(CORNERS_FILE) as f:
        points = [tuple(p) for p in json.load(f)]


def on_mouse_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4 and x < live_w and y < live_h:
        real_x, real_y = int(x / display_scale), int(y / display_scale)
        points.append((real_x, real_y))
        print(f"Corner {len(points)}: ({real_x}, {real_y})")


cv2.namedWindow(WINDOW)
cv2.setMouseCallback(WINDOW, on_mouse_click)
print(f"Method: {METHOD} | reader: {OCR_ENGINE} | input: {VIDEO_SOURCE}"
      + (" | TEST MODE" if TEST_MODE else ""))
print("Click the 4 corners of the writing area (paper/board), on the LEFT image.")
print("Keys: t = read now, n = new page, m = detection view, s = save, r = reset, q = quit")

# ===================== STATE =====================
pages = []
last_page = None
M = M_inv = None
mem = detector = board = None
show_detection = False
text_lines = []
panel_cache = None

start = time.monotonic()
last_ts = -1
frame_count = 0
save_count = 0
next_snap = 0
gt_saved = False
counts = {"erase": 0, "ignored": 0}

# ============================ MAIN LOOP ============================
while True:
    if not ok:
        print("End of video." if IS_FILE else "Error: no frame from the camera.")
        break
    frame_count += 1

    now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if IS_FILE else time.monotonic() - start
    ts = max(int(now * 1000), last_ts + 1)              # MediaPipe needs increasing times
    last_ts = ts
    person = get_person_mask(frame, ts)

    # ---- 4 corners clicked: straighten the board and start the memory ----
    if len(points) == 4 and M is None:
        with open(CORNERS_FILE, "w") as f:
            json.dump(points, f)
        tl, tr, br, bl = src = order_points(points)
        real_w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
        real_h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
        out_w, out_h = WORK_WIDTH, max(core.CELL, int(WORK_WIDTH * real_h / max(real_w, 1)))
        dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
        M = cv2.getPerspectiveTransform(src, dst)
        M_inv = np.linalg.inv(M)
        first = cv2.warpPerspective(frame, M, (out_w, out_h))
        mem, detector = core.BoardMemory(first, METHOD), core.PageDetector()
        print("Board ready:", out_w, "x", out_h, "- keep your hands away for 1 second.")

    # ---- every frame: update the clean board and look for an erase ----
    if mem is not None:
        board = cv2.warpPerspective(frame, M, (out_w, out_h))
        person_board = cv2.warpPerspective(person, M, (out_w, out_h), flags=cv2.INTER_NEAREST)
        if METHOD == "median":
            person_board[:] = 0
        before, ink_before = mem.memory.copy(), mem.memory_ink.copy()
        erased = mem.update(board, person_board, now)
        page = None
        if METHOD != "median":
            page = detector.step(erased, now, before, ink_before, mem.memory_ink, last_page)
        if detector.message:
            print(detector.message)
            if page is None:
                counts["ignored"] += 1
                log(now, "ignored", "", detector.message)
        if page is not None:
            counts["erase"] += 1
            new_page(page, "erase detected", now)

        if IS_FILE:
            while next_snap < len(SNAPSHOT_TIMES) and now >= SNAPSHOT_TIMES[next_snap]:
                cv2.imwrite(f"memory_{METHOD}_{SNAPSHOT_TIMES[next_snap]}s.png", mem.memory)
                next_snap += 1
            if GT_TIME is not None and not gt_saved and now >= GT_TIME:
                cv2.imwrite("gt_board.png", board)
                gt_saved = True

    # ---- the window ----
    display = tint(frame, person, (0, 0, 255))                   # red = AI person mask
    if mem is not None and mem.thick.any():                      # orange = thin-ink rule
        thick_frame = cv2.warpPerspective(mem.thick, M_inv, (frame.shape[1], frame.shape[0]),
                                          flags=cv2.INTER_NEAREST)
        display = tint(display, thick_frame, (0, 140, 255))
    for p in points:
        cv2.circle(display, (int(p[0]), int(p[1])), 10, (0, 255, 0), -1)
    status = f"{METHOD} | pages sent: {len(pages)}"
    if detector is not None and detector.active:
        status += f" | erasing: {len(detector.cells)} cells"
    cv2.putText(display, status, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    if mem is None:
        panel, panel_name = None, ""
    elif show_detection:
        panel = tint(tint(board, person_board, (0, 0, 255)), mem.thick, (0, 140, 255))
        panel_name = "DETECTION: red = person (AI), orange = hand/arm/shadow (m)"
    else:
        if panel_cache is None or frame_count % 3 == 0:          # every 3rd frame is enough
            panel_cache = core.mark_important(mem.memory)[0]
        panel, panel_name = panel_cache, "CLEAN BOARD (m)"
    cv2.imshow(WINDOW, make_dashboard(display, panel, panel_name, text_lines))

    # ---- keys ----
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('m'):
        show_detection = not show_detection
    if key == ord('t') and mem is not None:
        print("Reading the board... (a few seconds)")
        text_lines = to_display(read_text(mem.memory))
        for text, important in text_lines:
            print(("* " if important else "  ") + text)
        if not text_lines:
            print("No text found (write bigger/darker, or check the 4 corners).")
            text_lines = [("(no text found - write bigger/darker, or check the corners)", False)]
    if key == ord('n') and mem is not None:
        ok_page, why = is_new_page(mem.memory)
        if ok_page:
            new_page(mem.memory, "n key", now)
        else:
            print(f"No new page: {why}.")
    if key == ord('r'):
        points.clear()
        M = M_inv = mem = detector = None
        panel_cache = None
        text_lines = []
        print("Reset. Click the 4 corners again.")
    if key == ord('s') and mem is not None:
        cv2.imwrite(f"memory_compare_{save_count}.jpg", np.hstack([board, mem.memory]))
        cv2.imwrite(f"clear_view_{save_count}.png", mem.memory)
        print(f"Saved memory_compare_{save_count}.jpg and clear_view_{save_count}.png")
        save_count += 1
    if key == ord('g') and mem is not None:
        cv2.imwrite("gt_board.png", board)
        print("Saved gt_board.png (take it when nobody is in front of the board)")

    if not (IS_FILE and len(points) < 4):
        ok, frame = cap.read()

cap.release()
cv2.destroyAllWindows()
segmenter.close()

# ============================ FINISH ============================
if mem is not None:
    ok_page, why = is_new_page(mem.memory)
    if ok_page:
        new_page(mem.memory, "end of lecture", now)
    else:
        print(f"Last board not saved: {why}.")

if pages:
    images = [Image.open(f).convert("RGB") for f in pages]
    images[0].save("lecture_notes.pdf", save_all=True, append_images=images[1:])
    send_notes.send_pdf("lecture_notes.pdf")
    print(f"\nDONE: {len(pages)} page(s) -> lecture_notes.txt, lecture_notes.html, lecture_notes.pdf")
    print(f"Erases detected: {counts['erase']} | ignored events: {counts['ignored']} "
          f"| details in {LOG_FILE}")
else:
    print("No pages to send.")
