# board_memory.py
# Smart Board Notes: camera -> clean board -> text -> sent to the students.
# ONE window: left = live camera, right = clean board, bottom = text sent to students.
#
#   METHOD = "median" -> Method 1, "mask" -> Method 2, "hybrid" -> Method 3 (my hybrid)
#
# Keys: t = read text now | m = switch right panel (clean view / cell memory)
#       s = save images | g = ground truth | r = reset corners | q = quit and send

import os
import sys
import glob
import json
import time
from collections import deque
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image

import send_notes


# ============================ SETTINGS ============================
VIDEO_SOURCE    = 0        # 0 = laptop webcam, 1 = phone webcam, or "board_test.mp4"
OCR_ENGINE      = "local"  # "local" (CRAFT + TrOCR) or "google" (needs key)
CORNERS_FILE    = "corners.json"
REUSE_CORNERS   = False
METHOD          = "hybrid"
CLEAR_OLD_PAGES = True

SNAPSHOT_TIMES = [15, 30, 45]
GT_TIME = None

MODEL_PATH       = "models/selfie_segmenter_landscape.tflite"
PERSON_THRESHOLD = 0.5
DILATE_SIZE      = 12

WORK_WIDTH    = 600
CELL          = 16
CHANGE_THRESH = 10
AGE_THRESH    = 5
USE_AGE       = (METHOD == "hybrid")
MEDIAN_EVERY  = 15
MEDIAN_SIZE   = 30

BLOCK_SIZE = 151
C_VALUE    = 15            # NEW: a bit stricter, so faint strokes don't flicker

MIN_CELL_INK     = 25
LOST_RATIO       = 0.6
ERASE_FRACTION   = 0.20
MIN_ERASED_CELLS = 20
RECENT_COVER_S   = 10.0
EVENT_TIMEOUT_S  = 3.0
COOLDOWN_S       = 5.0
CLEAR_STILL_DIFF = 3.0

UNDERLINE_MIN_LEN    = 120
UNDERLINE_MAX_THICK  = 25
UNDERLINE_TEXT_INK   = 30
TEXT_ABOVE           = 60
UNDERLINE_EDGE       = 0.08   # NEW: ignore lines in the top/bottom 8% (paper edge, printed header)
UNDERLINE_MAX_WIDTH  = 0.85   # NEW: a line across 85%+ of the paper = printed line, not underline

WINDOW           = "Smart Board Notes"
LIVE_MAX_WIDTH   = 760
LIVE_MAX_HEIGHT  = 560
PANEL_WIDTH      = 600
TEXT_LINES_SHOWN = 8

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
if CLEAR_OLD_PAGES:
    for old in glob.glob("pages/page_*.png"):
        os.remove(old)
send_notes.start_new_lecture()


# ===================== LOAD THE PERSON MODEL (once) =====================
options = mp.tasks.vision.ImageSegmenterOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    output_confidence_masks=True)
segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)


# ======================== HELPER FUNCTIONS ========================

def order_points(pts):
    pts = np.float32(pts)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)],
                       pts[np.argmax(s)], pts[np.argmax(d)]])


def get_person_mask(frame_bgr, timestamp_ms):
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


def find_ink(board):
    darkness = 255 - board.min(axis=2).astype(np.int16)
    saturation = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.int16)
    ink_score = np.clip(darkness + saturation, 0, 255).astype(np.uint8)
    view = cv2.GaussianBlur(255 - ink_score, (5, 5), 0)
    return cv2.adaptiveThreshold(view, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, BLOCK_SIZE, C_VALUE)


def normalize_colors(board):
    background = cv2.dilate(board, np.ones((25, 25), np.uint8))
    background = cv2.GaussianBlur(background, (31, 31), 0)
    out = board.astype(np.float32) / np.maximum(background.astype(np.float32), 1) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def find_underlines(ink):
    """Underlines = long, THIN horizontal lines with writing just above them.
    NEW: not in the top/bottom margins, and not across the whole paper (printed lines)."""
    H, W = ink.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (UNDERLINE_MIN_LEN, 1))
    candidates = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = np.zeros_like(candidates)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h > UNDERLINE_MAX_THICK:
            continue                                         # too thick: not a pen line
        if y < UNDERLINE_EDGE * H or y > (1 - UNDERLINE_EDGE) * H:
            continue                                         # NEW: paper edge / header
        if w > UNDERLINE_MAX_WIDTH * W:
            continue                                         # NEW: printed line across the page
        top = max(0, y - TEXT_ABOVE)
        if np.count_nonzero(ink[top:y, x:x + w]) < UNDERLINE_TEXT_INK:
            continue                                         # nothing written above
        cv2.drawContours(kept, [c], -1, 255, -1)
        boxes.append((x, top, w, y - top))
    return kept, boxes


def count_written_cells(ink):
    count = 0
    for y in range(0, ink.shape[0], CELL):
        for x in range(0, ink.shape[1], CELL):
            if np.count_nonzero(ink[y:y + CELL, x:x + CELL]) >= MIN_CELL_INK:
                count += 1
    return count


def update_memory(memory, memory_ink, board, board_ink, prev_board, person_board,
                  age, covered_time, now):
    erased = []
    h, w = board.shape[:2]
    for y in range(0, h, CELL):
        for x in range(0, w, CELL):
            cy, cx = y // CELL, x // CELL
            area = (slice(y, y + CELL), slice(x, x + CELL))
            if person_board[area].any():
                age[cy, cx] = 0
                covered_time[cy, cx] = now
                continue
            diff = np.mean(cv2.absdiff(board[area], prev_board[area]))
            age[cy, cx] = age[cy, cx] + 1 if diff < CHANGE_THRESH else 1
            if USE_AGE and age[cy, cx] < AGE_THRESH:
                continue
            old_ink = memory_ink[area] > 0
            new_ink = board_ink[area] > 0
            old_count = np.count_nonzero(old_ink)
            teacher_was_here = now - covered_time[cy, cx] < RECENT_COVER_S
            if old_count >= MIN_CELL_INK and teacher_was_here:
                lost = np.count_nonzero(old_ink & ~new_ink)
                if lost / old_count >= LOST_RATIO:
                    erased.append((cy, cx))
            memory[area] = board[area]
            memory_ink[area] = board_ink[area]
    return erased


def mark_important(color_board):
    lines, boxes = find_underlines(find_ink(color_board))
    marked = normalize_colors(color_board)
    marked[lines > 0] = (0, 0, 255)
    for (x, y, w, h) in boxes:
        cv2.rectangle(marked, (x, y), (x + w, y + h), (0, 200, 255), 2)
    return marked, boxes


def save_page(color_board, number):
    color_path = f"pages/page_{number}_color.png"
    cv2.imwrite(color_path, normalize_colors(color_board))
    cv2.imwrite(f"pages/page_{number}_bw.png", 255 - find_ink(color_board))
    cv2.imwrite(f"pages/page_{number}_important.png", mark_important(color_board)[0])
    return color_path


def to_display(results):
    return [(r["text"] + ("  (?)" if r["confidence"] < LOW_CONFIDENCE else ""), r["important"])
            for r in results]


def save_read_and_send(color_board, number):
    color_path = save_page(color_board, number)
    print(f"Page {number} saved. Reading the text (a few seconds)...")
    results = read_text(color_board)
    send_notes.publish_page(number, color_path, results)
    return color_path, to_display(results)


def best_view():
    return last_clear if last_clear is not None else memory


def really_erased():
    """Sanity checks before saving a page:
    1. erasing REMOVES writing: the board must now have clearly less written cells
    2. the saved picture must contain real writing (no empty pages)"""
    less_now = count_written_cells(memory_ink) <= (1 - ERASE_FRACTION) * written_at_start
    has_writing = (snapshot is not None
                   and count_written_cells(find_ink(snapshot)) >= MIN_ERASED_CELLS)
    return less_now and has_writing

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
    cv2.putText(text_area, "TEXT SENT TO STUDENTS  (auto on each page, t = read now, * = important)",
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
print(f"Method: {METHOD} | reader: {OCR_ENGINE} | input: {VIDEO_SOURCE}")
print("Click the 4 corners around ALL the writing area, on the LEFT image.")
print("Keys: t = read now, m = memory view, s = save, g = ground truth, r = reset, q = quit")

# ===================== STATE =====================
pages = []
M = None
memory = memory_ink = prev_board = age = covered_time = board = None
last_clear = None
show_memory = False
samples = deque(maxlen=MEDIAN_SIZE)
text_lines = []

erase_active = False
erased_cells = set()
snapshot = None
written_at_start = 0
last_erase_time = 0.0
cooldown_until = 0.0

start = time.monotonic()
last_ts = -1
frame_count = 0
save_count = 0
next_snap = 0
gt_saved = False

# ============================ MAIN LOOP ============================
while True:
    if not ok:
        print("End of video." if IS_FILE else "Error: no frame from the camera.")
        break
    frame_count += 1

    now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if IS_FILE else time.monotonic() - start
    ts = max(int(now * 1000), last_ts + 1)
    last_ts = ts
    person = get_person_mask(frame, ts)

    if len(points) == 4 and M is None:
        with open(CORNERS_FILE, "w") as f:
            json.dump(points, f)
        tl, tr, br, bl = src = order_points(points)
        real_w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
        real_h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
        out_w, out_h = WORK_WIDTH, max(CELL, int(WORK_WIDTH * real_h / max(real_w, 1)))
        dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
        M = cv2.getPerspectiveTransform(src, dst)
        first = cv2.warpPerspective(frame, M, (out_w, out_h))
        memory, memory_ink, prev_board = first.copy(), find_ink(first), first.copy()
        last_clear = first.copy()
        grid = ((out_h + CELL - 1) // CELL, (out_w + CELL - 1) // CELL)
        age = np.zeros(grid, dtype=int)
        covered_time = np.full(grid, -1e9)
        print("Board ready:", out_w, "x", out_h)

    if M is not None:
        board = cv2.warpPerspective(frame, M, (out_w, out_h))
        board_ink = find_ink(board)
        person_board = cv2.warpPerspective(person, M, (out_w, out_h), flags=cv2.INTER_NEAREST)

        if not person_board.any() and np.mean(cv2.absdiff(board, prev_board)) < CLEAR_STILL_DIFF:
            last_clear = board.copy()

        before, ink_before = memory.copy(), memory_ink.copy()
        if METHOD == "median":
            if frame_count % MEDIAN_EVERY == 0:
                samples.append(board)
                memory[:] = np.median(np.stack(samples), axis=0).astype(np.uint8)
                memory_ink[:] = find_ink(memory)
            erased = []
        else:
            erased = update_memory(memory, memory_ink, board, board_ink, prev_board,
                                   person_board, age, covered_time, now)
        prev_board = board

        if now < cooldown_until:
            erased = []
        if erased:
            if not erase_active:
                erase_active = True
                snapshot = last_clear.copy() if last_clear is not None else before
                written_at_start = count_written_cells(ink_before)
                erased_cells = set()
            erased_cells.update(erased)
            last_erase_time = now
        elif erase_active and now - last_erase_time > EVENT_TIMEOUT_S:
            print(f"Small correction ({len(erased_cells)} cells) - no new page.")
            erase_active, erased_cells = False, set()
        if (erase_active and len(erased_cells) >= MIN_ERASED_CELLS
                and len(erased_cells) >= ERASE_FRACTION * written_at_start
                and really_erased()):                       # NEW: the board REALLY has less writing
            path, text_lines = save_read_and_send(snapshot, len(pages) + 1)
            pages.append(path)
            erase_active, erased_cells = False, set()
            cooldown_until = now + COOLDOWN_S

        if IS_FILE:
            while next_snap < len(SNAPSHOT_TIMES) and now >= SNAPSHOT_TIMES[next_snap]:
                cv2.imwrite(f"memory_{METHOD}_{SNAPSHOT_TIMES[next_snap]}s.png", memory)
                next_snap += 1
            if GT_TIME is not None and not gt_saved and now >= GT_TIME:
                cv2.imwrite("gt_board.png", board)
                gt_saved = True

    display = frame.copy()
    display[person > 0] = (0.5 * display[person > 0] + [0, 0, 127]).astype(np.uint8)
    for p in points:
        cv2.circle(display, (int(p[0]), int(p[1])), 10, (0, 255, 0), -1)
    status = f"{METHOD} | pages sent: {len(pages)}"
    if erase_active:
        status += f" | erasing: {len(erased_cells)} cells"
    cv2.putText(display, status, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    if M is None:
        panel, panel_name = None, ""
    elif show_memory:
        panel, panel_name = mark_important(memory)[0], "CELL MEMORY (m)"
    else:
        panel, panel_name = mark_important(best_view())[0], "CLEAN BOARD (m)"
    cv2.imshow(WINDOW, make_dashboard(display, panel, panel_name, text_lines))

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('m'):
        show_memory = not show_memory
    if key == ord('t') and M is not None:
        print("Reading the board... (a few seconds)")
        text_lines = to_display(read_text(best_view()))
        for text, important in text_lines:
            print(("* " if important else "  ") + text)
    if key == ord('r'):
        points.clear()
        M = None
        last_clear = None
        text_lines = []
        erase_active, erased_cells = False, set()
        print("Reset. Click the 4 corners again.")
    if key == ord('s') and M is not None:
        cv2.imwrite(f"memory_compare_{save_count}.jpg",
                    np.hstack([board, normalize_colors(memory)]))
        cv2.imwrite(f"clear_view_{save_count}.png", best_view())
        print(f"Saved memory_compare_{save_count}.jpg and clear_view_{save_count}.png")
        save_count += 1
    if key == ord('g') and M is not None:
        cv2.imwrite("gt_board.png", board)

    if not (IS_FILE and len(points) < 4):
        ok, frame = cap.read()

cap.release()
cv2.destroyAllWindows()
segmenter.close()

final = best_view()
if final is not None and count_written_cells(find_ink(final)) >= MIN_ERASED_CELLS:
    path, _ = save_read_and_send(final, len(pages) + 1)
    pages.append(path)

if pages:
    images = [Image.open(f).convert("RGB") for f in pages]
    images[0].save("lecture_notes.pdf", save_all=True, append_images=images[1:])
    send_notes.send_pdf("lecture_notes.pdf")
    print(f"\nDONE: {len(pages)} page(s) -> lecture_notes.txt, lecture_notes.html, lecture_notes.pdf")
else:
    print("No pages to send.")