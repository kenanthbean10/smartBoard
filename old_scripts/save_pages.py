# board_memory.py
# Smart Board Notes - the NEW method (it replaces the old "median" method).
#
# THE BIG IDEA, in plain words:
#   1. In every frame, an AI model (MediaPipe) finds WHERE the teacher is.
#   2. We keep a "board memory": a clean picture of the board.
#   3. We update the memory only where the teacher is NOT standing,
#      and only where the picture has stayed still for a few frames.
#   4. We watch every small square ("cell") of the board. If the OLD ink
#      disappears from many cells, the teacher erased the board,
#      so we save a page BEFORE the writing is lost.
#   5. We find UNDERLINES (morphological opening) to know which text
#      the teacher marked as important.
#   6. Ink = DARK or COLORFUL pixels, so light markers (yellow) are found too.
#
#   USE_AGE = False -> Method 2: person mask only   (like Sales & Giani, 2024)
#   USE_AGE = True  -> Method 3: mask + cell age    (hybrid, inspired by He & Zhang)

import os                         # to create the "pages" folder
import time                       # clock: for MediaPipe timestamps and timers
import cv2                        # OpenCV: camera, images, drawing
import numpy as np                # NumPy: math on images (images are arrays)
import mediapipe as mp            # Google's AI library (finds the person)
from PIL import Image             # Pillow: to build the PDF at the end


# ============================ SETTINGS ============================
# All the numbers you may want to change are here, in ONE place,
# so you never have to search the code for them.

# --- Finding the teacher ---
MODEL_PATH       = "models/selfie_segmenter_landscape.tflite"   # the AI "brain"
PERSON_THRESHOLD = 0.5   # if the model is more than 50% sure -> it's a person
DILATE_SIZE      = 25    # make the person area bigger, to cover the edges

# --- Board memory ---
WORK_WIDTH    = 600      # the straight board is always made 600 pixels wide
CELL          = 16       # the board is split into 16x16-pixel squares ("cells")
CHANGE_THRESH = 10       # average change (0-255) that means "this cell changed"
AGE_THRESH    = 5        # a cell must stay still for 5 frames before we trust it
USE_AGE       = True     # False = Method 2 (mask only), True = Method 3 (hybrid)

# --- Finding ink (the writing) ---
BLOCK_SIZE = 151         # neighborhood size for adaptive threshold (must be odd!)
C_VALUE    = 10          # how much "more inky" than its neighbors = ink
                         # lower (e.g. 5) = finds faint yellow better, but more noise

# --- Erase detection and pages ---
MIN_CELL_INK     = 10    # a cell "has writing" if it has at least 10 ink pixels
LOST_RATIO       = 0.5   # a cell is "erased" if 50% or more of its OLD ink is gone
ERASE_FRACTION   = 0.20  # page rule 1: at least 20% of the written cells erased
MIN_ERASED_CELLS = 20    # page rule 2: at least 20 cells erased (not a tiny fix)
EVENT_TIMEOUT_S  = 3.0   # no new erasing for 3 seconds -> it was just a correction
COOLDOWN_S       = 3.0   # after saving a page, ignore erasing for 3 seconds

# --- Underlines (important text) ---
UNDERLINE_MIN_LEN = 60   # a line must be at least 60 px long (about 4-5 letters)
TEXT_ABOVE        = 45   # how many pixels above the line we treat as "the important text"

# --- Display ---
DISPLAY_SCALE = 0.6      # the live camera window is shown at 60% of its size


# ===================== LOAD THE AI MODEL (once) =====================
# Loading the model takes a moment, so we do it ONE time, before the loop.
options = mp.tasks.vision.ImageSegmenterOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,   # frames come one after another
    output_confidence_masks=True)                     # give us "how sure" per pixel
segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)


# ======================== HELPER FUNCTIONS ========================
# Each function is a small machine with ONE job: input goes in, output comes out.

def order_points(pts):
    """Sort 4 clicked points into: top-left, top-right, bottom-right, bottom-left.
    Why: so you can click the corners in ANY order."""
    pts = np.float32(pts)
    s = pts.sum(axis=1)            # x + y: smallest = top-left, biggest = bottom-right
    d = pts[:, 1] - pts[:, 0]      # y - x: smallest = top-right, biggest = bottom-left
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)],
                       pts[np.argmax(s)], pts[np.argmax(d)]])


def get_person_mask(frame_bgr, timestamp_ms):
    """Ask the AI model WHERE the person is.
    Returns a mask: 255 (white) = person, 0 (black) = not a person."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)          # OpenCV is BGR, MediaPipe wants RGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = segmenter.segment_for_video(mp_image, timestamp_ms)
    conf = np.squeeze(result.confidence_masks[-1].numpy_view())   # 0.0-1.0 "is it a person?"
    mask = (conf > PERSON_THRESHOLD).astype(np.uint8) * 255   # yes/no -> 255/0
    # Grow the mask a little ("puffy jacket"), because the model's edges are not perfect
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DILATE_SIZE, DILATE_SIZE))
    return cv2.dilate(mask, kernel)


def find_ink(board):
    """Find the writing. Returns a mask: 255 = ink, 0 = empty board.
    A pixel is ink if it is DARK (black/blue markers)
    OR COLORFUL (yellow/green markers, even when they look bright).
    Why: a webcam makes light colors (yellow) almost as bright as the paper,
    but they are still much more COLORFUL than white paper."""
    darkness = 255 - board.min(axis=2)                 # high = dark in at least one channel
    hsv = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)       # HSV = Hue, Saturation, Value
    saturation = hsv[:, :, 1]                          # channel 1 = how colorful (0-255)
    ink_score = np.maximum(darkness, saturation)       # dark OR colorful -> high score
    # adaptiveThreshold works with "dark = ink", so we flip the score back (255 - score)
    view = cv2.GaussianBlur(255 - ink_score, (5, 5), 0)   # smooth away tiny noise dots
    # Compare each pixel with its OWN neighborhood (handles shadows).
    # THRESH_BINARY_INV = "darker than the neighborhood -> 255" (ink = white in the mask)
    return cv2.adaptiveThreshold(view, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, BLOCK_SIZE, C_VALUE)


def normalize_colors(board):
    """Make the board look like a clean COLOR scan: white background, strong colors.
    Step 1: estimate the empty board (the lighting) by removing the strokes.
    Step 2: divide the image by it: board -> white, ink keeps its color."""
    kernel = np.ones((25, 25), np.uint8)              # bigger than a marker stroke
    background = cv2.dilate(board, kernel)            # "max filter": dark strokes vanish
    background = cv2.GaussianBlur(background, (31, 31), 0)   # smooth the lighting
    out = board.astype(np.float32) / np.maximum(background.astype(np.float32), 1) * 255
    return np.clip(out, 0, 255).astype(np.uint8)      # keep values between 0 and 255


def find_underlines(ink):
    """Find underlines with MORPHOLOGICAL OPENING.
    Opening = erode (shrink) then dilate (grow back) with the same kernel.
    The kernel is a long flat line: only long horizontal ink survives,
    letters are too short and disappear.
    Returns: the underline mask, and a list of boxes (x, y, w, h)
    around the TEXT ABOVE each underline (the 'important' part)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (UNDERLINE_MIN_LEN, 1))  # 60 wide, 1 tall
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)   # erode, then dilate

    # Each separate line becomes one "contour" (its outline); we take its bounding box
    contours, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)          # rectangle around this line
        top = max(0, y - TEXT_ABOVE)              # the text sits just above the line
        boxes.append((x, top, w, y - top))        # box around the important text
    return lines, boxes


def count_written_cells(ink):
    """Count how many cells contain real writing (at least MIN_CELL_INK ink pixels)."""
    count = 0
    for y in range(0, ink.shape[0], CELL):
        for x in range(0, ink.shape[1], CELL):
            if np.count_nonzero(ink[y:y + CELL, x:x + CELL]) >= MIN_CELL_INK:
                count += 1
    return count


def update_memory(memory, memory_ink, board, board_ink, prev_board, person_board, age):
    """Update the board memory, one cell at a time.
    Changes 'memory', 'memory_ink' and 'age' directly (in place).
    Returns the list of cells that were ERASED in this frame."""
    erased = []
    h, w = board.shape[:2]
    for y in range(0, h, CELL):                       # go down the board, cell by cell
        for x in range(0, w, CELL):                   # go right, cell by cell
            cy, cx = y // CELL, x // CELL             # this cell's row/column in the age grid
            area = (slice(y, y + CELL), slice(x, x + CELL))   # "these pixels" = this cell

            # RULE 1: the teacher covers this cell -> don't trust it, keep the old memory
            if person_board[area].any():
                age[cy, cx] = 0
                continue                              # go to the next cell

            # RULE 2: did the cell change since the last frame? (absdiff = no uint8 overflow)
            diff = np.mean(cv2.absdiff(board[area], prev_board[area]))
            if diff < CHANGE_THRESH:
                age[cy, cx] += 1                      # still the same -> one frame older
            else:
                age[cy, cx] = 1                       # changed -> "just born" again

            # RULE 3: only trust cells that are old enough (Method 3).
            # Something still moving (arm, eraser, shadow) never gets old enough.
            if USE_AGE and age[cy, cx] < AGE_THRESH:
                continue

            # ERASE CHECK (before we overwrite the memory!):
            # Did the OLD ink disappear? Not "did the cell change?" -
            # because an underline also changes the cell, but it only ADDS ink.
            old_ink = memory_ink[area] > 0            # True where the memory had ink
            new_ink = board_ink[area] > 0             # True where the board has ink now
            old_count = np.count_nonzero(old_ink)
            if old_count >= MIN_CELL_INK:             # only cells that really had writing
                lost = np.count_nonzero(old_ink & ~new_ink)   # was ink, now empty
                if lost / old_count >= LOST_RATIO:
                    erased.append((cy, cx))           # this cell was erased

            # Copy the new, trusted cell into the memory
            memory[area] = board[area]
            memory_ink[area] = board_ink[area]
    return erased


def mark_important(color_board):
    """Return a copy of the clean color board with underlines painted red
    and an orange box around the underlined (important) text."""
    ink = find_ink(color_board)
    lines, boxes = find_underlines(ink)
    marked = normalize_colors(color_board)
    marked[lines > 0] = (0, 0, 255)                   # underlines painted red (BGR!)
    for (x, y, w, h) in boxes:
        cv2.rectangle(marked, (x, y), (x + w, y + h), (0, 200, 255), 2)   # orange box
    return marked, boxes


def save_page(color_board, number):
    """Save one page three times:
      - a clean color scan  (red/green underlines mean "important" - keep them)
      - a black-and-white version (clean, small, easy to read)
      - a version with the important (underlined) text marked
    Returns the color file name (used for the PDF)."""
    color_path = f"pages/page_{number}_color.png"
    bw_path = f"pages/page_{number}_bw.png"
    marked_path = f"pages/page_{number}_important.png"
    cv2.imwrite(color_path, normalize_colors(color_board))
    cv2.imwrite(bw_path, 255 - find_ink(color_board))   # invert: black ink on white
    marked, boxes = mark_important(color_board)
    cv2.imwrite(marked_path, marked)
    print(f"  page {number}: {len(boxes)} underlined (important) part(s) found")
    return color_path


def show(name, img, width=600):
    """Show an image in a window at a comfortable size."""
    scale = width / img.shape[1]
    cv2.imshow(name, cv2.resize(img, None, fx=scale, fy=scale,
                                interpolation=cv2.INTER_NEAREST))


# ============================ CAMERA ============================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)        # 0 = first camera, DSHOW = Windows driver
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)         # ask for HD, so the writing has more pixels
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    print("Error: cannot open the camera")
    exit()

# ========================= MOUSE CLICKS =========================
points = []
def on_mouse_click(event, x, y, flags, param):
    """OpenCV calls this when you click. We store up to 4 corners."""
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        # The window is shown smaller than the real frame, so scale the click back up
        real_x, real_y = int(x / DISPLAY_SCALE), int(y / DISPLAY_SCALE)
        points.append((real_x, real_y))
        print(f"Corner {len(points)}: ({real_x}, {real_y})")

cv2.namedWindow("Live Camera")
cv2.setMouseCallback("Live Camera", on_mouse_click)
print(f"Method: {'3 (mask + age)' if USE_AGE else '2 (mask only)'}")
print("Click the 4 corners of the paper (don't cover it). Keys: s = save, r = reset, q = quit")

# ===================== STATE: what the program remembers =====================
os.makedirs("pages", exist_ok=True)   # folder for the pages (no error if it exists)
pages = []                            # file names of the saved color pages

M = None                              # straightening matrix (calculated after 4 clicks)
memory = memory_ink = prev_board = age = None

erase_active = False                  # are we in the middle of an erase "event"?
erased_cells = set()                  # which cells were erased in this event
snapshot = None                       # the board memory just BEFORE the erasing started
written_at_start = 0                  # how many cells had writing when erasing started
last_erase_time = 0.0                 # when we last saw an erased cell
cooldown_until = 0.0                  # ignore erasing until this time (after a page)

start = time.monotonic()              # a clock that only goes forward
save_count = 0

# ============================ MAIN LOOP ============================
while True:
    ok, frame = cap.read()
    if not ok:
        print("Error: no frame from the camera (is another program using it?)")
        break

    now = time.monotonic()
    person = get_person_mask(frame, int((now - start) * 1000))   # 1. WHERE is the teacher?

    # ---- Once, after 4 clicks: prepare the straightening and the memory ----
    if len(points) == 4 and M is None:
        tl, tr, br, bl = src = order_points(points)
        real_w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))   # paper width in the frame
        real_h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))   # paper height in the frame
        out_w = WORK_WIDTH                                  # always 600 px wide...
        out_h = int(WORK_WIDTH * real_h / real_w)           # ...and keep the paper's shape
        dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
        M = cv2.getPerspectiveTransform(src, dst)

        first = cv2.warpPerspective(frame, M, (out_w, out_h))
        memory = first.copy()                 # the memory starts as what we see now
        memory_ink = find_ink(first)          # and its ink
        prev_board = first.copy()
        # Number of cells: round UP, so the last partial row/column is included
        age = np.zeros(((out_h + CELL - 1) // CELL, (out_w + CELL - 1) // CELL), dtype=int)
        print("Board ready:", out_w, "x", out_h, "| cells:", age.shape)

    if M is not None:
        # ---- 2. Straighten the frame AND the person mask with the same matrix ----
        board = cv2.warpPerspective(frame, M, (out_w, out_h))
        board_ink = find_ink(board)
        person_board = cv2.warpPerspective(person, M, (out_w, out_h),
                                           flags=cv2.INTER_NEAREST)   # keep 0/255 only

        # ---- 3. Update the memory (keep a copy of how it was BEFORE) ----
        before = memory.copy()
        ink_before = memory_ink.copy()
        erased = update_memory(memory, memory_ink, board, board_ink,
                               prev_board, person_board, age)
        prev_board = board

        # ---- 4. Erase detection: should we save a page? ----
        if now < cooldown_until:
            erased = []                       # just saved a page: ignore leftover erasing

        if erased:
            if not erase_active:
                # A new erase event starts: remember the board as it was BEFORE it
                erase_active = True
                snapshot = before
                written_at_start = count_written_cells(ink_before)
                erased_cells = set()
            erased_cells.update(erased)
            last_erase_time = now
        elif erase_active and now - last_erase_time > EVENT_TIMEOUT_S:
            # No more erasing for a while and the rules never passed -> a small correction
            print(f"Small correction ({len(erased_cells)} cells) - no new page.")
            erase_active = False
            erased_cells = set()

        # Page rule 1 (a big PART of the board) AND rule 2 (a big AMOUNT of cells)
        if (erase_active
                and len(erased_cells) >= MIN_ERASED_CELLS
                and len(erased_cells) >= ERASE_FRACTION * written_at_start):
            pages.append(save_page(snapshot, len(pages) + 1))
            print(f"Board erased! Saved page {len(pages)} "
                  f"({len(erased_cells)} of {written_at_start} written cells erased)")
            erase_active = False
            erased_cells = set()
            cooldown_until = now + COOLDOWN_S

        # ---- 5. Show the results ----
        show("Board (raw)", board)                        # what the camera sees now
        show("Board Memory (color)", normalize_colors(memory))   # clean color memory
        show("Clean Writing", 255 - memory_ink)           # black ink on white

        # ---- 6. Underlines: which text did the teacher mark as important? ----
        marked, _ = mark_important(memory)
        show("Important (underlined)", marked)

    # ---- Live view: the teacher tinted red, corners as green dots, status text ----
    display = frame.copy()
    display[person > 0] = (0.5 * display[person > 0] + [0, 0, 127]).astype(np.uint8)
    for p in points:
        cv2.circle(display, p, 8, (0, 255, 0), -1)
    status = f"pages: {len(pages)}"
    if erase_active:
        status += f" | erasing: {len(erased_cells)} cells"
    cv2.putText(display, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Live Camera", cv2.resize(display, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE))

    # ---- Keys ----
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):                                   # quit
        break
    if key == ord('r'):                                   # reset: click the corners again
        points.clear()
        M = None
        erase_active = False
        erased_cells = set()
        cv2.destroyAllWindows()
        cv2.namedWindow("Live Camera")
        cv2.setMouseCallback("Live Camera", on_mouse_click)
        print("Reset. Click the 4 corners again.")
    if key == ord('s') and M is not None:                 # save: raw board vs clean memory
        cv2.imwrite(f"memory_compare_{save_count}.jpg",
                    np.hstack([board, normalize_colors(memory)]))
        print(f"Saved memory_compare_{save_count}.jpg (left: raw, right: memory)")
        save_count += 1

# ============================ FINISH ============================
cap.release()
cv2.destroyAllWindows()
segmenter.close()

# The last board is usually NOT erased at the end of a lecture, so save it too
if memory_ink is not None and count_written_cells(memory_ink) >= MIN_ERASED_CELLS:
    pages.append(save_page(memory, len(pages) + 1))
    print("Saved the last page.")

# Put all color pages into one PDF for the students
if pages:
    images = [Image.open(f).convert("RGB") for f in pages]
    images[0].save("lecture_notes.pdf", save_all=True, append_images=images[1:])
    print(f"Created lecture_notes.pdf with {len(pages)} page(s)")
else:
    print("No pages to save.")