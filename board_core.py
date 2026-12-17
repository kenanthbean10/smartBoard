# board_core.py
# The COMPUTER VISION core of Smart Board Notes (no camera, no window, no AI model here).
# board_memory.py (live), benchmark.py (accuracy test) and evaluate.py all use these
# functions, so the live program and the measurements use EXACTLY the same algorithm.
#
#   find_ink          -> which pixels are writing (any marker color)
#   normalize_colors  -> remove the lighting: white paper, strong ink
#   find_foreground   -> NEW: hands, arms, eraser, shadows ("ink is thin, people are thick")
#   BoardMemory       -> the clean board behind the teacher (cells + age)
#   PageDetector      -> decides when the board was REALLY erased -> new page
#   find_underlines   -> important lines (underlined text)

import cv2
import numpy as np
from collections import deque

# ============================ SETTINGS ============================
# All sizes are in pixels of the straightened board (600 px wide).
CELL          = 16      # the board is cut into 16 x 16 cells
CHANGE_THRESH = 10      # a cell "moved" if its mean change is bigger than this
AGE_THRESH    = 8       # a cell must stay still this many frames before we trust it
MEDIAN_EVERY  = 15      # Method 1 (median): take a sample every 15 frames
MEDIAN_SIZE   = 30      #                    and keep the last 30 samples

BLOCK_SIZE = 151        # ink: compare each pixel with its 151 x 151 neighbourhood
C_VALUE    = 15         # ink: how much darker than the neighbourhood = ink
MIN_CELL_INK = 25       # a cell is "written" if it has at least 25 ink pixels

# NEW - the "thin ink" rule (find_foreground)
STROKE_MAX_WIDTH = 20   # writing is thinner than this; hands, arms, erasers are thicker
DARK_DIFF        = 40   # "not paper": darker than the clean board by more than this ...
COLOR_DIFF       = 25   # ... or a different color (skin, sleeve) by more than this
FG_GROW          = 14   # grow the found hand/arm by 14 px (finger edges, pen, soft shadow)
STATIC_ACCEPT    = 300  # a thick thing that stays still 300 frames (~20-30 s) is accepted
                        # into the memory (e.g. a magnet, a big filled drawing, new lighting).
                        # Long, so a palm RESTING on the paper while writing is not accepted.

# page detection (when is the board REALLY erased?)
LOST_RATIO        = 0.6   # a cell is "erased" if it lost 60% of its old ink
ERASE_FRACTION    = 0.20  # at least 20% of the written cells must be erased ...
MIN_ERASED_CELLS  = 20    # ... and at least 20 cells
RECENT_COVER_S    = 10.0  # only cells the teacher touched in the last 10 s can be "erased"
EVENT_TIMEOUT_S   = 3.0   # an erase event ends after 3 s without new erased cells
COOLDOWN_S        = 15.0  # after a page is saved (or a repeat was refused), ignore erasing
                          # for 15 s: the rest of the SAME erase must not become a new page
DUPLICATE_OVERLAP = 0.80  # a page whose ink is 80% inside the last page = same page

# underlines (important text)
UNDERLINE_MIN_LEN   = 80     # an underline is at least 80 px long (a word, not a letter tail)
UNDERLINE_MAX_THICK = 25
UNDERLINE_TEXT_INK  = 30
TEXT_ABOVE          = 60
UNDERLINE_EDGE      = 0.03   # ignore lines in the top/bottom 3% (paper edge)
UNDERLINE_MAX_WIDTH = 0.85   # a line across 85%+ of the page = printed line, not underline


# ======================== PIXEL-LEVEL HELPERS ========================

def find_ink(board):
    """Ink mask (255 = ink). Ink = dark OR colorful (so yellow/red markers count too)."""
    darkness = 255 - board.min(axis=2).astype(np.int16)              # int16: no overflow
    saturation = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.int16)
    ink_score = np.clip(darkness + saturation, 0, 255).astype(np.uint8)
    view = cv2.GaussianBlur(255 - ink_score, (5, 5), 0)              # remove camera noise
    return cv2.adaptiveThreshold(view, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, BLOCK_SIZE, C_VALUE)


def normalize_colors(board):
    """Divide every pixel by the local paper brightness: paper -> white, ink stays.
    This removes shadows and exposure changes, so cells taken at different
    moments fit together without visible seams."""
    background = cv2.dilate(board, np.ones((25, 25), np.uint8))      # local max = paper
    background = cv2.GaussianBlur(background, (31, 31), 0)
    out = board.astype(np.float32) / np.maximum(background.astype(np.float32), 1) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def find_foreground(board, clean_raw):
    """NEW: find hands, arms, erasers and shadows WITHOUT an AI model.
    Idea: "ink is thin, people are thick".
      1. 'not paper' = clearly darker than the clean board, or a different color
      2. distance transform = how far each 'not paper' pixel is from paper
         (= half the thickness of the shape). Pen/marker strokes are thin, so
         only hands, arms, erasers and shadows have pixels far from paper.
      3. keep the whole connected shape of those thick parts and grow it a bit.
    board, clean_raw: BGR images of the same size (now, and the clean board)."""
    now = cv2.GaussianBlur(board, (5, 5), 0)
    ref = cv2.GaussianBlur(clean_raw, (5, 5), 0)
    ycc_now = cv2.cvtColor(now, cv2.COLOR_BGR2YCrCb).astype(np.int16)
    ycc_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2YCrCb).astype(np.int16)
    diff = ycc_now - ycc_ref                         # Y = brightness, Cr/Cb = color
    # remove a global change of the whole picture (camera auto-exposure / white balance)
    for ch in range(3):
        diff[:, :, ch] -= int(np.median(diff[::4, ::4, ch]))
    darker = -diff[:, :, 0] > DARK_DIFF
    # a different color counts only if the place did NOT get brighter. Brighter = the old
    # memory still had a hand there and now we see the paper again (that is not a hand!)
    other_color = ((np.abs(diff[:, :, 1]) + np.abs(diff[:, :, 2]) > COLOR_DIFF)
                   & (diff[:, :, 0] < DARK_DIFF // 2))
    not_paper = (darker | other_color).astype(np.uint8) * 255
    not_paper = cv2.morphologyEx(not_paper, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    thickness = cv2.distanceTransform(not_paper, cv2.DIST_L2, 5)   # = half the width
    core = thickness > STROKE_MAX_WIDTH / 2
    if not core.any():
        return np.zeros(board.shape[:2], np.uint8)
    _, labels = cv2.connectedComponents(not_paper, connectivity=8)
    thick_ids = np.unique(labels[core])
    thick_ids = thick_ids[thick_ids > 0]
    shape = np.isin(labels, thick_ids).astype(np.uint8) * 255     # the whole hand / arm
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * FG_GROW + 1, 2 * FG_GROW + 1))
    return cv2.dilate(shape, grow)


def cells_touched(mask, grid_shape):
    """For every cell: True if the mask has at least one pixel in it (block max)."""
    gh, gw = grid_shape
    padded = np.zeros((gh * CELL, gw * CELL), np.uint8)
    padded[:mask.shape[0], :mask.shape[1]] = mask > 0
    return padded.reshape(gh, CELL, gw, CELL).max(axis=(1, 3)) > 0


def cell_means(image, grid_shape):
    """Mean of a 1-channel image inside every cell."""
    gh, gw = grid_shape
    padded = np.zeros((gh * CELL, gw * CELL), np.float32)
    padded[:image.shape[0], :image.shape[1]] = image
    return padded.reshape(gh, CELL, gw, CELL).mean(axis=(1, 3))


def written_cells(ink):
    """Boolean grid: True where a cell contains writing."""
    h, w = ink.shape
    grid = ((h + CELL - 1) // CELL, (w + CELL - 1) // CELL)
    return cell_means((ink > 0).astype(np.float32), grid) * CELL * CELL >= MIN_CELL_INK


def count_written_cells(ink):
    return int(np.count_nonzero(written_cells(ink)))


def has_writing(image):
    """True if a picture contains real writing (not an empty page)."""
    return image is not None and count_written_cells(find_ink(image)) >= MIN_ERASED_CELLS


def ink_overlap(image_a, image_b, tolerance=3):
    """Fraction of the ink of A that is also (within 3 px) ink in B."""
    if image_a is None or image_b is None or image_a.shape != image_b.shape:
        return 0.0
    ink_a = find_ink(image_a) > 0
    ink_b = find_ink(image_b).astype(np.uint8)
    near_b = cv2.dilate(ink_b, np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)) > 0
    return np.count_nonzero(ink_a & near_b) / max(1, np.count_nonzero(ink_a))


# ======================== THE BOARD MEMORY ========================

class BoardMemory:
    """Keeps a clean picture of the board behind the teacher.
    A class = a box that keeps the memory pictures together with the function that
    updates them (self.memory, self.age, ... are the variables inside the box).

    method:
      "median" -> Method 1: temporal median of samples (old baseline)
      "mask"   -> Method 2: AI person mask only (update every free cell at once)
      "hybrid" -> Method 3: person mask + cell age (wait until a cell is still)
      "final"  -> Method 4: hybrid + "thin ink" rule (also hands, arms, eraser, shadows)"""

    def __init__(self, first_board, method="final"):
        self.method = method
        h, w = first_board.shape[:2]
        self.grid = ((h + CELL - 1) // CELL, (w + CELL - 1) // CELL)
        self.memory = normalize_colors(first_board)   # clean board, normalized (no seams)
        self.raw = first_board.copy()                 # clean board, camera colors (for find_foreground)
        self.memory_ink = find_ink(first_board)
        self.prev = first_board.copy()
        self.age = np.zeros(self.grid, int)            # how many frames each cell is still
        self.covered_time = np.full(self.grid, -1e9)   # last time something covered each cell
        self.samples = deque(maxlen=MEDIAN_SIZE)
        self.frame_count = 0
        self.person = np.zeros((h, w), np.uint8)       # last masks (for the display)
        self.thick = np.zeros((h, w), np.uint8)
        self.updated = None                            # cells copied in the last frame

    def update(self, board, person_board, now):
        """Add one new frame. Returns the list of cells (row, col) that were erased."""
        self.frame_count += 1
        self.person = person_board
        if self.method == "median":
            if self.frame_count % MEDIAN_EVERY == 0:
                self.samples.append(board)
                median = np.median(np.stack(self.samples), axis=0).astype(np.uint8)
                self.raw = median
                self.memory = normalize_colors(median)
                self.memory_ink = find_ink(median)
            self.prev = board
            return []

        if self.method == "final":
            self.thick = find_foreground(board, self.raw)
        board_n = normalize_colors(board)
        board_ink = find_ink(board)
        # numbers for every cell, computed at once (fast)
        person_cells = cells_touched(person_board, self.grid)
        thick_cells = cells_touched(self.thick, self.grid)
        change = cell_means(cv2.absdiff(board, self.prev).mean(axis=2), self.grid)
        old_ink = self.memory_ink > 0
        old_count = cell_means(old_ink.astype(np.float32), self.grid) * CELL * CELL
        lost = cell_means((old_ink & (board_ink == 0)).astype(np.float32), self.grid) * CELL * CELL
        self.prev = board

        erased = []
        update = np.zeros(self.grid, bool)            # which cells we copy into the memory
        for cy in range(self.grid[0]):
            for cx in range(self.grid[1]):
                # 1. the AI sees a person here: do not touch this cell
                if person_cells[cy, cx]:
                    self.age[cy, cx] = 0
                    self.covered_time[cy, cx] = now
                    continue
                # 2. count how long this cell has been still
                if change[cy, cx] < CHANGE_THRESH:
                    self.age[cy, cx] += 1
                else:
                    self.age[cy, cx] = 1
                # 3. NEW: something thick (hand, arm, eraser, shadow) is here
                if thick_cells[cy, cx]:
                    self.covered_time[cy, cx] = now
                    if self.age[cy, cx] < STATIC_ACCEPT:
                        continue
                # 4. hybrid/final: wait until the cell is still (a moving hand is never kept)
                elif self.method != "mask" and self.age[cy, cx] < AGE_THRESH:
                    continue
                # 5. did this cell LOSE its old ink right after the teacher was here? -> erased
                teacher_was_here = now - self.covered_time[cy, cx] < RECENT_COVER_S
                if old_count[cy, cx] >= MIN_CELL_INK and teacher_was_here:
                    if lost[cy, cx] / old_count[cy, cx] >= LOST_RATIO:
                        erased.append((cy, cx))
                update[cy, cx] = True

        self.updated = update                         # which cells were copied (for measuring)
        # 6. copy all chosen cells into the memory (cell grid -> pixel mask)
        h, w = board.shape[:2]
        pixels = np.repeat(np.repeat(update, CELL, axis=0), CELL, axis=1)[:h, :w]
        self.memory[pixels] = board_n[pixels]
        self.raw[pixels] = board[pixels]
        self.memory_ink[pixels] = board_ink[pixels]
        return erased


# ======================== PAGE DETECTION ========================

class PageDetector:
    """Decides when the teacher REALLY erased the board.
    step(...) returns the picture of the page to save, or None."""

    def __init__(self):
        self.active = False         # an erase event is going on
        self.cells = set()          # erased cells in this event
        self.snapshot = None        # the board just BEFORE the erasing started
        self.written_at_start = 0
        self.last_time = 0.0
        self.cooldown_until = 0.0
        self.message = ""           # why a page was (not) saved, for the console/log

    def reset(self):
        self.active, self.cells = False, set()

    def step(self, erased, now, memory_before, ink_before, memory_ink_now, last_page):
        self.message = ""
        if now < self.cooldown_until:
            erased = []
        if erased:
            if not self.active:                         # a new erase event starts
                self.active = True
                self.snapshot = memory_before.copy()
                self.written_at_start = count_written_cells(ink_before)
                self.cells = set()
            self.cells.update(erased)
            self.last_time = now
        elif self.active and now - self.last_time > EVENT_TIMEOUT_S:
            self.message = f"Ignored: not a real erase ({len(self.cells)} cells changed) - no new page."
            self.reset()
            return None

        if not (self.active and len(self.cells) >= MIN_ERASED_CELLS
                and len(self.cells) >= ERASE_FRACTION * self.written_at_start):
            return None
        # sanity check 1: erasing REMOVES writing -> clearly less written cells now
        if count_written_cells(memory_ink_now) > (1 - ERASE_FRACTION) * self.written_at_start:
            return None                                  # not yet: keep watching
        # sanity check 2: the page must contain real writing (no empty pages)
        if not has_writing(self.snapshot):
            self.message = "Ignored: the board was empty - no new page."
            self.reset()
            return None
        # sanity check 3: not the same page again (rest of an erase we already saved)
        if last_page is not None and ink_overlap(self.snapshot, last_page) >= DUPLICATE_OVERLAP:
            self.message = "Ignored: same writing as the last page - no new page."
            self.reset()
            self.cooldown_until = now + COOLDOWN_S
            return None
        page = self.snapshot
        self.message = f"Erase detected ({len(self.cells)} cells) -> new page."
        self.reset()
        self.cooldown_until = now + COOLDOWN_S
        return page


# ======================== UNDERLINES (important) ========================

def underline_candidates(ink):
    """Step 1 - find long horizontal lines with a morphological opening (long flat kernel).
    Hand-drawn lines are a bit tilted or wavy: make the ink 7 px taller first, so a slightly
    tilted line still has long horizontal runs; then keep only long runs."""
    taller = cv2.dilate(ink, np.ones((7, 1), np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (UNDERLINE_MIN_LEN, 1))
    candidates = cv2.morphologyEx(taller, cv2.MORPH_OPEN, kernel)
    return cv2.bitwise_and(candidates, cv2.dilate(ink, np.ones((3, 3), np.uint8)))


def keep_real_underlines(candidates, ink, board=None):
    """Step 2 - my checks: keep only the candidate lines that are real underlines
    (thin, long enough, not at the paper edge, not across the whole page, writing above,
    as dark as the writing). Returns the underline mask and the boxes of the text above."""
    H, W = ink.shape
    if board is not None:
        darkness = 255 - cv2.cvtColor(normalize_colors(board), cv2.COLOR_BGR2GRAY).astype(np.int16)
        text_dark = np.median(darkness[ink > 0]) if (ink > 0).any() else 0
    contours, _ = cv2.findContours(candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = np.zeros_like(candidates)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h > UNDERLINE_MAX_THICK:
            continue                                     # too thick: not a pen line
        if w < 0.8 * UNDERLINE_MIN_LEN:
            continue                                     # too short once we keep only real ink
        if y < UNDERLINE_EDGE * H or y > (1 - UNDERLINE_EDGE) * H:
            continue                                     # paper edge / printed header
        if w > UNDERLINE_MAX_WIDTH * W:
            continue                                     # printed line across the page
        top = max(0, y - TEXT_ABOVE)
        above = np.count_nonzero(ink[top:max(top, y - 10), x:x + w])   # skip 10 px: the line's own edge
        if above < max(UNDERLINE_TEXT_INK, 0.03 * w * (y - top)):
            continue                                     # no real writing above: a paper fold
        if board is not None:
            line = np.zeros_like(candidates)
            cv2.drawContours(line, [c], -1, 255, -1)
            line_dark = np.median(darkness[(line > 0) & (candidates > 0)])
            if line_dark < 0.6 * text_dark:
                continue                                 # much lighter than the writing: a shadow
        cv2.drawContours(kept, [c], -1, 255, -1)
        boxes.append((x, top, w, y - top))
    return kept, boxes


def find_underlines(ink, board=None):
    """Underlines = long, THIN horizontal lines with writing just above them.
    board (optional): the picture, to check that the line is as dark as the writing
    (a shadow or the edge of a sheet is a soft grey line, not a marker line)."""
    return keep_real_underlines(underline_candidates(ink), ink, board)


def mark_important(color_board):
    """Clean picture with underlines in red and the important text in an orange box."""
    lines, boxes = find_underlines(find_ink(color_board), color_board)
    marked = normalize_colors(color_board)
    marked[lines > 0] = (0, 0, 255)
    for (x, y, w, h) in boxes:
        cv2.rectangle(marked, (x, y), (x + w, y + h), (0, 200, 255), 2)
    return marked, boxes
