# ocr_reader.py
# Improved text reading for Smart Board Notes.
#   python ocr_reader.py                         -> reads ALL pages in the "pages" folder
#   python ocr_reader.py pages/page_2_color.png  -> reads one image
# Outputs:
#   ocr_results.txt                 the text of every page
#   debug_lines/<page>_boxes.png    the page with a box around each line found
#   debug_lines/<page>_line_N.png   exactly what TrOCR received for line N
# board_memory.py can also use it:  from ocr_reader import read_text

import os
import sys
import glob
import cv2
import numpy as np
from PIL import Image

# ============================ SETTINGS ============================
OCR_MODEL         = "microsoft/trocr-base-handwritten"  # base = more accurate than small
BLOCK_SIZE        = 151    # adaptive threshold neighborhood (odd)
C_VALUE           = 20     # STRICTER ink: a pixel must be clearly darker than its neighbors
BORDER_MARGIN     = 12     # ignore the board's edges (the frame)
MIN_SPECK_AREA    = 40     # ink blobs smaller than this = noise dots
ROW_INK_RATIO     = 0.03   # a row is text if >= 3% of its width is ink
MIN_LINE_HEIGHT   = 15     # thinner bands are noise
MAX_LINE_HEIGHT   = 90     # taller bands = several lines stuck together -> split them
PAD               = 10     # space kept around each line
MIN_TEXT_HEIGHT   = 64     # small line images are enlarged to at least this height
VERTICAL_MIN      = 60     # vertical ink longer than this = board frame, not letters
UNDERLINE_MIN_LEN = 60     # horizontal ink longer than this = underline
UNDERLINE_MAX_THICK = 12   # an underline is thin
LOW_CONFIDENCE    = 0.35   # below this, the line is marked "?" (TrOCR is unsure)
TRY_BOTH_VERSIONS = True   # read each line in color AND black-and-white, keep the best


# ======================== IMAGE HELPERS ========================

def normalize_colors(board):
    """Remove the lighting: white board, strong ink (divide by the estimated empty board)."""
    background = cv2.dilate(board, np.ones((25, 25), np.uint8))
    background = cv2.GaussianBlur(background, (31, 31), 0)
    out = board.astype(np.float32) / np.maximum(background.astype(np.float32), 1) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def find_ink(board):
    """Ink mask (255 = ink). Ink score = darkness + saturation (any marker color)."""
    darkness = 255 - board.min(axis=2).astype(np.int16)
    saturation = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.int16)
    score = np.clip(darkness + saturation, 0, 255).astype(np.uint8)
    view = cv2.GaussianBlur(255 - score, (5, 5), 0)
    return cv2.adaptiveThreshold(view, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, BLOCK_SIZE, C_VALUE)


def find_underlines(ink):
    """Long, THIN horizontal lines (morphological opening with a flat kernel)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (UNDERLINE_MIN_LEN, 1))
    candidates = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = np.zeros_like(candidates)
    for c in contours:
        if cv2.boundingRect(c)[3] <= UNDERLINE_MAX_THICK:     # thin = a pen line
            cv2.drawContours(kept, [c], -1, 255, -1)
    return kept


def letters_only(ink):
    """Keep only the LETTERS: remove edges, frame lines, underlines and small specks."""
    clean = ink.copy()
    m = BORDER_MARGIN
    clean[:m, :] = 0
    clean[-m:, :] = 0
    clean[:, :m] = 0
    clean[:, -m:] = 0
    vertical = cv2.morphologyEx(clean, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (1, VERTICAL_MIN)))
    clean[vertical > 0] = 0                          # board frame
    horizontal = cv2.morphologyEx(clean, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (UNDERLINE_MIN_LEN, 1)))
    clean[horizontal > 0] = 0                        # underlines (they glue lines together)
    # Remove tiny specks: each separate blob of ink is a "connected component"
    count, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    for i in range(1, count):                        # label 0 = background
        if stats[i, cv2.CC_STAT_AREA] < MIN_SPECK_AREA:
            clean[labels == i] = 0
    return clean


# ======================== FINDING THE LINES ========================

def split_band(letters, top, bottom):
    """A band taller than MAX_LINE_HEIGHT is several lines stuck together:
    cut it at the row with the LEAST ink, then check both halves again."""
    height = bottom - top
    if height <= MAX_LINE_HEIGHT or height < 2 * MIN_LINE_HEIGHT:
        return [(top, bottom)]
    row_ink = (letters[top:bottom] > 0).sum(axis=1)
    middle = row_ink[MIN_LINE_HEIGHT:height - MIN_LINE_HEIGHT]   # don't cut too near the edges
    cut = top + MIN_LINE_HEIGHT + int(np.argmin(middle))
    return split_band(letters, top, cut) + split_band(letters, cut, bottom)


def find_lines(letters):
    """HORIZONTAL PROJECTION: rows with enough ink = text, empty rows = gaps between lines."""
    h, w = letters.shape
    is_text_row = (letters > 0).sum(axis=1) >= ROW_INK_RATIO * w
    bands, top = [], None
    for y, on in enumerate(is_text_row):
        if on and top is None:
            top = y
        elif not on and top is not None:
            if y - top >= MIN_LINE_HEIGHT:
                bands.append((top, y))
            top = None
    if top is not None and h - top >= MIN_LINE_HEIGHT:
        bands.append((top, h))
    lines = []
    for (top, bottom) in bands:
        lines.extend(split_band(letters, top, bottom))
    return [(t, b) for (t, b) in lines if b - t >= MIN_LINE_HEIGHT]


def prepare(crop):
    """Enlarge small crops and add a white border (TrOCR reads better with some margin)."""
    h = crop.shape[0]
    if h < MIN_TEXT_HEIGHT:
        scale = MIN_TEXT_HEIGHT / h
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))


# ============================ TrOCR ============================
_processor = None
_model = None


def load_model():
    """Load TrOCR once (the first time it downloads the model)."""
    global _processor, _model
    if _model is not None:
        return True
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        print("Loading TrOCR...")
        _processor = TrOCRProcessor.from_pretrained(OCR_MODEL)
        _model = VisionEncoderDecoderModel.from_pretrained(OCR_MODEL)
        _model.eval()
        return True
    except Exception as error:
        print("*** PROBLEM loading TrOCR:", error, "***")
        print("Try:  pip install torch transformers sentencepiece tiktoken protobuf")
        _model = None
        return False


def read_crop(crop_bgr):
    """Read one line image. Returns (text, confidence 0-1).
    Confidence = the average probability TrOCR gave to each letter it wrote."""
    import torch
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pixels = _processor(images=Image.fromarray(rgb), return_tensors="pt").pixel_values
    with torch.no_grad():
        out = _model.generate(pixels, max_new_tokens=64,
                              return_dict_in_generate=True, output_scores=True)
    text = _processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
    try:
        scores = _model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        confidence = float(torch.exp(scores.mean()))
    except Exception:
        confidence = 0.0
    return text, confidence


def read_text(board, debug_name=None):
    """Read all text lines on a board image.
    Returns a list of {"text", "confidence", "important", "box"}.
    If debug_name is given, saves debug images in debug_lines/."""
    if not load_model():
        return []
    clean = normalize_colors(board)
    ink = find_ink(clean)
    letters = letters_only(ink)
    underlines = find_underlines(ink)
    h, w = ink.shape
    lines = find_lines(letters)

    if debug_name:
        os.makedirs("debug_lines", exist_ok=True)
        boxes_img = clean.copy()

    results = []
    for i, (top, bottom) in enumerate(lines):
        cols = np.where(letters[top:bottom].sum(axis=0) > 0)[0]       # columns with letters
        if len(cols) == 0:
            continue
        x0, x1 = max(0, cols[0] - PAD), min(w, cols[-1] + PAD)
        y0, y1 = max(0, top - PAD), min(h, bottom + PAD)

        color_crop = prepare(clean[y0:y1, x0:x1])                     # version 1: color
        best_text, best_conf = read_crop(color_crop)
        if TRY_BOTH_VERSIONS:                                          # version 2: black on white
            bw = 255 - letters[y0:y1, x0:x1]
            bw_crop = prepare(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR))
            text2, conf2 = read_crop(bw_crop)
            if conf2 > best_conf:
                best_text, best_conf = text2, conf2

        important = bool(underlines[max(0, bottom - 5):min(h, bottom + 25), x0:x1].any())
        results.append({"text": best_text, "confidence": best_conf,
                        "important": important, "box": (x0, y0, x1, y1)})

        if debug_name:
            cv2.imwrite(f"debug_lines/{debug_name}_line_{i}.png", color_crop)
            color = (0, 180, 0) if best_conf >= LOW_CONFIDENCE else (0, 0, 255)
            cv2.rectangle(boxes_img, (x0, y0), (x1, y1), color, 2)
            cv2.putText(boxes_img, str(i), (x0, max(15, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if debug_name:
        cv2.imwrite(f"debug_lines/{debug_name}_boxes.png", boxes_img)
    return results


def format_line(r):
    """'* text' for important lines, '? ' when TrOCR is unsure."""
    mark = "* " if r["important"] else "  "
    unsure = "  (?)" if r["confidence"] < LOW_CONFIDENCE else ""
    return f"{mark}{r['text']}{unsure}"


# ============================ RUN DIRECTLY ============================
if __name__ == "__main__":
    if len(sys.argv) > 1:
        files = sys.argv[1:]                                        # images given by you
    else:
        files = sorted(glob.glob("pages/page_*_color.png"),
                       key=lambda p: int(os.path.basename(p).split("_")[1]))
    if not files:
        print("No pages found. Run board_memory.py first (it saves pages/page_N_color.png).")
        sys.exit(1)

    with open("ocr_results.txt", "w", encoding="utf-8") as out:
        for path in files:
            image = cv2.imread(path)
            if image is None:
                print("Cannot open", path)
                continue
            name = os.path.splitext(os.path.basename(path))[0]
            print(f"\n=== {path} ({image.shape[1]} x {image.shape[0]}) ===")
            results = read_text(image, debug_name=name)
            out.write(f"=== {name} ===\n")
            for i, r in enumerate(results):
                x0, y0, x1, y1 = r["box"]
                print(f"line {i}: {y1 - y0}px tall, confidence {r['confidence']:.2f} -> {format_line(r)}")
                out.write(format_line(r) + "\n")
            out.write("\n")
    print("\nSaved ocr_results.txt and debug images in debug_lines/")
    