# ocr_reader.py
# Text reading for Smart Board Notes:
#   1. EasyOCR's detector (CRAFT neural network) finds WHERE the text lines are
#   2. TrOCR (vision transformer) reads each line
#   python ocr_reader.py                   -> all pages in "pages"
#   python ocr_reader.py clear_view_0.png  -> one image (debug boxes in debug_lines/)

import os
import sys
import glob
import cv2
import numpy as np
from PIL import Image

# ============================ SETTINGS ============================
OCR_MODEL           = "microsoft/trocr-base-handwritten"
MIN_BOX_HEIGHT      = 12     # ignore detected boxes smaller than this
PAD                 = 6      # extra pixels around each detected line
MIN_TEXT_HEIGHT     = 64     # small crops are enlarged to at least this height
LOW_CONFIDENCE      = 0.35   # below this the line gets "(?)"
TRY_BOTH_VERSIONS   = False   # read in color AND black-and-white, keep the more confident
UNDERLINE_MIN_LEN   = 120
UNDERLINE_MAX_THICK = 25
BLOCK_SIZE, C_VALUE = 151, 20


# ======================== IMAGE HELPERS ========================

def normalize_colors(board):
    """Remove the lighting: white paper, strong ink."""
    background = cv2.dilate(board, np.ones((25, 25), np.uint8))
    background = cv2.GaussianBlur(background, (31, 31), 0)
    out = board.astype(np.float32) / np.maximum(background.astype(np.float32), 1) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def find_ink(board):
    """Ink mask (255 = ink): darkness + saturation."""
    darkness = 255 - board.min(axis=2).astype(np.int16)
    saturation = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.int16)
    score = np.clip(darkness + saturation, 0, 255).astype(np.uint8)
    view = cv2.GaussianBlur(255 - score, (5, 5), 0)
    return cv2.adaptiveThreshold(view, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, BLOCK_SIZE, C_VALUE)


def find_underlines(ink):
    """Long, thin horizontal lines (morphological opening)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (UNDERLINE_MIN_LEN, 1))
    candidates = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = np.zeros_like(candidates)
    for c in contours:
        if cv2.boundingRect(c)[3] <= UNDERLINE_MAX_THICK:
            cv2.drawContours(kept, [c], -1, 255, -1)
    return kept


def prepare(crop):
    """Enlarge small crops and add a white border."""
    if crop.shape[0] < MIN_TEXT_HEIGHT:
        scale = MIN_TEXT_HEIGHT / crop.shape[0]
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))


# ======================== 1. FIND THE TEXT (CRAFT) ========================
_detector = None


def load_detector():
    """EasyOCR in 'detection only' mode: finds WHERE text is."""
    global _detector
    if _detector is None:
        try:
            import easyocr
            print("Loading the text detector (CRAFT)...")
            _detector = easyocr.Reader(["en"], gpu=False, recognizer=False)
        except Exception as error:
            print("EasyOCR not available (", error, ") -> run:  pip install easyocr")
            _detector = False
    return _detector


def detect_lines(clean):
    """Text-line boxes (x0, y0, x1, y1), sorted top to bottom."""
    detector = load_detector()
    if not detector:
        return []
    rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    horizontal, free = detector.detect(rgb, width_ths=1.0, ycenter_ths=0.5,
                                       height_ths=0.5, add_margin=0.1)
    h, w = clean.shape[:2]
    boxes = []
    for x_min, x_max, y_min, y_max in horizontal[0]:
        boxes.append((x_min, y_min, x_max, y_max))
    for polygon in free[0]:
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))
    result = []
    for x0, y0, x1, y1 in boxes:
        x0, y0 = max(0, int(x0) - PAD), max(0, int(y0) - PAD)
        x1, y1 = min(w, int(x1) + PAD), min(h, int(y1) + PAD)
        if y1 - y0 >= MIN_BOX_HEIGHT and x1 > x0:
            result.append((x0, y0, x1, y1))
    return sorted(result, key=lambda b: (b[1], b[0]))


# ======================== 2. READ THE TEXT (TrOCR) ========================
_processor = None
_model = None


def load_model():
    """Load TrOCR once."""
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
        print("Try:  pip install torch transformers sentencepiece")
        _model = None
        return False


def read_crop(crop_bgr):
    """Read one line image -> (text, confidence 0-1)."""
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


def read_text(board, debug_name=None, drop_below=0.2):
    """Find and read all text lines -> list of {"text", "confidence", "important", "box"}.
    NEW: underlines are removed before reading, and very unsure lines are dropped."""
    if not load_model():
        return []
    clean = normalize_colors(board)
    ink = find_ink(clean)
    underlines = find_underlines(ink)
    h = clean.shape[0]
    boxes = detect_lines(clean)

    if debug_name:
        os.makedirs("debug_lines", exist_ok=True)
        boxes_img = clean.copy()

    results = []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        line_under = underlines[y0:y1, x0:x1] > 0           # underline pixels inside this box
        crop = clean[y0:y1, x0:x1].copy()
        crop[line_under] = (255, 255, 255)                  # NEW: paint the underline white
        color_crop = prepare(crop)
        best_text, best_conf = read_crop(color_crop)
        if TRY_BOTH_VERSIONS:
            bw = 255 - ink[y0:y1, x0:x1]
            bw[line_under] = 255                            # NEW: same for black-and-white
            text2, conf2 = read_crop(prepare(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)))
            if conf2 > best_conf:
                best_text, best_conf = text2, conf2

        # NEW: drop lines TrOCR is very unsure about, or unsure lines with no letters
        has_letters = any(ch.isalpha() for ch in best_text)
        if best_conf < drop_below or (not has_letters and best_conf < LOW_CONFIDENCE):
            continue

        important = bool(underlines[max(0, y1 - 40):min(h, y1 + 40), x0:x1].any())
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
    mark = "* " if r["important"] else "  "
    unsure = "  (?)" if r["confidence"] < LOW_CONFIDENCE else ""
    return f"{mark}{r['text']}{unsure}"


# ============================ RUN DIRECTLY (testing) ============================
if __name__ == "__main__":
    files = sys.argv[1:] or sorted(glob.glob("pages/page_*_color.png"),
                                   key=lambda p: int(os.path.basename(p).split("_")[1]))
    if not files:
        print("No pages found. Run board_memory.py first, or: python ocr_reader.py image.png")
        sys.exit(1)
    with open("ocr_results.txt", "w", encoding="utf-8") as out:
        for path in files:
            image = cv2.imread(path)
            if image is None:
                print("Cannot open", path)
                continue
            name = os.path.splitext(os.path.basename(path))[0]
            print(f"\n=== {path} ===")
            results = read_text(image, debug_name=name)
            out.write(f"=== {name} ===\n")
            for i, r in enumerate(results):
                print(f"line {i}: conf {r['confidence']:.2f} -> {format_line(r)}")
                out.write(format_line(r) + "\n")
            out.write("\n")
    print("\nSaved ocr_results.txt and debug_lines/*_boxes.png")