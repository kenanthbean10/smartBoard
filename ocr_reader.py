# ocr_reader.py
# Text reading for Smart Board Notes (two neural networks + small, measurable improvements):
#   1. CRAFT (EasyOCR's detector) finds WHERE the text lines are
#   2. each line is cleaned:  underline removed, "ink image" (any marker color -> black,
#      faint strokes -> dark), enlarged
#   3. TrOCR (vision transformer) reads the line with BEAM SEARCH and gives 5 candidates
#   4. DICTIONARY: we keep the candidate with the most real English words (+ your course
#      words in course_words.txt) and fix 1-letter typos ("christmass" -> "christmas")
#
#   python ocr_reader.py                   -> all pages in "pages"
#   python ocr_reader.py clear_view_0.png  -> one image (debug boxes in debug_lines/)

import os
import re
import sys
import glob
import hashlib
import cv2
import numpy as np
from PIL import Image

from board_core import normalize_colors, find_ink, find_underlines

# ============================ SETTINGS ============================
OCR_MODEL       = "microsoft/trocr-base-handwritten"   # "large" needs 2.2 GB free disk
COURSE_WORDS    = "course_words.txt"   # extra words the dictionary must know (names, terms)
LOW_CONFIDENCE  = 0.35                 # below this the line gets "(?)"

# Every improvement can be switched on/off: accuracy_report.py measures each one.
DEFAULTS = {
    "input":      "ink",   # "ink" = clean black ink image | "color" = normalized photo | "both"
    "beams":      5,       # beam search width (1 = greedy, the old way)
    "candidates": 5,       # how many sentences TrOCR proposes per line
    "dictionary": True,    # choose the candidate with real words + fix 1-letter typos
    "dict_weight": 0.3,    # how much a real word is worth vs. the model's own score
    "fix_below":  0.90,    # fix typos only in lines where TrOCR is not very sure
    "drop_below": 0.20,    # do not send lines with confidence below this
}
MIN_BOX_HEIGHT  = 12       # ignore detected boxes smaller than this
MAX_BOX_HEIGHT  = 0.35     # ignore boxes taller than 35% of the page AND taller than wide
MIN_BOX_INK     = 0.01     # a text box must contain at least 1% ink pixels
PAD             = 6        # extra pixels around each detected line
MIN_TEXT_HEIGHT = 64       # small crops are enlarged to at least this height
BATCH           = 8        # lines read together (faster on CPU)


# ======================== IMAGE HELPERS ========================

def prepare(crop):
    """Enlarge small crops and add a white border (TrOCR likes some margin)."""
    if crop.shape[0] < MIN_TEXT_HEIGHT:
        scale = MIN_TEXT_HEIGHT / crop.shape[0]
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def ink_image(crop):
    """NEW: 'ink image' = dark ink on pure white, whatever the marker color.
    ink strength = darkness + color saturation, then contrast stretch:
    the paper (median) -> white, the strongest ink -> black. Faint pencil becomes dark,
    yellow marker becomes visible (TrOCR was trained on dark pen on white paper)."""
    darkness = 255 - crop.min(axis=2).astype(np.float32)
    saturation = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32)
    strength = darkness + saturation
    paper = np.percentile(strength, 50) + 10          # +10: paper noise stays white
    ink = max(np.percentile(strength, 99.5), paper + 30)
    stretched = np.clip((strength - paper) / (ink - paper), 0, 1)
    gray = (255 * (1 - stretched)).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ======================== 1. FIND THE TEXT (CRAFT) ========================
_detector = None
_box_cache = {}
_polygons = {}          # slanted words: box -> its 4 corners


def load_detector():
    """EasyOCR in 'detection only' mode: finds WHERE text is."""
    global _detector
    if _detector is None:
        try:
            import easyocr
            print("Loading the text detector (CRAFT)...")
            _detector = easyocr.Reader(["en"], gpu=False, recognizer=False, verbose=False)
        except Exception as error:
            print("EasyOCR not available (", error, ") -> run:  pip install easyocr")
            _detector = False
    return _detector


def detect_lines(clean, ink):
    """Text lines: a list of lines, each a list of word boxes (x0, y0, x1, y1)."""
    global _polygons
    key = hashlib.md5(clean.tobytes()).hexdigest()      # same image -> same boxes (faster)
    if key in _box_cache:
        lines, _polygons = _box_cache[key]
        return lines
    _polygons = {}
    detector = load_detector()
    if not detector:
        return []
    rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    horizontal, free = detector.detect(rgb, width_ths=1.0, ycenter_ths=0.5,
                                       height_ths=0.5, add_margin=0.1)
    h, w = clean.shape[:2]
    found = [((x0, y0, x1, y1), None) for x0, x1, y0, y1 in horizontal[0]]
    for polygon in free[0]:                              # slanted text: keep its 4 corners
        p = np.float32(polygon)
        found.append(((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()), p))
    result = []
    for (x0, y0, x1, y1), polygon in found:
        x0, y0 = max(0, int(x0) - PAD), max(0, int(y0) - PAD)
        x1, y1 = min(w, int(x1) + PAD), min(h, int(y1) + PAD)
        if y1 - y0 < MIN_BOX_HEIGHT or x1 - x0 < MIN_BOX_HEIGHT:
            continue                                     # too small: a dot or noise
        if y1 - y0 > MAX_BOX_HEIGHT * h and y1 - y0 > x1 - x0:
            continue                                     # tall AND narrow: a shadow, not a text line
        if np.count_nonzero(ink[y0:y1, x0:x1]) < MIN_BOX_INK * (y1 - y0) * (x1 - x0):
            continue                                     # almost no ink inside
        box = (x0, y0, x1, y1)
        if polygon is not None:
            _polygons[box] = polygon
        result.append(box)
    result = group_lines(result)
    _box_cache[key] = (result, _polygons)
    return result


def corners(box):
    """The 4 corners of a word: top-left, top-right, bottom-right, bottom-left."""
    if box in _polygons:
        p = _polygons[box]
        s, d = p.sum(axis=1), p[:, 1] - p[:, 0]          # same trick as order_points
        return np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])
    x0, y0, x1, y1 = box
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def word_geometry(box):
    """y of the middle of the LEFT and RIGHT end of a word, and its height."""
    tl, tr, br, bl = corners(box)
    height = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    return (tl[1] + bl[1]) / 2, (tr[1] + br[1]) / 2, height


def group_lines(boxes):
    """NEW: put word boxes into text lines, even when the handwriting goes up or down.
    Like a chain: going from left to right, a word joins the line whose LAST word ends
    at the same height where this word starts (and is not too far to the left).
    Returns lines top to bottom, words left to right."""
    lines = []
    for box in sorted(boxes, key=lambda b: b[0]):
        left_y, _, height = word_geometry(box)
        best, best_dist = None, None
        for line in lines:
            last = line[-1]
            _, last_right_y, last_height = word_geometry(last)
            gap = box[0] - last[2]                       # horizontal space between them
            size = max(height, last_height)
            if gap > 2.5 * size or gap < -0.5 * (last[2] - last[0]):
                continue                                 # too far, or right below it
            dist = abs(left_y - last_right_y)
            if dist < 0.6 * size and (best is None or dist < best_dist):
                best, best_dist = line, dist
        if best is not None:
            best.append(box)
        else:
            lines.append([box])
    lines.sort(key=lambda line: word_geometry(line[0])[0])
    return [merge_overlaps(line) for line in lines]


def merge_overlaps(line):
    """NEW: two boxes of the same line that overlap left-right contain the SAME letters
    ("for you" + "youn" -> "you" was read twice). Join them into one box, if that does
    not make the box much taller (= it would take letters from another line)."""
    merged = [line[0]]
    for box in line[1:]:
        last = merged[-1]
        overlap = last[2] - box[0]
        narrow = min(last[2] - last[0], box[2] - box[0])
        union = (min(last[0], box[0]), min(last[1], box[1]), max(last[2], box[2]), max(last[3], box[3]))
        tallest = max(last[3] - last[1], box[3] - box[1])
        if overlap > 0.15 * narrow and union[3] - union[1] <= 1.15 * tallest:
            _polygons.pop(last, None)                    # the joined box is a plain rectangle
            _polygons.pop(box, None)
            merged[-1] = union
        else:
            merged.append(box)
    return merged


def cut_word(page, box):
    """Cut one word out of the page. Slanted words are turned straight
    (perspective transform of their 4 corners), so no piece of another line gets in."""
    if box not in _polygons:
        x0, y0, x1, y1 = box
        return page[y0:y1, x0:x1].copy()
    tl, tr, br, bl = corners(box)
    u = (tr - tl) / max(1e-6, np.linalg.norm(tr - tl))  # along the text
    v = (bl - tl) / max(1e-6, np.linalg.norm(bl - tl))  # down the text
    src = np.float32([tl - PAD * (u + v), tr + PAD * (u - v), br + PAD * (u + v), bl - PAD * (u - v)])
    width = int(np.linalg.norm(tr - tl)) + 2 * PAD
    height = int(np.linalg.norm(bl - tl)) + 2 * PAD
    dst = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(page, M, (width, height), borderValue=(255, 255, 255))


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
        import torch
        if torch.cuda.is_available():               # a graphics card (e.g. Google Colab GPU): much faster
            _model.to("cuda")
        return True
    except Exception as error:
        print("*** PROBLEM loading TrOCR:", error, "***")
        print("Try:  pip install torch transformers sentencepiece tiktoken protobuf")
        _model = None
        return False


def clean_text(text):
    """Remove stray punctuation that TrOCR adds at the start/end of a line (' .')."""
    text = re.sub(r"\s+[.,;:'\"]+$", "", text.strip())
    text = re.sub(r"^[.,;:'\"]+\s*", "", text)
    return text.strip()


def read_crops(crops, cfg):
    """Read many line images at once -> for each: list of (text, confidence) candidates."""
    import torch
    images = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
    beams = max(1, cfg["beams"])
    k = min(cfg["candidates"], beams)
    all_candidates = []
    for start in range(0, len(images), BATCH):
        pixels = _processor(images=images[start:start + BATCH], return_tensors="pt").pixel_values.to(_model.device)
        with torch.no_grad():
            out = _model.generate(pixels, max_new_tokens=64, num_beams=beams,
                                  num_return_sequences=k, early_stopping=beams > 1,
                                  return_dict_in_generate=True, output_scores=True)
        texts = _processor.batch_decode(out.sequences, skip_special_tokens=True)
        if getattr(out, "sequences_scores", None) is not None:      # beam search
            log_probs = out.sequences_scores.tolist()                # average log-probability
        else:                                                        # greedy: compute it
            steps = _model.compute_transition_scores(out.sequences, out.scores,
                                                     normalize_logits=True)
            real = out.sequences[:, 1:] != _processor.tokenizer.pad_token_id
            log_probs = ((steps * real).sum(1) / real.sum(1).clamp(min=1)).tolist()
        for i in range(0, len(texts), k):
            all_candidates.append([(clean_text(texts[j]), float(np.exp(log_probs[j])))
                                   for j in range(i, i + k)])
    return all_candidates


# ======================== 3. DICTIONARY ========================
_spell = None


def load_dictionary():
    """English word list (pyspellchecker) + your own words from course_words.txt."""
    global _spell
    if _spell is None:
        try:
            from spellchecker import SpellChecker
            _spell = SpellChecker(distance=1)            # only 1-letter corrections (safe)
            if os.path.exists(COURSE_WORDS):
                with open(COURSE_WORDS, encoding="utf-8") as f:
                    lines = [l for l in f if not l.strip().startswith("#")]   # skip comments
                words = re.findall(r"[A-Za-z]+", " ".join(lines))
                _spell.word_frequency.load_words([w.lower() for w in words] * 50)
        except Exception as error:
            print("Dictionary not available (", error, ") -> pip install pyspellchecker")
            _spell = False
    return _spell


def real_word_ratio(text):
    """Fraction of the words that are real (dictionary) words."""
    words = re.findall(r"[A-Za-z]+", text)
    if not words or not _spell:
        return 0.0
    return len(_spell.known([w.lower() for w in words])) / len(set(w.lower() for w in words))


def fix_typos(text):
    """Fix unknown words that are exactly 1 letter away from a real word."""
    def fix(match):
        word = match.group(0)
        low = word.lower()
        if len(low) < 4 or low in _spell:
            return word
        if word[0].isupper() and word[1:].islower():
            return word                                  # "Kenan": probably a name, keep it
        better = _spell.correction(low)
        if not better or better == low:
            return word
        return better.upper() if word.isupper() else better
    return re.sub(r"[A-Za-z]+", fix, text)


def choose(candidates, cfg):
    """Pick the best candidate: model score (+ bonus for real words)."""
    if cfg["dictionary"] and load_dictionary():
        def score(c):
            return np.log(max(c[1], 1e-9)) + cfg["dict_weight"] * real_word_ratio(c[0])
        text, conf = max(candidates, key=score)
        return (fix_typos(text) if conf < cfg["fix_below"] else text), conf
    return max(candidates, key=lambda c: c[1])


# ======================== 4. THE WHOLE PAGE ========================

def read_text(board, debug_name=None, settings=None):
    """Find and read all text lines.
    Returns a list of {"text", "confidence", "important", "box", "raw"}.
    settings: change DEFAULTS for one call (used by accuracy_report.py)."""
    cfg = dict(DEFAULTS, **(settings or {}))
    if not load_model():
        return []
    clean = normalize_colors(board)
    ink = find_ink(clean)
    underlines, _ = find_underlines(ink, clean)
    h = clean.shape[0]
    lines = detect_lines(clean, ink)
    boxes = [box for line in lines for box in line]      # all word boxes, in reading order
    line_of = [n for n, line in enumerate(lines) for _ in line]

    page = clean.copy()
    page[underlines > 0] = (255, 255, 255)               # paint the underlines white
    crops, owners = [], []                               # owners[i] = which box crop i is
    for b, box in enumerate(boxes):
        crop = cut_word(page, box)
        if cfg["input"] in ("ink", "both"):
            crops.append(prepare(ink_image(crop)))
            owners.append(b)
        if cfg["input"] in ("color", "both"):
            crops.append(prepare(crop))
            owners.append(b)
    candidates = read_crops(crops, cfg) if crops else []
    per_box = [[] for _ in boxes]
    for b, cands in zip(owners, candidates):
        per_box[b].extend(cands)

    if debug_name:
        os.makedirs("debug_lines", exist_ok=True)
        boxes_img = clean.copy()
    words = [[] for _ in lines]                          # the kept words of every line
    for b, (x0, y0, x1, y1) in enumerate(boxes):
        raw_text, _ = max(per_box[b], key=lambda c: c[1])
        text, conf = choose(per_box[b], cfg)
        has_letters = any(ch.isalpha() for ch in text)
        keep = text and conf >= cfg["drop_below"] and (has_letters or conf >= LOW_CONFIDENCE)
        if debug_name:
            color = (0, 180, 0) if keep and conf >= LOW_CONFIDENCE else (0, 0, 255)
            cv2.rectangle(boxes_img, (x0, y0), (x1, y1), color, 2)
            cv2.putText(boxes_img, str(b), (x0, max(15, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imwrite(f"debug_lines/{debug_name}_word_{b}.png", crops[owners.index(b)])
        if keep:                                         # very unsure words are not sent
            words[line_of[b]].append((text, conf, raw_text, (x0, y0, x1, y1)))

    results = []
    for line in words:
        if not line:
            continue
        x0 = min(w[3][0] for w in line)
        y0 = min(w[3][1] for w in line)
        x1 = max(w[3][2] for w in line)
        y1 = max(w[3][3] for w in line)
        important = bool(underlines[max(0, y1 - 40):min(h, y1 + 40), x0:x1].any())
        results.append({"text": " ".join(w[0] for w in line),
                        "confidence": min(w[1] for w in line),   # the weakest word decides
                        "important": important, "box": (x0, y0, x1, y1),
                        "raw": " ".join(w[2] for w in line)})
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
            for r in results:
                print(f"conf {r['confidence']:.2f} -> {format_line(r)}   (TrOCR alone: {r['raw']})")
                out.write(format_line(r) + "\n")
            out.write("\n")
    print("\nSaved ocr_results.txt and debug_lines/*_boxes.png")
