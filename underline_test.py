# underline_test.py
# COMPARISON of 4 ways to find the important (underlined) lines - with a known answer.
#
#   python underline_test.py      -> underline_results.json + report_images/underline_methods.png
#
# Two questions:
#   1. Which method finds the lines?  Morphological OPENING (mine) or the HOUGH line transform
#      (the classic way to find straight lines, cv2.HoughLinesP)?
#   2. Do my CHECKS matter? (thin, long, not at the paper edge, not across the page, writing
#      above, as dark as the writing - board_core.keep_real_underlines)
#   -> 2 x 2 = 4 methods. Every method gives an "underline mask"; then the SAME rule as the live
#      program decides if a text line is important (an underline just below it, ocr_reader.read_text).
#
# Test data:
#   real      : the 7 real pages in real_tests/ (13 lines, 4 underlined), lines found by CRAFT
#   synthetic : 150 generated pages made of REAL handwritten words (cut from my test pages,
#               real_tests/words/), in random sizes, slants and marker colours, with traps that
#               happen in real life: letters with long tails (g, y), long dashes inside the
#               text (A ---> B), ruled notebook paper, soft shadow lines, the paper edge.
#               Underlines are tilted, wavy, sometimes double, sometimes under one word only
#               (at least 90 px: the program's rule is "an underline is >= 80 px, a word, not a tail").

import glob
import json
import os
import time
import cv2
import numpy as np
import board_core as core

N_SYNTHETIC = 150
SEED = 3
PAGE_W, PAGE_H = 600, 460


# ======================== THE 4 METHODS ========================

def hough_candidates(ink):
    """Classic alternative: probabilistic Hough transform. Every ink pixel votes for the
    lines that pass through it; segments with enough votes, >= 80 px long and almost
    horizontal (< 10 degrees) are candidate underlines."""
    segments = cv2.HoughLinesP(ink, rho=1, theta=np.pi / 180, threshold=60,
                               minLineLength=core.UNDERLINE_MIN_LEN, maxLineGap=10)
    mask = np.zeros_like(ink)
    for x1, y1, x2, y2 in (segments.reshape(-1, 4) if segments is not None else []):   # (N,1,4) or (N,4)
        if abs(y2 - y1) <= np.tan(np.radians(10)) * abs(x2 - x1):
            cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 5)
    return cv2.bitwise_and(mask, cv2.dilate(ink, np.ones((3, 3), np.uint8)))


def no_checks(candidates):
    """Keep every candidate that is long enough - no other check."""
    kept = np.zeros_like(candidates)
    contours, _ = cv2.findContours(candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.boundingRect(c)[2] >= 0.8 * core.UNDERLINE_MIN_LEN:
            cv2.drawContours(kept, [c], -1, 255, -1)
    return kept


METHODS = {
    "Hough (no checks)": lambda ink, board: no_checks(hough_candidates(ink)),
    "Hough + my checks": lambda ink, board: core.keep_real_underlines(hough_candidates(ink), ink, board)[0],
    "Opening (no checks)": lambda ink, board: no_checks(core.underline_candidates(ink)),
    "Opening + my checks (final)": lambda ink, board: core.find_underlines(ink, board)[0],
}


def is_important(box, underlines):
    """The rule of ocr_reader.read_text: an underline just below the text line."""
    x0, y0, x1, y1 = box
    return bool(underlines[max(0, y1 - 40):y1 + 40, x0:x1].any())


def add(counts, truth, predicted):
    key = ("tp" if predicted else "fn") if truth else ("fp" if predicted else "tn")
    counts[key] += 1


# ======================== SYNTHETIC PAGES ========================

INK = [(30, 30, 30), (150, 60, 20), (40, 40, 190), (40, 130, 40)]       # black, blue, red, green (BGR)


_WORDS = []


def real_words():
    """Handwritten words cut out of my real test pages (real_tests/words/, made once from the
    CRAFT word boxes, underlines removed). The synthetic pages are built from REAL handwriting."""
    if not _WORDS:
        for p in sorted(glob.glob(os.path.join("real_tests", "words", "*.png"))):
            _WORDS.append((cv2.imread(p, cv2.IMREAD_GRAYSCALE) < 128).astype(np.float32))
    return _WORDS


def paste_word(page, word, x, bottom, height, color, slant):
    """Paste one real word (scaled, slanted, in a marker colour); returns its box."""
    scale = height / word.shape[0]
    w = max(1, int(word.shape[1] * scale))
    mask = cv2.resize(word, (w, int(height)), interpolation=cv2.INTER_AREA)
    shear = np.float32([[1, -slant, slant * height], [0, 1, 0]])
    mask = cv2.warpAffine(mask, shear, (w + int(abs(slant) * height), int(height)))
    h, w = mask.shape
    y0 = int(bottom - h)
    if x + w > PAGE_W - 10 or y0 < 0 or bottom > PAGE_H:
        return None
    a = cv2.GaussianBlur(mask, (3, 3), 0)[:, :, None]
    region = page[y0:y0 + h, x:x + w].astype(np.float32)
    page[y0:y0 + h, x:x + w] = (region * (1 - a) + np.float32(color) * a).astype(np.uint8)
    ys, xs = np.nonzero(mask > 0.5)
    return x + xs.min(), y0 + ys.min(), x + xs.max(), y0 + ys.max()


def make_page(rng):
    """One page + the true lines [(box, underlined?)]."""
    yy, xx = np.mgrid[0:PAGE_H, 0:PAGE_W].astype(np.float32)
    light = 238 - rng.uniform(0, 25) * xx / PAGE_W - rng.uniform(0, 15) * yy / PAGE_H
    page = np.dstack([light * 0.96, light * 0.985, light])
    traps = {"ruled paper": rng.random() < 0.3, "shadow line": rng.random() < 0.25,
             "paper edge": rng.random() < 0.2}
    if traps["ruled paper"]:                                  # trap: ruled notebook paper
        for y in range(70, PAGE_H, 42):
            cv2.line(page, (0, y), (PAGE_W - 1, y), (225, 205, 175), 2)
    if traps["shadow line"]:                                  # trap: a soft shadow line / paper fold
        shadow = np.zeros((PAGE_H, PAGE_W), np.float32)
        y = int(rng.uniform(0.2, 0.9) * PAGE_H)
        x0 = int(rng.uniform(0, 0.3) * PAGE_W)
        cv2.line(shadow, (x0, y), (x0 + int(rng.uniform(0.3, 0.6) * PAGE_W), y + int(rng.integers(-8, 8))), 1.0, 6)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 3)
        page *= (1 - 0.35 * shadow)[:, :, None]
    if traps["paper edge"]:                                   # trap: the table below the paper edge
        page[PAGE_H - int(rng.integers(4, 10)):, :] *= 0.45
    page = np.clip(page, 0, 255).astype(np.uint8)

    truth = []
    words = real_words()
    bottom = int(rng.integers(80, 120))
    while bottom < PAGE_H - 30:
        height = rng.uniform(45, 75)                           # height of the words on this line
        thick_line = int(rng.integers(3, 6))
        slant = rng.uniform(-0.1, 0.25)
        color = INK[int(rng.integers(0, len(INK)))]
        x = int(rng.integers(15, 150))
        placed, box = [], [1e9, 1e9, -1e9, -1e9]
        info = {**traps, "plain paper": not any(traps.values()), "dash in text": False,
                "coloured ink": color != INK[0], "tilted underline (> 2°)": False, "double underline": False}
        for k in range(int(rng.integers(1, 4))):
            if k == 1 and rng.random() < 0.2:                 # trap: a long dash inside the text (A ---> B)
                y_mid = int(bottom - height * 0.45)
                length = int(rng.integers(70, 130))
                if x + length + 60 > PAGE_W - 15:
                    break
                for a, b in [((x, y_mid), (x + length, y_mid)), ((x + length, y_mid), (x + length - 14, y_mid - 10)),
                             ((x + length, y_mid), (x + length - 14, y_mid + 10))]:
                    cv2.line(page, a, b, color, thick_line, cv2.LINE_AA)
                box = [min(box[0], x), min(box[1], y_mid - 10), max(box[2], x + length), max(box[3], y_mid + 10)]
                x += length + int(height * 0.4)
                info["dash in text"] = True
            got = paste_word(page, words[int(rng.integers(0, len(words)))], x,
                             bottom + rng.normal(0, 3), height * rng.uniform(0.9, 1.1), color, slant)
            if got is None:                                    # the word does not fit: end of the line
                break
            placed.append((got[0], got[2]))
            box = [min(box[0], got[0]), min(box[1], got[1]), max(box[2], got[2]), max(box[3], got[3])]
            x = int(got[2] + height * rng.uniform(0.4, 0.8))
        if not placed:
            break
        words_x = placed
        box = [int(v) for v in box]
        # the program's rule: an underline is at least 80 px (a word, not a letter tail),
        # so only lines at least 90 px wide get one
        underlined = rng.random() < 0.35 and box[2] - box[0] >= 90
        if underlined:
            # whole line, or only one word (when that word is long enough to be seen as a line)
            ux0, ux1 = box[0] - int(rng.integers(0, 10)), box[2] + int(rng.integers(0, 10))
            longest = max(words_x, key=lambda w: w[1] - w[0])
            if rng.random() < 0.3 and longest[1] - longest[0] >= 100:
                ux0, ux1 = int(longest[0]) - 4, int(longest[1]) + 4
            uy = box[3] + int(rng.integers(4, 12))
            degrees = rng.uniform(-3, 3)
            tilt = np.tan(np.radians(degrees))
            info["tilted underline (> 2°)"] = abs(degrees) > 2
            amp, period = rng.uniform(0, 2.5), rng.uniform(60, 140)
            line_color = color if rng.random() < 0.8 else INK[int(rng.integers(0, len(INK)))]
            info["double underline"] = rng.random() < 0.15
            for k in range(2 if info["double underline"] else 1):     # sometimes a double underline
                xs = np.arange(ux0, ux1)
                ys = uy + 9 * k + tilt * (xs - ux0) + amp * np.sin(2 * np.pi * xs / period)
                cv2.polylines(page, [np.stack([xs, ys], 1).astype(np.int32)], False, line_color,
                              int(rng.integers(3, 6)), cv2.LINE_AA)
        truth.append((tuple(box), underlined, info))
        bottom = box[3] + int(rng.integers(70, 105))
    page = cv2.GaussianBlur(page, (3, 3), 0).astype(np.float32) + rng.normal(0, 2.0, page.shape)
    return np.clip(page, 0, 255).astype(np.uint8), truth


# ======================== REAL PAGES ========================

def real_pages(folder="real_tests"):
    """Real pages: CRAFT lines + the true '* ' marks of the .gt.txt (matched in reading order)."""
    import ocr_reader
    pages = []
    for gt_path in sorted(glob.glob(os.path.join(folder, "*.gt.txt"))):
        img = cv2.imread(gt_path[:-7] + ".png")
        truth = [l.strip().startswith("*") for l in open(gt_path, encoding="utf-8") if l.strip()]
        clean = core.normalize_colors(img)
        lines = ocr_reader.detect_lines(clean, core.find_ink(clean))
        boxes = [(min(b[0] for b in line), min(b[1] for b in line),
                  max(b[2] for b in line), max(b[3] for b in line)) for line in lines]
        if len(boxes) != len(truth):
            print(f"  skipped {os.path.basename(gt_path)}: {len(boxes)} lines found, {len(truth)} real")
            continue
        pages.append((img, [(b, t, {}) for b, t in zip(boxes, truth)]))
    return pages


def evaluate_pages(pages):
    """Confusion counts per method, time per page, and accuracy per condition (trap)."""
    counts = {m: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for m in METHODS}
    ms = {m: 0.0 for m in METHODS}
    by_condition = {m: {} for m in METHODS}
    for img, truth in pages:
        clean = core.normalize_colors(img)
        ink = core.find_ink(clean)
        for name, method in METHODS.items():
            t0 = time.perf_counter()
            underlines = method(ink, clean)
            ms[name] += 1000 * (time.perf_counter() - t0)
            for box, underlined, info in truth:
                predicted = is_important(box, underlines)
                add(counts[name], underlined, predicted)
                for condition, present in info.items():
                    if present:
                        c = by_condition[name].setdefault(condition, {"lines": 0, "correct": 0})
                        c["lines"] += 1
                        c["correct"] += int(predicted == underlined)
    return counts, {m: v / max(1, len(pages)) for m, v in ms.items()}, by_condition


def example_picture(img, truth, path):
    """One page, 4 panels: what each method finds (red) and which lines it marks (orange)."""
    clean = core.normalize_colors(img)
    ink = core.find_ink(clean)
    tiles = []
    for name, method in METHODS.items():
        underlines = method(ink, clean)
        t = clean.copy()
        t[cv2.dilate(underlines, np.ones((3, 3), np.uint8)) > 0] = (0, 0, 255)
        for box, underlined, _ in truth:
            marked = is_important(box, underlines)
            color = (0, 140, 255) if marked else (0, 160, 0)
            if marked != underlined:
                color = (255, 0, 255)                  # wrong decision
            cv2.rectangle(t, box[:2], box[2:], color, 2)
        cv2.putText(t, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 0, 120), 2)
        tiles.append(t)
    cv2.imwrite(path, np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))


def main():
    rng = np.random.default_rng(SEED)
    synthetic = [make_page(rng) for _ in range(N_SYNTHETIC)]
    n_lines = sum(len(t) for _, t in synthetic)
    n_under = sum(u for _, t in synthetic for _, u, _ in t)
    print(f"synthetic: {N_SYNTHETIC} pages, {n_lines} lines, {n_under} underlined")
    results = {"synthetic": {}, "real": {}}
    (results["synthetic"]["counts"], results["synthetic"]["ms"],
     results["synthetic"]["by_condition"]) = evaluate_pages(synthetic)
    results["synthetic"].update(pages=N_SYNTHETIC, lines=n_lines, underlined=int(n_under))
    try:
        real = real_pages()
        results["real"]["counts"], results["real"]["ms"], _ = evaluate_pages(real)
        results["real"].update(pages=len(real), lines=sum(len(t) for _, t in real),
                               underlined=int(sum(u for _, t in real for _, u, _ in t)))
    except Exception as error:                                  # EasyOCR (CRAFT) not installed
        print("real pages skipped:", error)
    for part in ("real", "synthetic"):
        for name, c in results[part].get("counts", {}).items():
            acc = (c["tp"] + c["tn"]) / max(1, sum(c.values()))
            print(f"{part:9s} {name:28s} TP {c['tp']:3d} FN {c['fn']:3d} FP {c['fp']:3d} TN {c['tn']:3d}"
                  f" | accuracy {100 * acc:5.1f}% | {results[part]['ms'][name]:.1f} ms/page")
    os.makedirs("report_images", exist_ok=True)
    # example picture: a typical page (no ruled paper) with an underline and a trap, where the
    # 4 methods do not agree (the statistics above are over all pages)
    fallback = None
    for img, truth in synthetic:
        clean = core.normalize_colors(img)
        ink = core.find_ink(clean)
        decisions = {n: [is_important(b, m(ink, clean)) for b, _, _ in truth] for n, m in METHODS.items()}
        if not any(u for _, u, _ in truth) or len({tuple(d) for d in decisions.values()}) < 3:
            continue
        fallback = fallback or (img, truth)
        info = truth[0][2]
        final_ok = decisions["Opening + my checks (final)"] == [u for _, u, _ in truth]
        has_trap = info["shadow line"] or info["paper edge"] or any(i["dash in text"] for _, _, i in truth)
        if final_ok and has_trap and not info["ruled paper"]:
            fallback = (img, truth)
            break
    if fallback:
        example_picture(*fallback, "report_images/underline_methods.png")
    with open("underline_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print("Saved underline_results.json and report_images/underline_methods.png")


if __name__ == "__main__":
    main()
