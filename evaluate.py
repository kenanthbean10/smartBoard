# evaluate.py
# Turn results into NUMBERS for the report.
#
#   python evaluate.py text <ocr_text.txt> <ground_truth.txt>
#       -> CER (character error rate), WER (word error rate) and word accuracy
#   python evaluate.py cer  <ocr_text.txt> <ground_truth.txt>      (same as "text")
#   python evaluate.py ink  <memory.png> <gt_board.png>
#       -> how well the board memory kept the writing: precision, recall, F1, ghost pixels
#
# Definitions (standard in handwriting recognition, e.g. the TrOCR paper):
#   CER = (substitutions + deletions + insertions) / number of characters in the truth
#   WER = the same with WORDS instead of characters
#   word accuracy = words read exactly right / words in the truth

import re
import sys
import cv2
import numpy as np

from board_core import find_ink

TOLERANCE = 3        # px: strokes may shift 1-2 pixels between frames


def normalize_text(text, case_sensitive=False):
    """Remove our display marks (*, star, (?)), and use one space everywhere."""
    text = text.replace("(?)", " ").replace("⭐", " ")
    text = re.sub(r"^\s*\*\s", " ", text, flags=re.M)
    text = re.sub(r"^=== .* ===$", " ", text, flags=re.M)     # page titles in lecture_notes.txt
    text = " ".join(text.split())
    return text if case_sensitive else text.lower()


def edit_counts(pred, truth):
    """Levenshtein alignment between two sequences (letters or words).
    Returns (substitutions, deletions, insertions) of the cheapest alignment."""
    n, m = len(truth), len(pred)
    # cost[i][j] = (errors, subs, dels, ins) to turn pred[:j] into truth[:i]
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            same = truth[i - 1] == pred[j - 1]
            diag = prev[j - 1]
            options = [
                (diag[0] + (not same), diag[1] + (not same), diag[2], diag[3]),   # match/replace
                (prev[j][0] + 1, prev[j][1], prev[j][2] + 1, prev[j][3]),         # missing letter
                (cur[j - 1][0] + 1, cur[j - 1][1], cur[j - 1][2], cur[j - 1][3] + 1),  # extra letter
            ]
            cur.append(min(options))
        prev = cur
    _, subs, dels, ins = prev[m]
    return subs, dels, ins


def text_scores(pred_text, truth_text, case_sensitive=False):
    """All text metrics at once (numbers, not percentages)."""
    pred = normalize_text(pred_text, case_sensitive)
    truth = normalize_text(truth_text, case_sensitive)
    s, d, i = edit_counts(pred, truth)
    ws, wd, wi = edit_counts(pred.split(), truth.split())
    chars, words = max(1, len(truth)), max(1, len(truth.split()))
    return {"chars": len(truth), "char_errors": s + d + i, "cer": (s + d + i) / chars,
            "words": len(truth.split()), "word_errors": ws + wd + wi, "wer": (ws + wd + wi) / words,
            "words_correct": len(truth.split()) - ws - wd,
            "word_accuracy": (len(truth.split()) - ws - wd) / words}


def ink_scores(pred_img, gt_img, tolerance=TOLERANCE):
    """precision (how much found ink is real), recall (how much real ink was found), F1,
    and ghost pixels ('ink' that is not on the real board, e.g. a frozen hand)."""
    pred = find_ink(pred_img) > 0
    gt = find_ink(gt_img) > 0
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    gt_near = cv2.dilate(gt.astype(np.uint8), kernel) > 0       # "close enough" to real ink
    pred_near = cv2.dilate(pred.astype(np.uint8), kernel) > 0
    precision = np.count_nonzero(pred & gt_near) / max(1, np.count_nonzero(pred))
    recall = np.count_nonzero(gt & pred_near) / max(1, np.count_nonzero(gt))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    ghosts = np.count_nonzero(pred & ~gt_near)
    return {"precision": precision, "recall": recall, "f1": f1, "ghost_pixels": ghosts}


def align(pred, truth):
    """Letter-by-letter alignment (Levenshtein with backtrace).
    Returns pairs (true letter, read letter); None = letter missing / letter extra."""
    n, m = len(truth), len(pred)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1,
                          D[i - 1, j - 1] + (truth[i - 1] != pred[j - 1]))
    pairs, i, j = [], n, m
    while i > 0 or j > 0:                                # walk back along the cheapest path
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (truth[i - 1] != pred[j - 1]):
            pairs.append((truth[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            pairs.append((truth[i - 1], None))           # a letter was not read
            i -= 1
        else:
            pairs.append((None, pred[j - 1]))            # an extra letter was read
            j -= 1
    return pairs[::-1]


def _label(ch):
    return "-" if ch is None else ("_" if ch == " " else ch)


def save_char_confusion(pairs, path, top=16):
    """Confusion matrix of letters: row = real letter, column = letter the model read.
    The diagonal = correct. '-' = missing (column) or extra (row) letter, '_' = space."""
    from collections import Counter
    counts = Counter((_label(t), _label(p)) for t, p in pairs)
    freq = Counter()
    for (t, p), k in counts.items():
        freq[t] += k
        freq[p] += k
    labels = [c for c, _ in freq.most_common() if c != "-"][:top] + ["-"]
    cell, left, head = 34, 40, 70
    size = left + cell * len(labels)
    img = np.full((head + cell * len(labels) + 40, size + 10, 3), 255, np.uint8)
    cv2.putText(img, "real letter (rows) vs letter read (columns)", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    for k, lab in enumerate(labels):
        cv2.putText(img, lab, (left + k * cell + 11, head - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(img, lab, (12, head + k * cell + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    for r, t in enumerate(labels):
        row_total = sum(counts[(t, p)] for p in labels) or 1
        for c, p in enumerate(labels):
            k = counts[(t, p)]
            x, y = left + c * cell, head + r * cell
            if k:
                share = 0.3 + 0.7 * k / row_total                 # always visible
                color = (int(255 - 215 * share), int(255 - 200 * share), 255) if t != p else \
                        (int(255 - 200 * share), int(255 - 60 * share), int(255 - 200 * share))
                cv2.rectangle(img, (x, y), (x + cell, y + cell), color, -1)
                cv2.putText(img, str(k), (x + 4, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            cv2.rectangle(img, (x, y), (x + cell, y + cell), (200, 200, 200), 1)
    cv2.putText(img, "green = correct, red = mistake, '-' = missing/extra, '_' = space",
                (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1)
    cv2.imwrite(path, img)
    mistakes = sorted(((k, t, p) for (t, p), k in counts.items() if t != p), reverse=True)
    return counts, mistakes


def binary_confusion(tp, fp, fn, tn):
    """The usual numbers of a 2 x 2 confusion matrix."""
    total = max(1, tp + fp + fn + tn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {"accuracy": (tp + tn) / total, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(1e-9, precision + recall)}


def save_binary_confusion(tp, fp, fn, tn, path, title, positive, negative,
                          predicted_positive=None, predicted_negative=None):
    """Draw a 2 x 2 confusion matrix (rows = truth, columns = prediction)."""
    img = np.full((330, 560, 3), 255, np.uint8)
    cv2.putText(img, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(img, "predicted:", (190, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)
    cv2.putText(img, predicted_positive or positive, (190, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, predicted_negative or negative, (370, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cells = [((0, 0), tp, "TP", True), ((0, 1), fn, "FN", False),
             ((1, 0), fp, "FP", False), ((1, 1), tn, "TN", True)]
    for (r, c), k, name, good in cells:
        x, y = 180 + c * 180, 95 + r * 80
        cv2.rectangle(img, (x, y), (x + 175, y + 75), (200, 235, 200) if good else (205, 205, 245), -1)
        cv2.putText(img, f"{name} = {k:,}", (x + 10, y + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    cv2.putText(img, "truth: " + positive, (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(img, "truth: " + negative, (10, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    m = binary_confusion(tp, fp, fn, tn)
    cv2.putText(img, f"accuracy {100 * m['accuracy']:.1f}%   precision {100 * m['precision']:.1f}%   "
                f"recall {100 * m['recall']:.1f}%   F1 {100 * m['f1']:.1f}%",
                (10, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(path, img)
    return m


def read_file(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] in ("text", "cer", "wer"):
        r = text_scores(read_file(sys.argv[2]), read_file(sys.argv[3]))
        print(f"CER = {r['char_errors']}/{r['chars']} = {100 * r['cer']:.1f}%   (0% = perfect)")
        print(f"WER = {r['word_errors']}/{r['words']} = {100 * r['wer']:.1f}%")
        print(f"Word accuracy = {r['words_correct']}/{r['words']} = {100 * r['word_accuracy']:.1f}%")
    elif len(sys.argv) == 4 and sys.argv[1] == "ink":
        a, b = cv2.imread(sys.argv[2]), cv2.imread(sys.argv[3])
        if a is None or b is None or a.shape != b.shape:
            print("Cannot open the images, or they have different sizes "
                  "(use the same video + REUSE_CORNERS = True)")
            sys.exit(1)
        r = ink_scores(a, b)
        print(f"precision {r['precision']:.3f} | recall {r['recall']:.3f} | F1 {r['f1']:.3f} "
              f"| ghost pixels {r['ghost_pixels']}")
    else:
        print("Usage: python evaluate.py text <ocr_text.txt> <ground_truth.txt>")
        print("       python evaluate.py ink  <memory.png> <gt_board.png>")
