# evaluate.py
# Turn results into NUMBERS for the report.
#
#   python evaluate.py ink memory_hybrid_30s.png gt_board.png
#       -> how well the board memory kept the writing, compared with the ground truth:
#          precision (how much found ink is real), recall (how much real ink was found), F1
#   python evaluate.py cer ocr_text.txt ground_truth.txt
#       -> CER = character error rate of TrOCR (0% = perfect)

import sys
import cv2
import numpy as np

BLOCK_SIZE, C_VALUE = 151, 10      # same values as board_memory.py
TOLERANCE = 3                      # px: strokes may shift 1-2 pixels between frames


def find_ink(board):
    """Same ink rule as board_memory.py (copied: importing it would start the camera)."""
    darkness = 255 - board.min(axis=2).astype(np.int16)
    saturation = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.int16)
    score = np.clip(darkness + saturation, 0, 255).astype(np.uint8)
    view = cv2.GaussianBlur(255 - score, (5, 5), 0)
    return cv2.adaptiveThreshold(view, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, BLOCK_SIZE, C_VALUE)


def ink_scores(pred_path, gt_path):
    pred = find_ink(cv2.imread(pred_path)) > 0          # ink in the method's memory
    gt = find_ink(cv2.imread(gt_path)) > 0              # ink on the real board
    if pred.shape != gt.shape:
        print("Images have different sizes: use the same video + REUSE_CORNERS = True")
        return
    kernel = np.ones((TOLERANCE, TOLERANCE), np.uint8)
    gt_near = cv2.dilate(gt.astype(np.uint8), kernel) > 0      # "close enough" to real ink
    pred_near = cv2.dilate(pred.astype(np.uint8), kernel) > 0
    precision = np.count_nonzero(pred & gt_near) / max(1, np.count_nonzero(pred))
    recall = np.count_nonzero(gt & pred_near) / max(1, np.count_nonzero(gt))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    ghosts = np.count_nonzero(pred & ~gt_near)           # "ink" that is not on the real board
    print(f"precision {precision:.3f} | recall {recall:.3f} | F1 {f1:.3f} | ghost pixels {ghosts}")


def levenshtein(a, b):
    """Minimum number of letter insertions, deletions and replacements to turn a into b."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1,                  # delete
                           cur[j - 1] + 1,               # insert
                           prev[j - 1] + (ca != cb)))    # replace (free if same letter)
        prev = cur
    return prev[-1]


def cer(ocr_path, gt_path):
    clean = lambda p: " ".join(open(p, encoding="utf-8").read().split())   # one space everywhere
    ocr, truth = clean(ocr_path), clean(gt_path)
    errors = levenshtein(ocr, truth)
    print(f"CER = {errors}/{len(truth)} = {100 * errors / max(1, len(truth)):.1f}%")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "ink":
        ink_scores(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "cer":
        cer(sys.argv[2], sys.argv[3])
    else:
        print("Usage: python evaluate.py ink <memory.png> <gt_board.png>")
        print("       python evaluate.py cer <ocr_text.txt> <ground_truth.txt>")