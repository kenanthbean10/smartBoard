# model_comparison.py
# COMPARISON of handwriting-reading MODELS on the same pictures.
# Everything else stays the same for every model: the same CRAFT word boxes, the same ink image,
# the same dictionary step. Only the model that turns a word picture into text changes.
#
#   python model_comparison.py              -> the real pages in real_tests/ (all models found)
#   python model_comparison.py --iam 100    -> + 100 lines of the IAM test set (standard dataset,
#                                              needs once: pip install datasets)
#   python model_comparison.py --models easyocr tesseract     -> only some models
#
# Models:
#   TrOCR small / base / large  - Vision Transformer + text Transformer (Microsoft), trained on
#                                 IAM handwriting. base = the model of the live program.
#   EasyOCR (CRNN)              - CNN + LSTM + CTC, the older deep-learning design (EasyOCR's
#                                 own reader, trained mostly on printed / scene text)
#   Tesseract 5 (LSTM)          - the classic open-source OCR engine, made for printed documents
#                                 (Windows: install from https://github.com/UB-Mannheim/tesseract/wiki)
#
# Output: model_comparison.csv (one row per page / line and model), model_comparison.json
#         (model sizes, speed, letter pairs for the confusion matrices) -> evaluation.ipynb

import argparse
import glob
import json
import os
import re
import time
import cv2
import numpy as np
import ocr_reader
import evaluate

MODELS = {   # key: (label, kind, Hugging Face name)
    "trocr-small": ("TrOCR-small", "trocr", "microsoft/trocr-small-handwritten"),
    "trocr-base":  ("TrOCR-base (mine)", "trocr", "microsoft/trocr-base-handwritten"),
    "trocr-large": ("TrOCR-large", "trocr", "microsoft/trocr-large-handwritten"),
    "easyocr":     ("EasyOCR (CRNN)", "easyocr", None),
    "tesseract":   ("Tesseract 5 (LSTM)", "tesseract", None),
}
ORIGINAL_READ, ORIGINAL_LOAD = ocr_reader.read_crops, ocr_reader.load_model
# keep every word: the live program drops words with confidence < 0.2, but every model
# measures its confidence differently, so for a fair comparison nothing is dropped
SETTINGS = {"drop_below": 0.0}


# ======================== ONE READER PER MODEL ========================
# Every reader has the same shape as ocr_reader.read_crops: a list of word pictures in,
# a list of [(text, confidence), ...] candidates out. So read_text() can use any of them.

def use_trocr(name):
    ocr_reader.OCR_MODEL = name
    ocr_reader._model = ocr_reader._processor = None          # forget the model loaded before
    ocr_reader.read_crops, ocr_reader.load_model = ORIGINAL_READ, ORIGINAL_LOAD
    if not ORIGINAL_LOAD():
        return None
    return sum(p.numel() for p in ocr_reader._model.parameters())


def use_easyocr():
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, detector=False, verbose=False)

    def read(crops, cfg):
        out = []
        for crop in crops:
            found = reader.recognize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), detail=1, paragraph=False)
            text = " ".join(r[1] for r in found)
            conf = float(min((r[2] for r in found), default=0.0))
            out.append([(ocr_reader.clean_text(text), conf)])
        return out
    ocr_reader.read_crops, ocr_reader.load_model = read, lambda: True
    return sum(p.numel() for p in reader.recognizer.parameters())


def use_tesseract():
    import pytesseract
    windows = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt" and os.path.exists(windows):
        pytesseract.pytesseract.tesseract_cmd = windows
    pytesseract.get_tesseract_version()                          # error if not installed

    def read(crops, cfg):
        out = []
        for crop in crops:
            data = pytesseract.image_to_data(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), lang="eng",
                                             config="--psm 7", output_type=pytesseract.Output.DICT)
            words = [(w, float(c)) for w, c in zip(data["text"], data["conf"]) if w.strip() and float(c) >= 0]
            text = " ".join(w for w, _ in words)
            conf = np.mean([c for _, c in words]) / 100 if words else 0.0
            out.append([(ocr_reader.clean_text(text), float(conf))])
        return out
    ocr_reader.read_crops, ocr_reader.load_model = read, lambda: True
    return None


def use(key):
    label, kind, name = MODELS[key]
    if kind == "trocr":
        return use_trocr(name)
    return use_easyocr() if kind == "easyocr" else use_tesseract()


# ======================== DATA ========================

def real_pages(folder="real_tests"):
    pages = []
    for gt in sorted(glob.glob(os.path.join(folder, "*.gt.txt"))):
        pages.append((os.path.basename(gt[:-7]), cv2.imread(gt[:-7] + ".png"),
                      open(gt, encoding="utf-8").read()))
    return pages


def iam_lines(n):
    """The first n lines of the IAM test set (Teklia/IAM-line on Hugging Face, 2,915 lines,
    images 128 px high). IAM writes ' .' and ' ,' with a space: we remove the space before
    punctuation in the truth AND in every model's answer, so no model is punished for it."""
    from datasets import load_dataset
    data = load_dataset("Teklia/IAM-line", split="test", streaming=True)
    lines = []
    for i, example in enumerate(data):
        if i >= n:
            break
        img = cv2.cvtColor(np.array(example["image"].convert("RGB")), cv2.COLOR_RGB2BGR)
        lines.append((f"iam_{i:03d}", img, example["text"]))
    return lines


def no_space_before_punct(text):
    return re.sub(r"\s+([.,;:!?'])", r"\1", text)


# ======================== RUN ========================

def restore():
    """Back to the model of the live program (TrOCR-base), after the comparison."""
    ocr_reader.OCR_MODEL = MODELS["trocr-base"][2]
    ocr_reader._model = ocr_reader._processor = None
    ocr_reader.read_crops, ocr_reader.load_model = ORIGINAL_READ, ORIGINAL_LOAD


def main(argv=None):
    """argv: the command-line words, e.g. ["--iam", "100"] (None = the real command line)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--iam", type=int, default=0, help="also read this many IAM test lines")
    parser.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args(argv)
    try:
        run(args)
    finally:
        restore()


def run(args):

    pages = real_pages()
    iam = []
    if args.iam:
        try:
            iam = iam_lines(args.iam)
            print(f"IAM: {len(iam)} test lines loaded")
        except Exception as error:
            print("IAM not loaded (", error, ") -> pip install datasets")

    # find the word boxes once (CRAFT), so the time below is only the reading model
    for _, img, _ in pages:
        ocr_reader.detect_lines(*_clean_and_ink(img))

    rows, info = [], {}
    for key in args.models:
        label = MODELS[key][0]
        print(f"\n=== {label} ===")
        try:
            params = use(key)
        except Exception as error:
            print(f"   skipped: {error}")
            continue
        if params is None and MODELS[key][1] == "trocr":
            print("   skipped: TrOCR could not be loaded")
            continue
        info[label] = {"parameters": params, "pairs": [], "seconds": 0.0, "words": 0}

        # 1. real pages: the whole live pipeline (CRAFT boxes -> ink image -> model -> dictionary)
        for name, img, truth in pages:
            t0 = time.perf_counter()
            results = ocr_reader.read_text(img, settings=SETTINGS)
            seconds = time.perf_counter() - t0
            output = "\n".join(r["text"] for r in results)
            s = evaluate.text_scores(output, truth)
            n_boxes = sum(len(l) for l in ocr_reader.detect_lines(*_clean_and_ink(img)))
            rows.append({"dataset": "real pages", "model": label, "item": name,
                         "truth": " / ".join(l.strip() for l in truth.splitlines() if l.strip()),
                         "read": " / ".join(r["text"] for r in results),
                         "chars": s["chars"], "char_errors": s["char_errors"],
                         "words": s["words"], "words_correct": s["words_correct"],
                         "seconds": round(seconds, 3), "boxes": n_boxes})
            if "formula" not in name:
                info[label]["pairs"] += evaluate.align(evaluate.normalize_text(output),
                                                       evaluate.normalize_text(truth))
                info[label]["seconds"] += seconds
                info[label]["words"] += n_boxes
            print(f"   {name:18s} CER {100 * s['cer']:5.1f}%  read: {output!r}")

        # 2. IAM lines: the model alone on standard scanned lines (same dictionary step)
        for name, img, truth in iam:
            t0 = time.perf_counter()
            candidates = ocr_reader.read_crops([ocr_reader.prepare(img)], ocr_reader.DEFAULTS)[0]
            text, _ = ocr_reader.choose(candidates, dict(ocr_reader.DEFAULTS, **SETTINGS))
            seconds = time.perf_counter() - t0
            s = evaluate.text_scores(no_space_before_punct(text), no_space_before_punct(truth))
            rows.append({"dataset": "IAM", "model": label, "item": name, "truth": truth, "read": text,
                         "chars": s["chars"], "char_errors": s["char_errors"],
                         "words": s["words"], "words_correct": s["words_correct"],
                         "seconds": round(seconds, 3), "boxes": 1})
        if iam:
            part = [r for r in rows if r["model"] == label and r["dataset"] == "IAM"]
            cer = sum(r["char_errors"] for r in part) / max(1, sum(r["chars"] for r in part))
            print(f"   IAM ({len(part)} lines): CER {100 * cer:.1f}%")

    import csv
    with open("model_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open("model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(info, f)
    print("\nSaved model_comparison.csv and model_comparison.json  (evaluation.ipynb, section 7.3)")
    for dataset in ("real pages", "IAM"):
        for label in info:
            part = [r for r in rows if r["model"] == label and r["dataset"] == dataset
                    and "formula" not in r["item"]]
            if part:
                chars, errors = sum(r["chars"] for r in part), sum(r["char_errors"] for r in part)
                words, good = sum(r["words"] for r in part), sum(r["words_correct"] for r in part)
                print(f"{dataset:10s} {label:20s} character accuracy {100 * (1 - errors / chars):5.1f}% | "
                      f"word accuracy {100 * good / words:5.1f}%")


def _clean_and_ink(img):
    clean = ocr_reader.normalize_colors(img)
    return clean, ocr_reader.find_ink(clean)


if __name__ == "__main__":
    main()
