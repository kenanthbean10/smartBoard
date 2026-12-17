# accuracy_report.py
# Measures the TEXT accuracy on real pictures, and how much each improvement helps.
#
#   1. Put pictures in a folder (default: test_set and pages). Next to every picture
#      X.png, write the REAL text (what is really written) in X.gt.txt, one line per line.
#        python accuracy_report.py --prepare pages     -> creates the empty .gt.txt files
#   2. python accuracy_report.py                     -> test_set + pages
#      python accuracy_report.py my_folder           -> another folder
#      python accuracy_report.py --quick             -> only the final settings (faster)
#
# Output: a table in the console + accuracy_report.md + accuracy_details.csv
#         + the CONFUSION MATRIX of the letters (report_images/confusion_letters.png and
#           confusion_letters.csv): which real letter was read as which letter
# The same pictures are read with 4 settings (an "ablation study"):
#   A  TrOCR alone          (color photo, greedy decoding)       = the old version
#   B  + beam search        (5 beams)
#   C  + ink image          (any marker color -> dark, contrast stretch)
#   D  + dictionary         (real words + 1-letter typo fixes)    = the final version

import os
import sys
import csv
import glob
import time
import cv2

import evaluate

CONFIGS = [
    ("A  TrOCR alone (old)", {"input": "color", "beams": 1, "candidates": 1, "dictionary": False}),
    ("B  + beam search",     {"input": "color", "beams": 5, "candidates": 5, "dictionary": False}),
    ("C  + ink image",       {"input": "ink",   "beams": 5, "candidates": 5, "dictionary": False}),
    ("D  + dictionary (final)", {}),                         # {} = the DEFAULTS of ocr_reader.py
]
SKIP = ("_bw.", "_important.", "_boxes.", "_line_")


def importance(results, truth):
    """Important lines: for every real line ("* " = underlined), find the line the program
    read that looks most like it, and compare: did the program mark it important (* / star)?"""
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    lines = [l.strip() for l in truth.splitlines() if l.strip()]
    for i, line in enumerate(lines):
        really = line.startswith("*")
        text = line.lstrip("* ")
        if len(results) == len(lines):
            best = results[i]                            # same number of lines: same position
        else:                                            # otherwise: the most similar text
            best = min(results, default=None,
                       key=lambda r: evaluate.text_scores(r["text"], text)["char_errors"])
        marked = bool(best and best["important"])
        counts[("tp" if marked else "fn") if really else ("fp" if marked else "tn")] += 1
    return counts


def find_pairs(folders):
    """(picture, real text) pairs: X.png + X.gt.txt with something written in it."""
    pairs = []
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "*"))):
            if not path.lower().endswith((".png", ".jpg", ".jpeg")) or any(s in path for s in SKIP):
                continue
            gt = os.path.splitext(path)[0] + ".gt.txt"
            if os.path.exists(gt) and evaluate.read_file(gt).strip():
                pairs.append((path, gt))
    return pairs


def prepare(folders):
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "*"))):
            if not path.lower().endswith((".png", ".jpg", ".jpeg")) or any(s in path for s in SKIP):
                continue
            gt = os.path.splitext(path)[0] + ".gt.txt"
            if not os.path.exists(gt):
                open(gt, "w", encoding="utf-8").close()
                print("created", gt)
    print("\nNow open every .gt.txt (Notepad) and type what is REALLY written on the picture,")
    print("one line per line. Then run:  python accuracy_report.py")


def main(argv=None):
    """argv: the command-line words, e.g. ["real_tests"] (None = the real command line)."""
    argv = sys.argv[1:] if argv is None else argv
    args = [a for a in argv if not a.startswith("--")]
    folders = args or ["test_set", "pages"]
    if "--prepare" in argv:
        prepare(folders)
        return
    configs = CONFIGS[-1:] if "--quick" in argv else CONFIGS
    case_sensitive = "--case" in argv
    try:
        import google_ocr                                # optional: only if a key is set
        if google_ocr.API_KEY:
            configs = configs + [("G  Google Vision (cloud)", "google")]
    except ImportError:
        pass

    pairs = find_pairs(folders)
    if not pairs:
        print("No pictures with a .gt.txt file found in", folders)
        print("Run:  python accuracy_report.py --prepare pages   and fill in the .gt.txt files.")
        return
    import ocr_reader
    from board_core import normalize_colors, find_ink
    print(f"{len(pairs)} picture(s), {len(configs)} setting(s).")
    print("Loading the models and finding the text lines once (same boxes for every setting)...")
    if not ocr_reader.load_model():
        return
    for image_path, _ in pairs:                        # fair timing: detection is done once
        clean = normalize_colors(cv2.imread(image_path))
        ocr_reader.detect_lines(clean, find_ink(clean))
    print("Reading...\n")

    details, totals = [], {}
    final_name = [name for name, settings in configs if settings != "google"][-1]
    letter_pairs = []                                    # for the confusion matrix (final setting)
    important = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}     # underlined lines (final setting)
    for name, settings in configs:
        t = totals.setdefault(name, {"chars": 0, "char_errors": 0, "words": 0, "word_errors": 0,
                                      "words_correct": 0, "seconds": 0.0})
        for image_path, gt_path in pairs:
            image = cv2.imread(image_path)
            truth = evaluate.read_file(gt_path)
            start = time.perf_counter()
            if settings == "google":
                results = google_ocr.read_text(image)
            else:
                results = ocr_reader.read_text(image, settings=settings)
            t["seconds"] += time.perf_counter() - start
            predicted = "\n".join(r["text"] for r in results)
            s = evaluate.text_scores(predicted, truth, case_sensitive)
            for key in ("chars", "char_errors", "words", "word_errors", "words_correct"):
                t[key] += s[key]
            if name == final_name:
                letter_pairs += evaluate.align(evaluate.normalize_text(predicted, case_sensitive),
                                               evaluate.normalize_text(truth, case_sensitive))
                for key, k in importance(results, truth).items():
                    important[key] += k
            details.append({"setting": name, "picture": image_path,
                            "truth": " / ".join(l.strip() for l in truth.split("\n") if l.strip()),
                            "read": " / ".join(r["text"] for r in results),
                            "CER %": round(100 * s["cer"], 1), "WER %": round(100 * s["wer"], 1),
                            "word accuracy %": round(100 * s["word_accuracy"], 1)})
            print(f"{name:26s} {os.path.basename(image_path):24s} CER {100 * s['cer']:5.1f}%  "
                  f"-> {details[-1]['read']}")

    # ---------- the table ----------
    lines = ["| setting | character accuracy % | word accuracy % | CER % | WER % | seconds / page |",
             "|---|---|---|---|---|---|"]
    for name, t in totals.items():
        cer = 100 * t["char_errors"] / max(1, t["chars"])
        wer = 100 * t["word_errors"] / max(1, t["words"])
        acc = 100 * t["words_correct"] / max(1, t["words"])
        lines.append(f"| {name} | {max(0.0, 100 - cer):.1f} | {acc:.1f} | {cer:.1f} | {wer:.1f} | "
                     f"{t['seconds'] / len(pairs):.1f} |")
    print("\n" + "\n".join(lines))

    # ---------- confusion matrix of the letters (final setting) ----------
    os.makedirs("report_images", exist_ok=True)
    counts, mistakes = evaluate.save_char_confusion(letter_pairs, "report_images/confusion_letters.png")
    with open("confusion_letters.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["real letter", "read as", "count"])
        for (real, read), k in sorted(counts.items(), key=lambda x: -x[1]):
            writer.writerow([real, read, k])
    correct = sum(k for (real, read), k in counts.items() if real == read)
    print(f"\nLetters ({final_name}): {correct} correct of {sum(counts.values())} aligned positions")
    print("Most frequent mistakes (real -> read):",
          ", ".join(f"{t}->{p} x{k}" for k, t, p in mistakes[:8]) or "none")

    # ---------- confusion matrix of the important (underlined) lines ----------
    imp = evaluate.save_binary_confusion(
        important["tp"], important["fp"], important["fn"], important["tn"],
        "report_images/confusion_important.png", "Important lines (underlined)",
        "underlined", "not underlined", "marked *", "not marked")
    print(f"Important lines: TP {important['tp']} FN {important['fn']} FP {important['fp']} "
          f"TN {important['tn']} -> accuracy {100 * imp['accuracy']:.0f}%")

    first = next(iter(totals.values()))
    with open("accuracy_report.md", "w", encoding="utf-8") as f:
        f.write("# Text accuracy report (Smart Board Notes)\n\n")
        f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M')} | pictures: {len(pairs)} | "
                f"characters: {first['chars']} | words: {first['words']} | "
                f"{'case-sensitive' if case_sensitive else 'not case-sensitive'}\n\n")
        f.write("**Character accuracy** = 100 - CER. **Word accuracy** = words read exactly right / "
                "all words. CER = character error rate, WER = word error rate (edit distance / "
                "length of the real text, the metric used in the TrOCR paper).\n\n")
        f.write("\n".join(lines) + "\n\n")
        f.write(f"## Confusion matrix of the letters ({final_name})\n\n")
        f.write("Text recognition is not a yes/no classification, so the confusion matrix is made "
                "per letter: every real letter is aligned with the letter the model read "
                "(Levenshtein alignment). '-' = a missing or extra letter, '_' = a space.\n\n")
        f.write("![letters](report_images/confusion_letters.png)\n\n")
        f.write("| real | read as | times |\n|---|---|---|\n")
        for k, t, p in mistakes[:15]:
            f.write(f"| {t} | {p} | {k} |\n")
        f.write("\n## Important lines (underlined)\n\n")
        f.write("In the real text, '* ' marks a line that was underlined. Did the program mark "
                "it important?\n\n| TP | FN | FP | TN | accuracy |\n|---|---|---|---|---|\n")
        f.write(f"| {important['tp']} | {important['fn']} | {important['fp']} | {important['tn']} | "
                f"{100 * imp['accuracy']:.0f}% |\n\n![important](report_images/confusion_important.png)\n")
        f.write("\n## Every picture\n\n")
        f.write("| setting | picture | real text | read | CER % | WER % |\n|---|---|---|---|---|---|\n")
        for d in details:
            f.write(f"| {d['setting']} | {os.path.basename(d['picture'])} | {d['truth']} | "
                    f"{d['read']} | {d['CER %']} | {d['WER %']} |\n")
    with open("accuracy_details.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0].keys()))
        writer.writeheader()
        writer.writerows(details)
    print("\nSaved accuracy_report.md, accuracy_details.csv, confusion_letters.csv "
          "and report_images/confusion_letters.png")


if __name__ == "__main__":
    main()
