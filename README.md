# Smart Board Notes

A camera films the teacher writing on a board. The program **removes the teacher**, keeps a
**clean picture of the board**, detects when the board is **erased** (= a new page),
**reads the handwriting**, and **sends the text + the clean picture to the students**
(**email** with the picture + text, an HTML page, a text file and a PDF).

```
camera ─► 4 corners ─► straight board ─► who is in front?            ─► clean board memory
                                         (AI person mask + thin-ink rule)    (16x16 cells, stable cells only)
                                                                              │
          students ◄── email / html / pdf / txt ◄── text (CRAFT + TrOCR) ◄─┴─ erase detected → new page
```

## Files

| File | What it does |
|---|---|
| **`board_memory.py`** | **The program to run** (camera, window, keys) |
| `board_core.py` | The computer vision: ink, teacher removal, board memory, erase detection |
| `ocr_reader.py` | Text reading: CRAFT finds the lines, TrOCR reads them, dictionary picks real words |
| `send_notes.py` | Sends every page by **email** (picture + text), at the end the whole lecture as PDF; also `lecture_notes.txt` / `.html` |
| `google_ocr.py` | Optional cloud reader (Google Vision, needs an API key) |
| `evaluate.py` | Metrics: CER, WER, word accuracy, ink precision / recall / F1 |
| `accuracy_report.py` | **Text accuracy** on real pictures + how much each improvement helps |
| `benchmark.py` | **Teacher-removal and page accuracy** on a synthetic lecture with a known answer |
| `test_sentences.txt` | Sentences for the accuracy test (TEST_MODE) |
| `course_words.txt` | Course words and names the dictionary must know |
| `test_set/` | 3 real pages from our tests, with the real text (`.gt.txt`) |
| **`evaluation.ipynb`** | **The whole project in one notebook**: all the code of the `.py` files (explained cell by cell), every CV step on real pictures, all experiments, comparisons and confusion matrices, and the live program (`RUN_LIVE = True`) |
| `real_tests/` | 7 real pages (whiteboard + paper, 6 Dec): picture, real text (`.gt.txt`), what the system sent (`.read.txt`); `words/` = the handwritten words cut out of them (for `underline_test.py`) |
| `model_comparison.py` | **Compares 5 handwriting models** (TrOCR small / base / large, EasyOCR, Tesseract) on the same pictures (+ IAM dataset) |
| `underline_test.py` | **Compares 4 underline detectors** (Hough transform vs morphological opening, with / without my checks) |

## Install (once)

```bash
venv\Scripts\activate
pip install pyspellchecker          # the only new package; the rest is already installed
```
(Full list: `pip install -r requirements.txt`.)

## Email to the students (set up once, 3 minutes)

In `send_notes.py`: `EMAIL_TO` = the students' addresses (now `kenanbasketball@gmail.com`),
`EMAIL_FROM` = the Gmail address that sends. Gmail does **not** accept the normal password from a
program, so:
1. Google Account → Security → turn on **2-Step Verification**.
2. Google Account → Security → **App passwords** → create one ("Smart Board Notes").
3. Put the 16-letter code in a file `email_password.txt` next to the code (it is in `.gitignore`,
   so it is never uploaded with the code).
4. Test without the camera: `python send_notes.py` → a test email arrives (check spam too).

Every saved page is then emailed (clean picture inside the email + the text, ⭐ = important),
and at the end (`q`) one email with the whole lecture as a PDF. Many students → hidden copy (Bcc).

## Run

```bash
python board_memory.py
```
1. Click the **4 corners of the paper/board** on the left image (exactly on the corners).
2. Keep your hands away for 1 second. Write.
3. **Erase** (or cover the sheet with a blank sheet while your hand is in front) → the page is
   saved, read and sent automatically. Or press **`n`** to send a page now.
4. **`q`** at the end → last page + `lecture_notes.pdf`.

Keys: `t` read now · `n` new page · `m` detection view (red = person found by the AI,
orange = hand/arm/shadow found by the thin-ink rule) · `s` save images · `g` ground-truth picture ·
`r` reset corners · `q` quit.

**For the best accuracy:** the paper must fill at least **half of the camera picture**; write
**big and dark** (marker, letters ≥ 3 cm); no bright window behind the paper; corners exactly on
the paper. (Microsoft recommends about 1–2 mm of board per pixel for its whiteboard camera.)

## How it works (the computer vision)

1. **Perspective transform** – the 4 clicked corners are mapped to a straight 600-px-wide board.
2. **Who is in front of the board?** Two detectors together:
   - **AI person mask** (MediaPipe selfie segmenter) – finds the body.
   - **NEW: thin-ink rule** (`find_foreground`) – *ink is thin, people are thick*. Pixels that
     are clearly darker than the clean board, or a different color (skin, sleeve), are measured
     with a **distance transform** (distance to the nearest paper pixel = half the thickness).
     Pen and marker strokes are thin (< 20 px), hands, arms, erasers and shadows are thick.
     The AI model often **missed the hand and the pen**; this rule finds them without any training.
3. **Board memory** – the board is cut into 16 × 16 cells. A cell is copied into the memory only
   when nothing is in front of it **and** it has been still for 8 frames (cell "age").
   Every frame is **normalized** (divided by the local paper brightness), so cells taken at
   different moments fit together without seams.
4. **Erase detection** – a cell is "erased" when it loses 60% of its old ink right after the
   teacher was there. A new page is saved when ≥ 20% of the written cells (≥ 20 cells) are
   erased, the board really has less writing, the page is not empty, and it is **not the same
   writing as the last page** (no duplicate pages).
5. **Important text** – underlines are found with a morphological opening (long flat kernel).
6. **Reading** – CRAFT finds the words, words are grouped into lines (reading order), each word is
   turned into a clean **ink image** (any marker color → black, faint strokes → dark), TrOCR reads it
   with **beam search** (5 candidates), and a **dictionary** chooses the candidate with real words
   and fixes 1-letter typos (`christmass` → `christmas`). Names (capitalized) are never changed.
   **Slanted words** are straightened (perspective transform of their 4 corners) and joined into
   lines like a chain, so a line that goes up or down is still read in the right order.

## Accuracy: how we measure it

**Easiest way to see everything:** open `evaluation.ipynb` in VS Code → *Select Kernel* → `venv` →
**Run All**. It contains all the code and runs every experiment itself (the first run ≈ 30–40 min
because the TrOCR models and the IAM lines are downloaded once; after that 1–2 min). No terminal needed.

**Google Colab:** colab.research.google.com → File → *Upload notebook* → `evaluation.ipynb` →
Runtime → *Change runtime type* → **T4 GPU** → **Run all** → in the first cell click **Choose files**
→ `SmartBoardNotes_colab.zip` (the project data: pictures, results, the MediaPipe model). The
notebook unpacks it and installs what Colab is missing. If Colab asks to restart the session, do it
and press Run all again. The live camera program (§9) needs the laptop. Results on the real pages of 6 Dec
(black marker): **98.4% character accuracy, 92.9% word accuracy** (26/28 words; the 2 "errors" are
the writer's own misspelling "Suday" corrected to "Sunday"), important lines **4/4 found, 0 false**.

### 1. Teacher removal and page detection – `python benchmark.py` (≈ 5 min)

With a real camera we never know the "true" clean board, so `benchmark.py` creates a lecture
video with a **known answer**: a hand writes 3 lines (and rests on the board), erases everything,
writes 3 new lines (43 s, 645 frames, 2 pages expected). The AI person mask is simulated the way
it behaved in our tests: in the *paper* scenario it sees nothing (only a hand is visible),
in the *classroom* scenario it finds the body and the arm but misses the hand and the pen.

| scenario | method | ghost px (mean) ↓ | F1 page A | F1 page B | pages: correct / false / missed | ms / frame |
|---|---|---|---|---|---|---|
| paper | 1 median | 6,469 | 0.821 | 0.400 | 0 / 1 / 2 | 18 |
| paper | MOG2 (OpenCV) | 4,593 | 1.000 | 1.000 | 2 / 2 / 0 | 48 |
| paper | KNN (OpenCV) | 3,589 | 1.000 | 1.000 | 1 / 2 / 1 | 47 |
| paper | 2 mask | 16,656 | 1.000 | 1.000 | 1 / 0 / 1 | 53 |
| paper | 3 hybrid | 17,252 | 1.000 | 1.000 | 1 / 0 / 1 | 51 |
| paper | **4 final** | **391** | **1.000** | **1.000** | **2 / 0 / 0** | 57 |
| classroom | 1 median | 30,707 | 0.458 | 0.258 | 0 / 1 / 2 | 16 |
| classroom | MOG2 (OpenCV) | 445 | 1.000 | 1.000 | 2 / 0 / 0 | 46 |
| classroom | KNN (OpenCV) | 378 | 1.000 | 1.000 | 2 / 0 / 0 | 46 |
| classroom | 2 mask | 3,430 | 1.000 | 1.000 | 1 / 1 / 1 | 44 |
| classroom | 3 hybrid | 1,315 | 1.000 | 1.000 | 2 / 0 / 0 | 46 |
| classroom | **4 final** | **387** | **1.000** | **1.000** | **2 / 0 / 0** | 53 |

*ghost px* = "ink" in the memory that is not on the real board (frozen hand, pen, shadow), mean over
the video · *F1* = remembered ink vs. true ink when the page is complete (1.0 = perfect) ·
*pages* = correct / false / missed pages (2 expected).
*MOG2 / KNN* = OpenCV's classic background subtraction (Gaussian mixture / k-nearest neighbours),
used in the same cell memory instead of my thin-ink rule (history tuned: 150 frames, `python benchmark.py tune`).

**Result:** the thin-ink rule removes **~98% of the ghost pixels** left by the hybrid method
(paper scenario) and is the only method that finds **both pages with no false page in both scenarios**.
The classic MOG2 / KNN are as good in the classroom (the teacher keeps moving), but when the hand
**rests still** on the paper they slowly learn it as background: ~10× more ghost pixels and 2 false pages.

![benchmark](report_images/benchmark_example.png)

**Is it luck? The same test on 5 lectures** (`python benchmark.py lectures`: 4 more lectures with
other words, colours, line positions and noise; 10 pages and 5 erases + 45 other events per scene):

| scene | method | ghost px (mean of 5) | pages correct / false / missed (of 10) | erase events correct (of 50) |
|---|---|---|---|---|
| paper | MOG2 | 5,284 | 10 / 9 / 0 | 41 |
| paper | KNN | 4,004 | 6 / 8 / 4 | 38 |
| paper | hybrid | 17,249 | 5 / 0 / 5 | 45 |
| paper | **final** | **371** | **10 / 0 / 0** | **50** |
| classroom | MOG2 | 431 | 10 / 0 / 0 | 50 |
| classroom | KNN | 355 | 10 / 0 / 0 | 50 |
| classroom | hybrid | 1,241 | 10 / 0 / 0 | 50 |
| classroom | **final** | 375 | **10 / 0 / 0** | **50** |

**Confusion matrix 1: teacher removal (per 16 × 16 cell, per frame).** Truth: is the teacher
(body, hand, pen, eraser) in the cell? Prediction: did the method *protect* the cell (not copy it
into the clean board)? **FN = a teacher cell copied into the board** – this is what creates ghosts,
so **recall** is the number that matters. FP = an empty cell that waits a bit longer (harmless).

| scenario | method | TP | **FN (ghost risk)** | FP | TN | **recall** | precision |
|---|---|---|---|---|---|---|---|
| paper | MOG2 | 87,607 | 5,996 | 94,682 | 986,371 | 93.59% | 48.1% |
| paper | KNN | 88,846 | 4,757 | 103,728 | 977,325 | 94.92% | 46.1% |
| paper | 3 hybrid | 63,559 | 30,044 | 66,232 | 1,014,821 | 67.90% | 49.0% |
| paper | **4 final** | 93,585 | **18** | 88,409 | 992,644 | **99.98%** | 51.4% |
| classroom | MOG2 | 275,926 | 138 | 98,867 | 799,725 | 99.95% | 73.6% |
| classroom | KNN | 276,063 | 1 | 110,638 | 787,954 | 100.00% | 71.4% |
| classroom | 3 hybrid | 274,746 | 1,318 | 89,608 | 808,984 | 99.52% | 75.4% |
| classroom | **4 final** | 276,064 | **0** | 103,357 | 795,235 | **100.00%** | 72.8% |

**Confusion matrix 2: erase detection (per event).** The video has 10 events: 1 real erase and 9
others (6 lines written with the hand resting on the board, the start and 2 pauses).

| scenario | method | TP | FN | FP | TN | accuracy |
|---|---|---|---|---|---|---|
| paper | MOG2 | 1 | 0 | 2 | 7 | 80% (2 false pages) |
| paper | KNN | 0 | 1 | 2 | 7 | 70% |
| paper | 2 mask / 3 hybrid | 0 | 1 | 0 | 9 | 90% (the erase is missed) |
| paper | **4 final** | **1** | **0** | **0** | **9** | **100%** |
| classroom | 2 mask | 1 | 0 | 0 | 9 | 100% on time – but the saved page still had the teacher in it (1 false page) |
| classroom | 3 hybrid | 1 | 0 | 0 | 9 | 100% |
| classroom | **4 final** | **1** | **0** | **0** | **9** | **100%** |

This matrix measures *when* a page is saved; whether the saved page is clean is the "pages correct / false" column above.

Pictures: `report_images/confusion_cells_*.png`, `report_images/confusion_erase_*.png`, and all matrices in `evaluation.ipynb`.

### 2. Text recognition – `python accuracy_report.py`

Metrics (the same as in the TrOCR paper): **CER** = character error rate, **WER** = word error rate
(edit distance / length of the real text), **word accuracy** = words read exactly right.

The report reads the same pictures with 4 settings (an ablation study), so you can see what each
improvement gives:

| setting | what |
|---|---|
| A | TrOCR alone (old version: color crop, greedy) |
| B | + beam search |
| C | + ink image |
| D | + dictionary = **final** |

**Make a test set (10 minutes):**
1. In `board_memory.py` set `TEST_MODE = True`. The screen shows the sentence to write
   (from `test_sentences.txt`).
2. Write it on a fresh sheet, take your hand away, press **`n`**. Cover with a new sheet, next sentence…
3. The real text is saved automatically next to every page (`pages/page_N_color.gt.txt`).
   Sentences marked `* ` in `test_sentences.txt` must be **underlined** (the screen says
   "UNDERLINE IT"): the report then also measures the **important-text detection**
   (confusion matrix `report_images/confusion_important.png`).
4. `python accuracy_report.py` → `accuracy_report.md` (table) and `accuracy_details.csv` (every page).

Already-saved pages: `python accuracy_report.py --prepare pages`, type the real text in each
`.gt.txt`, then run the report. `test_set/` already contains 3 real pages from our tests.

Reference: TrOCR (base, handwritten) reaches **3.4% CER** on the IAM dataset (clean scanned
paper). Webcam pictures of a board are much harder (blur, low resolution, light), so a higher
CER is expected; our early tests without the improvements were 23–30% CER
("FALSE IS not Good" → "false I S not gooism").

**Confusion matrix of the letters.** Reading text is not a yes/no decision, so the confusion
matrix is made per letter: every real letter is aligned with the letter the model read
(Levenshtein alignment). The diagonal = correct letters; off the diagonal = which letter was
confused with which (e.g. I ↔ 1, S ↔ 5); '-' = a missing or extra letter. `accuracy_report.py`
draws it automatically: `report_images/confusion_letters.png` + `confusion_letters.csv`.

**First real camera results (27 Nov, final system, small sample – 25 words):**

| condition | pages | words correct | character accuracy |
|---|---|---|---|
| black marker, flat paper, corners on the paper | 2 | **17 / 17 (100%)** | **100%** |
| + one folded sheet with 2 corners on the table | 3 | 19 / 25 (76%) | 86.7% |
| pencil / thin pen (before the slant fix) | 2 | 5 / 12 (42%) | 25.8% |

The conditions matter more than the model. The full test (10 sentences, `TEST_MODE`) gives the
final numbers. Letter confusion matrix of these tests: `report_images/confusion_letters_real_tests.png`.

### 3. Comparison with other methods (to show the choices are measured, not guessed)

| part | methods compared | script | result |
|---|---|---|---|
| Teacher removal | median, **MOG2**, **KNN** (OpenCV), AI mask, hybrid, final | `benchmark.py` | final: best in both scenes (tables above) |
| Handwriting reading | **TrOCR-small / base / large**, **EasyOCR (CRNN)**, **Tesseract 5** – same boxes, same ink image, same dictionary | `model_comparison.py` | real pages: EasyOCR 78.7%, Tesseract 66.4% character accuracy (TrOCR-base: 98.4% in the live run); the 3 TrOCR sizes + IAM: run the script on the laptop |
| Important lines | **Hough transform** vs **morphological opening**, each with / without my checks | `underline_test.py` | real 13 lines: final 100%; 654 synthetic lines with traps: no checks 53–62%, Hough + checks 80.1%, final 82.3% |

```bash
python model_comparison.py --iam 300     # downloads TrOCR-small/large (once) + 300 IAM test lines (~2,700 words)
pip install pytesseract datasets         # optional: Tesseract (+ Windows installer, UB Mannheim) and IAM
python underline_test.py                 # ~1 min
python benchmark.py                      # ~10 min (6 methods x 2 scenes);  python benchmark.py tune / lectures
```
The synthetic underline pages are made of **real handwritten words cut from my test pages**
(`real_tests/words/`) with random underlines and traps (ruled paper, shadow lines, the paper edge,
dashes inside the text). Still hard for every method: dashes in the text, double and tilted underlines.

### 4. Page detection in a real lecture

Every decision is written to `session_log.csv`. Count the real erasures you made:
**precision** = correct pages / saved pages, **recall** = correct pages / real erasures.

### 5. Ink accuracy on a recorded video (optional)

Record a video, set `VIDEO_SOURCE = "lecture.mp4"`, `REUSE_CORNERS = True`, `GT_TIME = <a second
when nobody is in front>`. The memory is saved at `SNAPSHOT_TIMES`; compare:
`python evaluate.py ink memory_final_30s.png gt_board.png`.

## Project requirements – checklist

| requirement | where | status |
|---|---|---|
| Video input (webcam or recorded video) | `board_memory.py` (`VIDEO_SOURCE`) | ✅ |
| Find and straighten the board | 4 corners → perspective transform | ✅ (corners clicked by hand) |
| Remove the teacher (better than the temporal median) | `board_core.py`: AI mask + cell age + thin-ink rule | ✅ measured: recall 99.98–100% |
| Clean board picture | normalization, no seams | ✅ |
| Detect erasing → new page | `PageDetector` (4 sanity checks) | ✅ measured: 10/10 events correct |
| Recognize the handwriting | CRAFT + TrOCR + ink image + beam search + dictionary | ✅ 100% words with a marker, low with pencil |
| Mark important (underlined) text | morphological opening | ✅ |
| Send text + picture to the students | `send_notes.py`: email per page + PDF at the end, html, txt | ✅ (needs a Gmail app password once) |
| Own contribution | hybrid cells + age, thin-ink rule, slant straightening, ink image, page checks | ✅ |
| Accuracy + confusion matrix | `benchmark.py`, `accuracy_report.py`, `evaluate.py`, `evaluation.ipynb` | ✅ |
| Comparison with other methods / models | `benchmark.py` (MOG2, KNN), `model_comparison.py` (5 OCR models), `underline_test.py` (Hough) | ✅ |
| Understand / explain / modify the code, AI disclosure | comments in every file, this README | ✅ |

## Similar products (and what we do the same way)

| | Kaptivo | Logitech Scribe | Microsoft Teams content camera | **Smart Board Notes** |
|---|---|---|---|---|
| Removes the person | yes (hands, people) | yes (presenter made transparent) | yes (presenter translucent) | yes (AI mask + thin-ink rule) |
| Straightens the board | yes | yes | yes | yes (4 corners) |
| Enhances ink / colors | yes | yes | yes | yes (normalization) |
| Content appears after the hand stops | yes ("few seconds") | – | – | yes (cell age) |
| Snapshots / pages | yes | yes | – | yes, automatic on erase |
| **Reads the handwriting (text)** | no | no | no | **yes (TrOCR)** |
| **Marks important (underlined) text** | no | no | no | **yes** |
| Price | ~ $400 | ~ $1,200 | Teams Rooms + certified camera | a webcam |

The commercial products share the **clean picture**; our project also turns the board into
**text** students can search, copy and read on the phone.

## Limitations / future work
- Handwriting recognition is the weakest part on a low-resolution webcam (fine-tuning TrOCR on
  whiteboard images would help most).
- Very thick drawings (> 20 px) are treated like a hand until they stay still ~10 s.
- One fixed camera; the corners are clicked by hand (automatic board detection is possible).
  If the camera is moved during a lecture, press `r` and click the corners again.

## References
- L. He, Z. Zhang, *Real-time whiteboard capture and processing using a video camera for
  teleconferencing*, Microsoft Research, MSR-TR-2004-91 (cells, stability, whiteboard color).
- M. Li et al., *TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models*,
  AAAI 2023, arXiv:2109.10282.
- Y. Baek et al., *Character Region Awareness for Text Detection (CRAFT)*, CVPR 2019.
- MediaPipe Image Segmenter (selfie segmentation), Google.
- Z. Zivkovic, *Improved adaptive Gaussian mixture model for background subtraction*, ICPR 2004 (MOG2);
  Z. Zivkovic, F. van der Heijden, Pattern Recognition Letters 2006 (KNN).
- B. Shi, X. Bai, C. Yao, *CRNN*, TPAMI 2017 (EasyOCR's reader) · R. Smith, *An overview of the
  Tesseract OCR engine*, ICDAR 2007 · U.-V. Marti, H. Bunke, *The IAM-database*, IJDAR 2002.
- Kaptivo: https://techcrunch.com/2018/05/07/kaptivo-looks-to-digitally-transform-the-lowly-whiteboard/
- Logitech Scribe: https://www.logitech.com/en-us/products/video-conferencing/room-solutions/scribe.html
- Microsoft Teams Rooms content camera: https://learn.microsoft.com/microsoftteams/rooms/content-camera

## AI use (UVT rules)
Parts of this code were written with the help of an AI assistant (Claude, Anthropic). I tested,
understood and modified the code, ran all experiments, and I can explain every part.
