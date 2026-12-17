# Demo test cases – Smart Board Notes

Setup: blank white sheets taped on a wall/door, black marker, letters ~4 cm, margin around the text,
paper fills half of the camera picture, light from behind the camera. `TEST_MODE = True`:
the red line in the window shows what to write (from `test_sentences.txt`).

| # | Write (red line) | Action | Feature shown | Expected result |
|---|---|---|---|---|
| 0 | – | Tape the paper a bit tilted, click its 4 corners | Perspective transform | Clean board is straight |
| 1 | Hello class / welcome to the lecture | While writing press `m`, then `m` again; hand away, `n` | Teacher removal + reading + email | Hand is orange; clean board has no hand; text read; email with picture |
| 2 | Exam on Monday (**underline it**) | Hand away, `n` | Important text | `* Exam on Monday` in red; ⭐ + yellow line in the email |
| 3 | Edge detection / finds the borders | Do NOT press `n`: hand in front, tape a blank sheet on top, hand away, wait 5 s | Automatic erase detection | `Erase detected … Page 3 saved (erase detected)` |
| 4 | Homework is due Friday (**underline it**) | Same as 3 (cover the sheet) | Erase + important | Page 4 saved automatically with ⭐ |
| 5 | Machine learning / needs good data | Rest your hand still on the paper 5 s, then hand away, `n`; then cover with a blank sheet | Resting hand is not copied; no duplicate pages | No hand in the clean board; after covering: `Ignored: same writing as the last page` |
| 6 | Thank you / see you next week | Move your arm across the paper without erasing; then `q` | Not every change is an erase; end of lecture | `Ignored: not a real erase …`; last page + PDF email |

After the run:
1. `python accuracy_report.py pages` → character/word accuracy, letter confusion matrix,
   important-lines confusion matrix.
2. `python benchmark.py` (no camera) → teacher-removal and erase-detection confusion matrices.

Honest limits to show (optional): a sentence in pencil (much lower accuracy) and a formula like
`X = m + g` (the symbols = and + are read as - and .; the picture still shows the formula).
