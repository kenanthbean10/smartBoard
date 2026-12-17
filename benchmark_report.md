# Benchmark: board memory and page detection (synthetic lecture)

645 frames at 15 fps (43 s): a hand writes 3 lines, rests, erases everything, writes 3 new lines. 2 pages expected.

* **F1** = how well the remembered ink matches the true ink (1.0 = perfect), measured when the page is complete.
* **ghost px** = 'ink' in the memory that is not on the real board (hand / pen / shadow left behind), mean over the video.
* **residue** = % of the board covered by dark leftovers.
* **pages** = saved pages (correct / false / missed).

| scenario | method | F1 page A | F1 page B | ghost px (mean) | ghost px (max) | residue % | pages | correct | false | missed | ms/frame |
|---|---|---|---|---|---|---|---|---|---|---|---|
| paper | median | 0.821 | 0.400 | 6469 | 35652 | 0.63 | 1 | 0 | 1 | 2 | 18 |
| paper | mog2 | 1.000 | 1.000 | 4593 | 24811 | 0.58 | 4 | 2 | 2 | 0 | 48 |
| paper | knn | 1.000 | 1.000 | 3589 | 18750 | 0.49 | 3 | 1 | 2 | 1 | 47 |
| paper | mask | 1.000 | 1.000 | 16656 | 27453 | 1.98 | 1 | 1 | 0 | 1 | 50 |
| paper | hybrid | 1.000 | 1.000 | 17252 | 40412 | 2.51 | 1 | 1 | 0 | 1 | 48 |
| paper | final | 1.000 | 1.000 | 391 | 5438 | 0.06 | 2 | 2 | 0 | 0 | 57 |
| classroom | median | 0.458 | 0.258 | 30707 | 56222 | 5.44 | 1 | 0 | 1 | 2 | 17 |
| classroom | mog2 | 1.000 | 1.000 | 445 | 5836 | 0.07 | 2 | 2 | 0 | 0 | 46 |
| classroom | knn | 1.000 | 1.000 | 378 | 5838 | 0.06 | 2 | 2 | 0 | 0 | 46 |
| classroom | mask | 1.000 | 1.000 | 3430 | 10882 | 0.44 | 2 | 1 | 1 | 1 | 48 |
| classroom | hybrid | 1.000 | 1.000 | 1315 | 5682 | 0.11 | 2 | 2 | 0 | 0 | 46 |
| classroom | final | 1.000 | 1.000 | 387 | 5515 | 0.06 | 2 | 2 | 0 | 0 | 57 |

Methods: median = Method 1 (temporal median), mog2 / knn = OpenCV background subtraction (Gaussian mixture / K-nearest neighbours) + cell age, mask = Method 2 (AI person mask), hybrid = Method 3 (mask + cell age), final = Method 4 (hybrid + thin-ink rule).

![example](report_images/benchmark_example.png)

## Confusion matrices

**1. Teacher removal, per cell and per frame.** Truth: is the teacher (body, hand, pen, eraser) in this 16x16 cell? Prediction: did the method PROTECT the cell (not copy it into the clean board)? FN = a teacher cell copied into the board (this is what makes ghosts). FP = an empty cell waiting a bit longer (harmless).

| scenario | method | TP | FN (ghost risk) | FP | TN | recall | precision | accuracy |
|---|---|---|---|---|---|---|---|---|
| paper | mog2 | 87,607 | 5,996 | 94,682 | 986,371 | 93.59% | 48.1% | 91.4% |
| paper | knn | 88,846 | 4,757 | 103,728 | 977,325 | 94.92% | 46.1% | 90.8% |
| paper | mask | 0 | 93,603 | 0 | 1,081,053 | 0.00% | 0.0% | 92.0% |
| paper | hybrid | 63,559 | 30,044 | 66,232 | 1,014,821 | 67.90% | 49.0% | 91.8% |
| paper | final | 93,585 | 18 | 88,409 | 992,644 | 99.98% | 51.4% | 92.5% |
| classroom | mog2 | 275,926 | 138 | 98,867 | 799,725 | 99.95% | 73.6% | 91.6% |
| classroom | knn | 276,063 | 1 | 110,638 | 787,954 | 100.00% | 71.4% | 90.6% |
| classroom | mask | 270,215 | 5,849 | 10,990 | 887,602 | 97.88% | 96.1% | 98.6% |
| classroom | hybrid | 274,746 | 1,318 | 89,608 | 808,984 | 99.52% | 75.4% | 92.3% |
| classroom | final | 276,064 | 0 | 103,357 | 795,235 | 100.00% | 72.8% | 91.2% |

**2. Erase detection, per event.** The video has 10 events: 1 real erase and 9 others (6 lines written with the hand resting on the board, start and pauses). Truth: was the event a real erase? Prediction: did the program save a new page during it?

| scenario | method | TP | FN | FP | TN | precision | recall |
|---|---|---|---|---|---|---|---|
| paper | mog2 | 1 | 0 | 2 | 7 | 33% | 100% |
| paper | knn | 0 | 1 | 2 | 7 | 0% | 0% |
| paper | mask | 0 | 1 | 0 | 9 | 0% | 0% |
| paper | hybrid | 0 | 1 | 0 | 9 | 0% | 0% |
| paper | final | 1 | 0 | 0 | 9 | 100% | 100% |
| classroom | mog2 | 1 | 0 | 0 | 9 | 100% | 100% |
| classroom | knn | 1 | 0 | 0 | 9 | 100% | 100% |
| classroom | mask | 1 | 0 | 0 | 9 | 100% | 100% |
| classroom | hybrid | 1 | 0 | 0 | 9 | 100% | 100% |
| classroom | final | 1 | 0 | 0 | 9 | 100% | 100% |

![cells](report_images/confusion_cells_paper_final.png)
