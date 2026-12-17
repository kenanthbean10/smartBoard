# Text accuracy report (Smart Board Notes)

Date: 2026-12-06 18:54 | pictures: 5 | characters: 76 | words: 12 | not case-sensitive

**Character accuracy** = 100 - CER. **Word accuracy** = words read exactly right / all words. CER = character error rate, WER = word error rate (edit distance / length of the real text, the metric used in the TrOCR paper).

| setting | character accuracy % | word accuracy % | CER % | WER % | seconds / page |
|---|---|---|---|---|---|
| A  TrOCR alone (old) | 0.0 | 0.0 | 148.7 | 216.7 | 3.0 |
| B  + beam search | 0.0 | 0.0 | 148.7 | 216.7 | 9.4 |
| C  + ink image | 0.0 | 0.0 | 164.5 | 291.7 | 10.7 |
| D  + dictionary (final) | 0.0 | 0.0 | 165.8 | 291.7 | 11.5 |

## Confusion matrix of the letters (D  + dictionary (final))

Text recognition is not a yes/no classification, so the confusion matrix is made per letter: every real letter is aligned with the letter the model read (Levenshtein alignment). '-' = a missing or extra letter, '_' = a space.

![letters](report_images/confusion_letters.png)

| real | read as | times |
|---|---|---|
| - | _ | 18 |
| - | r | 6 |
| - | a | 6 |
| - | t | 5 |
| - | s | 5 |
| - | o | 5 |
| - | i | 5 |
| - | y | 4 |
| - | n | 3 |
| - | h | 3 |
| - | g | 3 |
| - | d | 3 |
| r | - | 2 |
| o | - | 2 |
| l | _ | 2 |

## Every picture

| setting | picture | real text | read | CER % | WER % |
|---|---|---|---|---|---|
| A  TrOCR alone (old) | page_1_color.png | Hello class | humanism going / for youn / heat and lots | 290.9 | 350.0 |
| A  TrOCR alone (old) | page_2_color.png | Computer Vision | vote / he | 73.3 | 100.0 |
| A  TrOCR alone (old) | page_3_color.png | Edge detection | chapter 2 / that is mystory / and that is | 214.3 | 400.0 |
| A  TrOCR alone (old) | page_4_color.png | Hough transform | that is / am | 73.3 | 150.0 |
| A  TrOCR alone (old) | page_5_color.png | Today we learn OpenCV | itis reutting / good for / people tosya | 138.1 | 150.0 |
| B  + beam search | page_1_color.png | Hello class | humanism going / for youn / heat and lots | 290.9 | 350.0 |
| B  + beam search | page_2_color.png | Computer Vision | vote / he | 73.3 | 100.0 |
| B  + beam search | page_3_color.png | Edge detection | chapter 2 / that is mystory / and that is | 214.3 | 400.0 |
| B  + beam search | page_4_color.png | Hough transform | that is / am | 73.3 | 150.0 |
| B  + beam search | page_5_color.png | Today we learn OpenCV | itis reugling / good for / people tosya | 138.1 | 150.0 |
| C  + ink image | page_1_color.png | Hello class | hi man is Gary / for . your . Young / heat and lots | 381.8 | 600.0 |
| C  + ink image | page_2_color.png | Computer Vision | vity a / he | 86.7 | 150.0 |
| C  + ink image | page_3_color.png | Edge detection | chapter 2 / That is my story / and that is | 221.4 | 450.0 |
| C  + ink image | page_4_color.png | Hough transform | That is / om | 66.7 | 150.0 |
| C  + ink image | page_5_color.png | Today we learn OpenCV | it is reutter / good for / people to spa | 138.1 | 200.0 |
| D  + dictionary (final) | page_1_color.png | Hello class | hi man is Gary / for . your . Young / heat and lots | 381.8 | 600.0 |
| D  + dictionary (final) | page_2_color.png | Computer Vision | v.OY a / he | 93.3 | 150.0 |
| D  + dictionary (final) | page_3_color.png | Edge detection | chapter 2 / That is my story / and that is | 221.4 | 450.0 |
| D  + dictionary (final) | page_4_color.png | Hough transform | That is / om | 66.7 | 150.0 |
| D  + dictionary (final) | page_5_color.png | Today we learn OpenCV | it is reuther / good for / people to spa | 138.1 | 200.0 |
