# check_colors.py
# DIAGNOSTIC TOOL: measure how "inky" each pixel looks to find_ink().
# Click on a colored word, then on empty paper, and compare the numbers.
# Why: before changing settings, we need EVIDENCE of what the camera really sees.

import cv2
import numpy as np

DISPLAY_SCALE = 0.6       # windows shown at 60% size (same as board_memory.py)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    print("Error: cannot open the camera")
    exit()

frame = None              # the latest frame (the click function reads it)


def ink_parts(img):
    """The same math as find_ink(): darkness, saturation, and their SUM.
    We ADD the two kinds of evidence: paper may be a bit dark (bad light)
    but is never colorful; colored ink is a bit dark AND colorful."""
    darkness = 255 - img.min(axis=2).astype(np.int16)        # int16: room for numbers > 255
    saturation = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.int16)
    score = np.clip(darkness + saturation, 0, 255)           # add the evidence, cap at 255
    return darkness.astype(np.uint8), saturation.astype(np.uint8), score.astype(np.uint8)


def on_click(event, x, y, flags, param):
    """When you click, print the numbers of that pixel."""
    if event == cv2.EVENT_LBUTTONDOWN and frame is not None:
        rx, ry = int(x / DISPLAY_SCALE), int(y / DISPLAY_SCALE)   # back to full size
        b, g, r = frame[ry, rx]                       # the pixel's color (BGR order!)
        darkness, saturation, score = ink_parts(frame)
        print(f"pixel ({rx},{ry})  B={b} G={g} R={r}  |  "
              f"darkness={darkness[ry, rx]}  saturation={saturation[ry, rx]}  "
              f"INK SCORE={score[ry, rx]}")


cv2.namedWindow("Camera (click here)")
cv2.setMouseCallback("Camera (click here)", on_click)
print("Click on: 1) a colored word  2) empty paper next to it. Press q to quit.")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Error: no frame from the camera")
        break

    darkness, saturation, score = ink_parts(frame)
    # Show 3 gray images side by side: bright = "inky" in that measure
    parts = np.hstack([darkness, saturation, score])
    cv2.putText(parts, "darkness", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 3)
    cv2.putText(parts, "saturation", (1300, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 3)
    cv2.putText(parts, "ink score (sum)", (2580, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 3)

    cv2.imshow("Camera (click here)",
               cv2.resize(frame, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE))
    cv2.imshow("Ink measures (bright = inky)",
               cv2.resize(parts, None, fx=DISPLAY_SCALE / 2, fy=DISPLAY_SCALE / 2))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
