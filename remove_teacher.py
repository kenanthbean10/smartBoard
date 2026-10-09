# remove_teacher.py
# Step 3 of Smart Board Notes: remove the teacher (moving person)
# from the board using the MEDIAN of many frames over time.

import cv2
import numpy as np
from collections import deque   # a list with a maximum length (old items drop out)


def order_points(pts):
    """Sort 4 points into: top-left, top-right, bottom-right, bottom-left."""
    pts = np.float32(pts)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)],
                       pts[np.argmax(s)], pts[np.argmax(d)]])


# ---------- Settings (good to change in experiments) ----------
SAMPLE_EVERY = 15   # keep 1 frame out of every 15 (~2 per second)
MEMORY_SIZE = 30    # how many images the median uses (~15 seconds)

# ---------- Camera ----------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    print("Error: cannot open the camera")
    exit()

# ---------- Mouse clicks for the 4 corners ----------
points = []
def on_mouse_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        print(f"Corner {len(points)}: ({x}, {y})")

cv2.namedWindow("Live Camera")
cv2.setMouseCallback("Live Camera", on_mouse_click)
print("Click the 4 corners of the paper. Keys: r = reset, s = save, q = quit")

M = None
out_w, out_h = 0, 0
memory = deque(maxlen=MEMORY_SIZE)   # the last 30 straight boards
clean_board = None
frame_count = 0
save_count = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_count += 1

    # Draw the clicked corners on a copy
    display = frame.copy()
    for p in points:
        cv2.circle(display, p, 8, (0, 0, 255), -1)

    # Calculate the transform once (same as step 2)
    if len(points) == 4 and M is None:
        tl, tr, br, bl = src = order_points(points)
        out_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
        out_h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
        dst = np.float32([[0, 0], [out_w - 1, 0],
                          [out_w - 1, out_h - 1], [0, out_h - 1]])
        M = cv2.getPerspectiveTransform(src, dst)

    if M is not None:
        # Step 1: straighten this frame
        board = cv2.warpPerspective(frame, M, (out_w, out_h))
        cv2.imshow("Straight Board", board)

        # Step 2: every 15th frame, add the board to the memory
        if frame_count % SAMPLE_EVERY == 0:
            memory.append(board)

            # Step 3: median of each pixel over all images in memory
            # np.stack: 30 images of shape (h, w, 3) -> one array (30, h, w, 3)
            # axis=0: take the median along the "time" direction
            stack = np.stack(memory)
            clean_board = np.median(stack, axis=0).astype(np.uint8)

        if clean_board is not None:
            cv2.imshow("Clean Board", clean_board)

    cv2.imshow("Live Camera", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('r'):
        cv2.destroyAllWindows()
        cv2.namedWindow("Live Camera")
        cv2.setMouseCallback("Live Camera", on_mouse_click)
        points.clear()
        memory.clear()
        M, clean_board = None, None
        print("Reset. Click the 4 corners again.")
    if key == ord('s') and clean_board is not None:
        cv2.imwrite(f"clean_{save_count}.jpg", clean_board)
        print(f"Saved clean_{save_count}.jpg")
        save_count += 1

cap.release()
cv2.destroyAllWindows()