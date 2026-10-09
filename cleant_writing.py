# clean_writing.py
# Step 4 of Smart Board Notes: turn the board image into
# black writing on a white background, using adaptive threshold.

import cv2

IMAGE_FILE = "clean_0.jpg"          # one of your saved images

# ---------- Piece 1: load the image ----------
image = cv2.imread(IMAGE_FILE)      # file → array of shape (height, width, 3)
if image is None:                   # imread does NOT crash on a wrong name,
    print("Error: cannot find", IMAGE_FILE)   # it returns None, so we check
    exit()
print("Loaded image, shape:", image.shape)

# ---------- Piece 2: make small images bigger ----------
if image.shape[1] < 600:                 # shape[1] = width
    scale = 600 / image.shape[1]         # e.g. 600 / 120 = 5
    image = cv2.resize(image, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_CUBIC)   # smooth enlarging
print("After resize, shape:", image.shape)

# ---------- Piece 3: grayscale + blur ----------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)   # (h, w, 3) → (h, w)
print("Gray shape:", gray.shape)

blurred = cv2.GaussianBlur(gray, (5, 5), 0)      # each pixel = weighted average
                                                 # of its 5×5 neighbors

# ---------- Piece 4: adaptive threshold ----------
cleaned = cv2.adaptiveThreshold(
    blurred,                       # input: grayscale image
    255,                           # value for "white"
    cv2.ADAPTIVE_THRESH_MEAN_C,    # T = plain average of neighbors − C
    cv2.THRESH_BINARY,             # pixel > T → white, else → black
    201,                            # blockSize: 31×31 neighborhood (must be odd)
    10)                            # C: safety margin

# ---------- Show the result ----------
print("Done. Press any key in an image window to close.")
cv2.imshow("Original", image)
cv2.imshow("Cleaned", cleaned)
cv2.waitKey(0)                     # 0 = wait until any key is pressed
cv2.destroyAllWindows()