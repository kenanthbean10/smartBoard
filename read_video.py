# read_video.py
# Step 1 of Smart Board Notes: read live video from the webcam,
# show it, and save a frame when the user presses 's'.

import cv2   # OpenCV: the computer vision library

# ---------- Part 1: open the camera ----------

# 0 = the first camera on the laptop.
# CAP_DSHOW = use Windows' DirectShow system (faster and more reliable on Windows).
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
# Ask the camera for 1280 x 720 (HD) instead of the default 640 x 480
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Stop the program if the camera cannot be opened
if not cap.isOpened():
    print("Error: cannot open the camera")
    exit()

print("Camera opened. Press 's' to save a frame, 'q' to quit.")

# ---------- Part 2: the video loop ----------

shape_printed = False   # flag: have we printed the frame shape yet?
save_count = 0
while True:
    # Take one frame from the camera.
    # ok = True if it worked, frame = the image (a grid of numbers)
    ok, frame = cap.read()

    if not ok:
        print("No frame received")
        break

    # Print the frame shape only the first time
    # shape = (height, width, channels); channels = Blue, Green, Red
    if not shape_printed:
        print("Frame shape:", frame.shape)
        shape_printed = True

    # Show the frame in a window
    cv2.imshow("Live Camera", frame)

    # Wait 1 ms for a key press. Call waitKey only ONCE per loop,
    # because each call "takes" the key press.
    pressed_key = cv2.waitKey(1) & 0xFF

    # Press 'q' to quit
    if pressed_key == ord('q'):
        break

    # Press 's' or 'S' to save the current frame as an image file
    if pressed_key == ord('s') or pressed_key == ord('S'):
        cv2.imwrite("captured_frame.jpg", frame)
        print("Frame saved as 'captured_frame.jpg'")
        save_count += 1

# ---------- Part 3: clean up ----------

cap.release()             # turn off the camera so other apps can use it
cv2.destroyAllWindows()   # close the video window