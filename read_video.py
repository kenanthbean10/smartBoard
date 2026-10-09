import cv2

# Open the webcam (CAP_DSHOW = faster, more reliable on Windows)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: cannot open the camera")
    exit()

print("Camera opened. Press 'q' in the video window to quit.")

while True:
    ok, frame = cap.read()
    if not ok:
        print("No frame received")
        break

    cv2.imshow("Live Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()