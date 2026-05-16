import cv2

# Open the default webcam (0 = first camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam.")
else:
    print("Press 'q' to quit.")

# Keep showing webcam feed until 'q' is pressed
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    cv2.imshow("Lip Reader - Camera Feed", frame)

    # Press q to quit the window
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release and close window
cap.release()
cv2.destroyAllWindows()
