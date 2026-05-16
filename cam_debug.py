import cv2

print("Opening camera…")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # force DirectShow backend

if not cap.isOpened():
    print("❌ Camera not opened. Try a different index.")
else:
    print("✅ Camera opened successfully. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ No frame captured.")
        break

    cv2.imshow("Camera Debug", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
