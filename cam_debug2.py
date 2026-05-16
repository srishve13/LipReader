import cv2

print("Testing camera again…")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Camera not opened")
else:
    print("✅ Camera opened successfully (press q to quit)")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Camera Debug", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
