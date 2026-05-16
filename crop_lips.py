import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")

while True:
    success, frame = cap.read()
    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Mouth landmark indexes (roughly around lips)
            lip_indices = [61, 291, 0, 17, 78, 308, 14, 13, 82, 312]

            h, w, _ = frame.shape
            x_coords = [int(face_landmarks.landmark[i].x * w) for i in lip_indices]
            y_coords = [int(face_landmarks.landmark[i].y * h) for i in lip_indices]

            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)

            # Add small padding around lips
            pad = 10
            x_min = max(x_min - pad, 0)
            y_min = max(y_min - pad, 0)
            x_max = min(x_max + pad, w)
            y_max = min(y_max + pad, h)

            # Crop lips region
            lips = frame[y_min:y_max, x_min:x_max]

            # Show full frame and lips crop
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 1)
            cv2.imshow("Full Frame", frame)
            if lips.size > 0:
                cv2.imshow("Lips Only", lips)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
