import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

# ----------------- SETTINGS -----------------
MODEL_PATH = "lip_model_12class.h5"

WORDS = []
IMG_SIZE = 64
# ---------------------------------------------

print("Loading model...")
model = load_model(MODEL_PATH)
print("Model loaded successfully.")

# MediaPipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# Webcam
cap = cv2.VideoCapture(0)

print("Starting real-time prediction. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    prediction_text = "..."

    if results.multi_face_landmarks:
        face = results.multi_face_landmarks[0]

        # Lip landmark indices
        lip_idx = [61, 291, 0, 17, 78, 308, 14, 13, 82, 312]

        xs = [int(face.landmark[i].x * w) for i in lip_idx]
        ys = [int(face.landmark[i].y * h) for i in lip_idx]

        x1 = max(min(xs) - 10, 0)
        x2 = min(max(xs) + 10, w)
        y1 = max(min(ys) - 10, 0)
        y2 = min(max(ys) + 10, h)

        crop = frame[y1:y2, x1:x2]

        if crop.size > 0:
            # Preprocess
            resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
            img = resized.astype("float32") / 255.0
            img = np.expand_dims(img, axis=0)

            # Predict
            preds = model.predict(img, verbose=0)
            class_id = np.argmax(preds)
            prediction_text = WORDS[class_id]

            # Draw rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Display prediction
    cv2.putText(frame, f"Prediction: {prediction_text}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Lip Reading - Real Time", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
