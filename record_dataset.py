import cv2
import mediapipe as mp
import numpy as np
import os

# --------------------------- SETTINGS --------------------------------
SAVE_DIR = "dataset"
IMG_SIZE = 64
MOVEMENT_THRESHOLD = 2.5   # tune if needed (lower = more sensitive)
MIN_FRAMES = 8             # minimum frames to accept a clip
# ---------------------------------------------------------------------

os.makedirs(SAVE_DIR, exist_ok=True)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)

clip_count = 1
recording = False
frames = []
prev_opening = None

print("Auto lip recording started. Speak to record clips.")
print("Press 'q' to quit.")

def get_mouth_opening(landmarks, w, h):
    # upper lip = 13, 14 ; lower lip = 17
    y_top = int(landmarks.landmark[13].y * h)
    y_bottom = int(landmarks.landmark[14].y * h)
    return abs(y_bottom - y_top)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        face = results.multi_face_landmarks[0]

        # Lip crop (same indices from your original code)
        lip_idx = [61, 291, 0, 17, 78, 308, 14, 13, 82, 312]
        xs = [int(face.landmark[i].x * w) for i in lip_idx]
        ys = [int(face.landmark[i].y * h) for i in lip_idx]

        x1 = max(min(xs) - 10, 0)
        x2 = min(max(xs) + 10, w)
        y1 = max(min(ys) - 10, 0)
        y2 = min(max(ys) + 10, h)

        crop = frame[y1:y2, x1:x2]

        # ---------- AUTO MOVEMENT DETECTION ----------
        opening = get_mouth_opening(face, w, h)

        if prev_opening is None:
            prev_opening = opening

        delta = abs(opening - prev_opening)

        # Start recording
        if not recording and delta > MOVEMENT_THRESHOLD:
            print(f"[+] Mouth movement detected → Starting clip {clip_count}...")
            recording = True
            frames = []

        # Stop recording
        if recording and delta < (MOVEMENT_THRESHOLD * 0.5):
            # mouth stopped moving
            if len(frames) >= MIN_FRAMES:
                print(f"[✓] Saving clip {clip_count} ({len(frames)} frames)")
                clip_dir = os.path.join(SAVE_DIR, f"unknown_{clip_count}")
                os.makedirs(clip_dir, exist_ok=True)

                # save frames
                for i, f in enumerate(frames):
                    cv2.imwrite(os.path.join(clip_dir, f"frame_{i:03d}.jpg"), f)

                # save mp4
                video_path = os.path.join(clip_dir, f"unknown_{clip_count}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out = cv2.VideoWriter(video_path, fourcc, 20.0, (IMG_SIZE, IMG_SIZE))

                for f in frames:
                    out.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
                out.release()

                clip_count += 1

            else:
                print("[x] Clip too short, discarded.")

            recording = False
            frames = []

        # Save frame to buffer during recording
        if recording and crop.size > 0:
            lip_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            lip_resized = cv2.resize(lip_gray, (IMG_SIZE, IMG_SIZE))
            frames.append(lip_resized)

        prev_opening = opening

        # Draw ROI
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    # Status
    status = "Recording..." if recording else "Idle"
    cv2.putText(frame, status, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0) if recording else (0,0,255), 2)

    cv2.imshow("Auto Lip Dataset Recorder", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
