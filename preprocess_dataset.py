import os
import cv2
import numpy as np

# ---------------- SETTINGS ----------------
DATASET_DIR = "dataset"
IMG_SIZE = (96, 96)          # same as recording
FRAMES_PER_CLIP = 25
# ------------------------------------------

# Automatically detect your 6 words
words = sorted(os.listdir(DATASET_DIR))
label_to_index = {word: idx for idx, word in enumerate(words)}

print("Detected word labels:")
for w, i in label_to_index.items():
    print(f"{i}: {w}")

X = []
y = []

print("\nProcessing dataset...")

for word in words:
    word_dir = os.path.join(DATASET_DIR, word)

    for take_folder in sorted(os.listdir(word_dir)):
        take_path = os.path.join(word_dir, take_folder)

        if not os.path.isdir(take_path):
            continue

        frames = []

        # Load frames in sorted order
        frame_files = sorted(os.listdir(take_path))

        for frame_file in frame_files[:FRAMES_PER_CLIP]:
            frame_path = os.path.join(take_path, frame_file)
            img = cv2.imread(frame_path)
            if img is None:
                continue

            img = cv2.resize(img, IMG_SIZE)
            img = img.astype("float32") / 255.0
            frames.append(img)

        if len(frames) == FRAMES_PER_CLIP:
            X.append(frames)
            y.append(label_to_index[word])

print(f"\nTotal valid clips: {len(X)}")

X = np.array(X)
y = np.array(y)

print("Final shapes:")
print("X:", X.shape)
print("y:", y.shape)

np.save("X.npy", X)
np.save("y.npy", y)

print("\nSaved X.npy and y.npy successfully!")
