import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.optimizers import Adam

# ---------------- SETTINGS ----------------
DATASET_DIR = "dataset"

# ALL 12 WORDS
WORDS = []

IMG_SIZE = 64
# -------------------------------------------

X = []
y = []

print("Loading dataset...")

# Load all images
for label, word in enumerate(WORDS):
    folder = os.path.join(DATASET_DIR, word)
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img_to_array(img) / 255.0
        X.append(img)
        y.append(label)

X = np.array(X)
y = to_categorical(y, num_classes=len(WORDS))

print("Dataset loaded:", X.shape, y.shape)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- MODEL ----------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation='relu'),
    Dropout(0.3),

    Dense(len(WORDS), activation='softmax')
])

model.compile(optimizer=Adam(0.001), loss="categorical_crossentropy", metrics=["accuracy"])

print("Training model...")
model.fit(X_train, y_train, epochs=12, batch_size=16, validation_split=0.1)

# Save model
model.save("lip_model_12class.h5")
print("Model saved as lip_model_12class.h5")

# Test accuracy
loss, acc = model.evaluate(X_test, y_test)
print(f"Test accuracy: {acc:.2f}")
