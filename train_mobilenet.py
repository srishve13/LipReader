import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

# ---------------- SETTINGS ----------------
DATASET_DIR = "dataset"

WORDS = []

IMG_SIZE = 96
BATCH_SIZE = 16
EPOCHS = 10
# -------------------------------------------

X = []
y = []

print("Loading dataset...")

for label, word in enumerate(WORDS):
    folder = os.path.join(DATASET_DIR, word)
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32") / 255.0
        X.append(img)
        y.append(label)

X = np.array(X)
y = to_categorical(y, num_classes=len(WORDS))

print("Dataset loaded:", X.shape, y.shape)

# Split manually
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- DATA AUGMENTATION ----------------
train_datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.10,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True
)

val_datagen = ImageDataGenerator()  # NO augmentation for validation

train_gen = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)
val_gen = val_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE)

# ---------------- MODEL ----------------
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)

preds = Dense(len(WORDS), activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=preds)

model.compile(optimizer=Adam(0.0005),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

print("Training MobileNet model...")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS
)

model.save("lip_model_mobilenet.h5")
print("Model saved as lip_model_mobilenet.h5")

loss, acc = model.evaluate(val_gen)
print(f"Validation accuracy: {acc:.2f}")
