import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv3D, MaxPooling3D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

# Load data
X = np.load("X.npy")
y = np.load("y.npy")

print("Loaded X:", X.shape)
print("Loaded y:", y.shape)

# Split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, random_state=42, shuffle=True
)

# ------------ STRONG 3D CNN (WORKS WITH 120 CLIPS) ------------
model = Sequential([

    # 1st 3D convolution block
    Conv3D(64, (3,3,3), activation='relu', padding='same', input_shape=(25, 96, 96, 3)),
    BatchNormalization(),
    MaxPooling3D((1,2,2)),

    # 2nd block
    Conv3D(128, (3,3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling3D((2,2,2)),

    # 3rd block
    Conv3D(256, (3,3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling3D((2,2,2)),

    Flatten(),

    # Fully connected layers
    Dense(256, activation='relu'),
    Dropout(0.5),

    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(6, activation='softmax')  # 6 classes
])

model.compile(
    optimizer=Adam(0.0003),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train
history = model.fit(
    X_train, y_train,
    epochs=35,
    batch_size=1,   # smaller batch = better learning on small dataset
    validation_data=(X_val, y_val)
)

model.save("lip_reader_3dcnn_final.h5")
print("Model saved.")

loss, acc = model.evaluate(X_val, y_val)
print(f"\nValidation Accuracy: {acc:.2f}")
