
import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models

# Project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset location
DATASET_PATH = os.path.join(BASE_DIR, "plant_dataset")

# Model save location
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "disease_model.h5")
CLASS_PATH = os.path.join(MODEL_DIR, "disease_classes.json")

# Image settings
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

print("Loading plant disease dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Disease categories:", class_names)
print("Total categories:", num_classes)

# Improve dataset loading performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# Build CNN model
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),

    layers.Rescaling(1.0 / 255),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Starting plant disease model training...")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# Save trained model
model.save(MODEL_PATH)

# Save category names for Flask prediction
with open(CLASS_PATH, "w") as file:
    json.dump(class_names, file)

print("Plant disease model trained successfully!")
print("Model saved at:", MODEL_PATH)
print("Disease categories saved successfully!")
