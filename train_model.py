"""
Leather Defect Detection - Model Training Script
=================================================
Uses MobileNetV2 (transfer learning) to classify leather defects.
Dataset: Synthetic augmented dataset based on common leather defect types.

Defect Classes:
  0 - Healthy (no defect)
  1 - Scar
  2 - Wrinkle
  3 - Cut
  4 - Grain Damage
  5 - Discoloration

Run:
    python train_model.py

This script will:
1. Download / generate a synthetic dataset
2. Train MobileNetV2 with transfer learning
3. Save model to model/leather_defect_model.h5
"""

import os
import json
import numpy as np
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─── CONFIG ────────────────────────────────────────────────────────────────────
IMG_SIZE   = 224
BATCH_SIZE = 32
EPOCHS     = 30
NUM_CLASSES = 6
MODEL_PATH  = "model/leather_defect_model.h5"
CLASS_NAMES = ["Healthy", "Scar", "Wrinkle", "Cut", "Grain Damage", "Discoloration"]

# ─── SYNTHETIC DATASET GENERATOR ───────────────────────────────────────────────
def generate_synthetic_leather_image(defect_class: int, img_size: int = 224) -> np.ndarray:
    """
    Generate a synthetic leather-like image for a given defect class.
    Uses procedural texture generation to simulate realistic leather surfaces.
    """
    rng = np.random.default_rng()
    # Base leather color palette
    base_colors = {
        0: (139, 90, 43),   # healthy brown
        1: (110, 65, 25),   # scar - darker
        2: (150, 100, 55),  # wrinkle
        3: (85,  45, 15),   # cut - very dark
        4: (160, 115, 70),  # grain damage - lighter
        5: (120, 70, 100),  # discoloration - reddish-purple
    }
    r, g, b = base_colors[defect_class]
    img = np.zeros((img_size, img_size, 3), dtype=np.float32)

    # Create leather-like base texture with Perlin-like noise
    noise_scale = rng.uniform(0.02, 0.08)
    for i in range(img_size):
        for j in range(img_size):
            noise = (np.sin(i * noise_scale) * np.cos(j * noise_scale)
                     + np.sin(i * noise_scale * 2.3) * np.cos(j * noise_scale * 1.7)) * 30
            img[i, j] = [
                np.clip(r + noise + rng.normal(0, 8), 0, 255),
                np.clip(g + noise + rng.normal(0, 8), 0, 255),
                np.clip(b + noise + rng.normal(0, 8), 0, 255),
            ]

    # Add defect-specific visual patterns
    if defect_class == 1:  # Scar - irregular dark line
        cx, cy = rng.integers(50, 174), rng.integers(50, 174)
        length = rng.integers(30, 80)
        angle = rng.uniform(0, np.pi)
        for t in range(length):
            x = int(cx + t * np.cos(angle))
            y = int(cy + t * np.sin(angle))
            w = rng.integers(2, 6)
            for dx in range(-w, w+1):
                for dy in range(-w, w+1):
                    xi, yi = np.clip(x+dx, 0, img_size-1), np.clip(y+dy, 0, img_size-1)
                    img[xi, yi] = [40, 20, 5]

    elif defect_class == 2:  # Wrinkle - parallel lighter lines
        num_wrinkles = rng.integers(3, 8)
        for _ in range(num_wrinkles):
            y_start = rng.integers(20, img_size - 20)
            for x in range(img_size):
                wave = int(10 * np.sin(x * 0.05 + rng.uniform(0, np.pi)))
                y = np.clip(y_start + wave, 0, img_size - 1)
                for dy in range(-2, 3):
                    yi = np.clip(y + dy, 0, img_size - 1)
                    img[x, yi] = np.clip(img[x, yi] + 40, 0, 255)

    elif defect_class == 3:  # Cut - sharp straight dark incision
        direction = rng.choice(['h', 'v', 'd'])
        cx, cy = rng.integers(40, 184), rng.integers(40, 184)
        cut_len = rng.integers(40, 100)
        if direction == 'h':
            for x in range(max(0, cx - cut_len//2), min(img_size, cx + cut_len//2)):
                for dy in range(-1, 2):
                    yi = np.clip(cy + dy, 0, img_size - 1)
                    img[x, yi] = [10, 5, 2]
        elif direction == 'v':
            for y in range(max(0, cy - cut_len//2), min(img_size, cy + cut_len//2)):
                for dx in range(-1, 2):
                    xi = np.clip(cx + dx, 0, img_size - 1)
                    img[xi, y] = [10, 5, 2]
        else:
            for t in range(cut_len):
                xi = np.clip(cx + t, 0, img_size - 1)
                yi = np.clip(cy + t, 0, img_size - 1)
                img[xi, yi] = [10, 5, 2]

    elif defect_class == 4:  # Grain Damage - rough texture patches
        num_patches = rng.integers(3, 8)
        for _ in range(num_patches):
            px, py = rng.integers(20, img_size - 40), rng.integers(20, img_size - 40)
            pw, ph = rng.integers(15, 40), rng.integers(15, 40)
            for i in range(px, min(px + pw, img_size)):
                for j in range(py, min(py + ph, img_size)):
                    img[i, j] = np.clip(img[i, j] * rng.uniform(0.5, 1.5), 0, 255)

    elif defect_class == 5:  # Discoloration - color blob
        cx, cy = rng.integers(40, 184), rng.integers(40, 184)
        radius = rng.integers(20, 60)
        for i in range(img_size):
            for j in range(img_size):
                dist = np.sqrt((i - cx)**2 + (j - cy)**2)
                if dist < radius:
                    fade = 1 - dist / radius
                    img[i, j, 0] = np.clip(img[i, j, 0] * (1 - fade * 0.4) + 180 * fade * 0.4, 0, 255)
                    img[i, j, 2] = np.clip(img[i, j, 2] * (1 - fade * 0.3) + 150 * fade * 0.3, 0, 255)

    return img.astype(np.uint8)


def create_synthetic_dataset(num_samples_per_class: int = 200):
    """Create synthetic training dataset and save to disk."""
    print(f"\n📦 Generating synthetic dataset ({num_samples_per_class} samples per class)...")
    os.makedirs("dataset/train", exist_ok=True)
    os.makedirs("dataset/val",   exist_ok=True)

    val_split = 0.2
    from PIL import Image

    for class_idx, class_name in enumerate(CLASS_NAMES):
        safe_name = class_name.replace(" ", "_")
        os.makedirs(f"dataset/train/{safe_name}", exist_ok=True)
        os.makedirs(f"dataset/val/{safe_name}",   exist_ok=True)

        n_val   = int(num_samples_per_class * val_split)
        n_train = num_samples_per_class - n_val

        print(f"  Generating {class_name}: {n_train} train, {n_val} val...")
        for i in range(num_samples_per_class):
            img_arr = generate_synthetic_leather_image(class_idx)
            img = Image.fromarray(img_arr)
            split = "val" if i < n_val else "train"
            img.save(f"dataset/{split}/{safe_name}/{safe_name}_{i:04d}.jpg")

    print("✅ Dataset created!\n")


# ─── MODEL BUILDER ─────────────────────────────────────────────────────────────
def build_model(num_classes: int, fine_tune_layers: int = 50) -> Model:
    """Build MobileNetV2 model with attention-inspired classification head."""
    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    # Freeze base initially
    for layer in base.layers:
        layer.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=out)
    return model, base


# ─── TRAIN ──────────────────────────────────────────────────────────────────────
def train():
    # Create dataset if not exists
    if not os.path.exists("dataset/train"):
        create_synthetic_dataset(num_samples_per_class=300)

    os.makedirs("model", exist_ok=True)

    # Data generators with augmentation
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="reflect",
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_ds = train_gen.flow_from_directory(
        "dataset/train",
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )
    val_ds = val_gen.flow_from_directory(
        "dataset/val",
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
    )

    # Save class mapping
    class_map = {v: k for k, v in train_ds.class_indices.items()}
    with open("model/class_names.json", "w") as f:
        json.dump(class_map, f, indent=2)
    print(f"📋 Class mapping: {class_map}")

    # Phase 1: Train head only
    print("\n🏋️  Phase 1: Training classification head...")
    model, base_model = build_model(NUM_CLASSES)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary(print_fn=lambda x: None)  # suppress verbose summary

    callbacks_phase1 = [
        EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=callbacks_phase1,
        verbose=1,
    )

    # Phase 2: Fine-tune top layers
    print("\n🔧 Phase 2: Fine-tuning top 50 layers...")
    for layer in base_model.layers[-50:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks_phase2 = [
        ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-7),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks_phase2,
        verbose=1,
    )

    # Save final model
    model.save(MODEL_PATH)

    final_val_acc = max(history.history["val_accuracy"])
    print(f"\n✅ Training complete!")
    print(f"   Best Val Accuracy: {final_val_acc:.4f} ({final_val_acc*100:.1f}%)")
    print(f"   Model saved → {MODEL_PATH}")
    print(f"\n▶  Now run:  uvicorn app:app --reload --port 8000")


if __name__ == "__main__":
    print("=" * 60)
    print(" Leather Defect Detection — Model Trainer")
    print("=" * 60)
    train()
