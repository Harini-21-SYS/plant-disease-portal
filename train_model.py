"""
train_model.py  —  Run this ONCE to retrain your plant disease model properly.

Place this file in your project root (same folder as app.py) and run:
    python train_model.py

Requirements:
    pip install tensorflow pillow numpy matplotlib

Your dataset/train folder must look like:
    dataset/
    ├── train/
    │   ├── Bright_Blight/   (200+ images)
    │   ├── Early_Blight/    (200+ images)
    │   ├── Healthy/         (200+ images)
    │   └── Late_Blight/     (200+ images)
    └── val/                 (optional — script creates it automatically if missing)
        ├── Bright_Blight/
        ├── Early_Blight/
        ├── Healthy/
        └── Late_Blight/

After training completes:
    - plant_model.h5       is saved (ready to use in app.py)
    - class_names.json     is saved (exact class order used during training)
    - training_report.txt  is saved (accuracy, loss summary)
"""

import os
import shutil
import json
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)

# ── Config ────────────────────────────────────────────────────
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS      = 30          # EarlyStopping will stop early if no improvement
TRAIN_DIR   = "dataset/train"
VAL_DIR     = "dataset/val"
MODEL_OUT   = "plant_model.h5"
CLASSES_OUT = "class_names.json"

print("=" * 60)
print("  AgriNanban — Plant Disease Model Trainer")
print("=" * 60)

# ── Step 1: Auto-create val split if dataset/val doesn't exist ─
if not os.path.exists(VAL_DIR):
    print("\n[SETUP] No val folder found — creating 80/20 split...")
    for cls in sorted(os.listdir(TRAIN_DIR)):
        src_dir = os.path.join(TRAIN_DIR, cls)
        if not os.path.isdir(src_dir):
            continue
        images = [f for f in os.listdir(src_dir)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
        random.shuffle(images)
        val_count  = max(1, int(len(images) * 0.20))
        val_images = images[:val_count]

        val_cls_dir = os.path.join(VAL_DIR, cls)
        os.makedirs(val_cls_dir, exist_ok=True)

        for img in val_images:
            shutil.copy(os.path.join(src_dir, img),
                        os.path.join(val_cls_dir, img))
        print(f"  {cls}: {len(images)} train → {val_count} val")
    print("[SETUP] Val split created.\n")

# ── Step 2: Print class order (IMPORTANT — must match app.py) ─
CLASS_NAMES = sorted(os.listdir(TRAIN_DIR))
CLASS_NAMES = [c for c in CLASS_NAMES if os.path.isdir(os.path.join(TRAIN_DIR, c))]
print(f"[INFO] Classes ({len(CLASS_NAMES)}): {CLASS_NAMES}")
print(f"[INFO] Class indices: { {c:i for i,c in enumerate(CLASS_NAMES)} }")

# Save class names so app.py can load them reliably
with open(CLASSES_OUT, "w") as f:
    json.dump(CLASS_NAMES, f)
print(f"[INFO] Saved class names → {CLASSES_OUT}")

# ── Step 3: Count images per class ───────────────────────────
print("\n[DATA] Image counts:")
total = 0
for cls in CLASS_NAMES:
    n = len([f for f in os.listdir(os.path.join(TRAIN_DIR, cls))
             if f.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp'))])
    print(f"  {cls:20s}: {n} images")
    total += n
print(f"  {'TOTAL':20s}: {total} images")

if total < 100:
    print("\n[WARN] Very few images! Model accuracy may be low.")
    print("       Add more images (200+ per class recommended).")

# ── Step 4: Data generators with augmentation ────────────────
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=False,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
)

val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
)

val_data = val_gen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
)

# Verify class order matches our sorted list
keras_classes = {v: k for k, v in train_data.class_indices.items()}
print(f"\n[INFO] Keras class indices: {train_data.class_indices}")
print(f"[INFO] Our CLASS_NAMES    : {CLASS_NAMES}")
assert list(train_data.class_indices.keys()) == CLASS_NAMES, \
    "CLASS_NAMES mismatch! Check your folder names."

NUM_CLASSES = len(CLASS_NAMES)

# ── Step 5: Build model with MobileNetV2 transfer learning ───
print(f"\n[MODEL] Building MobileNetV2 model for {NUM_CLASSES} classes...")

base = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3),
)

# Freeze base, train only top layers first
base.trainable = False

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation='softmax'),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy'],
)

model.summary()

# ── Step 6: Train top layers first (10 epochs max) ───────────
print("\n[TRAIN] Phase 1: Training top layers (base frozen)...")

callbacks_phase1 = [
    EarlyStopping(monitor='val_accuracy', patience=5,
                  restore_best_weights=True, verbose=1),
    ModelCheckpoint('plant_model_best.h5', monitor='val_accuracy',
                    save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=3, verbose=1, min_lr=1e-6),
]

history1 = model.fit(
    train_data,
    epochs=10,
    validation_data=val_data,
    callbacks=callbacks_phase1,
    verbose=1,
)

# ── Step 7: Fine-tune — unfreeze top 30 layers of base ───────
print("\n[TRAIN] Phase 2: Fine-tuning top 30 layers of MobileNetV2...")

base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),  # lower LR
    loss='categorical_crossentropy',
    metrics=['accuracy'],
)

callbacks_phase2 = [
    EarlyStopping(monitor='val_accuracy', patience=7,
                  restore_best_weights=True, verbose=1),
    ModelCheckpoint('plant_model_best.h5', monitor='val_accuracy',
                    save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=3, verbose=1, min_lr=1e-7),
]

history2 = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=val_data,
    callbacks=callbacks_phase2,
    verbose=1,
)

# ── Step 8: Evaluate and save ─────────────────────────────────
print("\n[EVAL] Final evaluation on validation set...")
loss, acc = model.evaluate(val_data, verbose=0)
print(f"  Validation accuracy : {acc*100:.2f}%")
print(f"  Validation loss     : {loss:.4f}")

model.save(MODEL_OUT)
print(f"\n[SAVED] Model saved → {MODEL_OUT}")

# ── Step 9: Test each class ───────────────────────────────────
print("\n[TEST] Quick test on 3 images per class:")
from PIL import Image

def predict_image(path):
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, 0)
    pred = model.predict(arr, verbose=0)
    idx  = int(np.argmax(pred[0]))
    return CLASS_NAMES[idx], float(pred[0][idx]) * 100

correct = 0
total_tested = 0
for cls in CLASS_NAMES:
    folder = os.path.join(TRAIN_DIR, cls)
    imgs   = [f for f in os.listdir(folder)
              if f.lower().endswith(('.jpg','.jpeg','.png'))][:3]
    for fn in imgs:
        pred_cls, conf = predict_image(os.path.join(folder, fn))
        ok = "✓" if pred_cls == cls else "✗"
        print(f"  [{ok}] {cls:20s} → predicted: {pred_cls:20s} ({conf:.1f}%)")
        if pred_cls == cls:
            correct += 1
        total_tested += 1

print(f"\n  Quick test accuracy: {correct}/{total_tested} = {correct/total_tested*100:.1f}%")

# ── Step 10: Save report ──────────────────────────────────────
with open("training_report.txt", "w") as f:
    f.write(f"AgriNanban Training Report\n")
    f.write(f"==========================\n")
    f.write(f"Classes     : {CLASS_NAMES}\n")
    f.write(f"Val accuracy: {acc*100:.2f}%\n")
    f.write(f"Val loss    : {loss:.4f}\n")
    f.write(f"Quick test  : {correct}/{total_tested}\n")

print("\n[DONE] Training complete!")
print(f"  → Use '{MODEL_OUT}' in your app.py")
print(f"  → Class order saved in '{CLASSES_OUT}'")
print(f"  → If val accuracy < 85%, add more training images")