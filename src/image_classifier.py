from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import CLASS_LABELS_PATH, IMAGE_SIZE, MODEL_PATH, MODELS_DIR, find_landscape_dirs

CLASS_NAMES = ["Coast", "Desert", "Forest", "Glacier", "Mountain"]


def _load_class_labels() -> list[str]:
    if CLASS_LABELS_PATH.exists():
        return json.loads(CLASS_LABELS_PATH.read_text(encoding="utf-8"))
    train_dir, _ = find_landscape_dirs()
    if train_dir.exists():
        return sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    return CLASS_NAMES


def build_model(num_classes: int = 5):
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
    from tensorflow.keras.models import Model

    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3),
    )
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    outputs = Dense(num_classes, activation="softmax")(x)
    model = Model(inputs=base.input, outputs=outputs)

    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers[-30:]:
        layer.trainable = True

    return model


def train_and_save(epochs: int = 3, batch_size: int = 32) -> Path:
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_dir, val_dir = find_landscape_dirs()
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training images not found at {train_dir}. Run: python setup.py --download-landscape"
        )

    class_labels = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    num_classes = len(class_labels)

    model = build_model(num_classes)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
    ).flow_from_directory(
        str(train_dir),
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
    )

    val_gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        str(val_dir),
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
    )

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        steps_per_epoch=max(1, train_gen.samples // batch_size),
        validation_steps=max(1, val_gen.samples // batch_size),
        verbose=1,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))
    CLASS_LABELS_PATH.write_text(json.dumps(class_labels), encoding="utf-8")
    return MODEL_PATH


def load_model():
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from tensorflow.keras.models import load_model as keras_load

    if not MODEL_PATH.exists():
        train_and_save()
    return keras_load(str(MODEL_PATH))


def preprocess_image(image: Image.Image | bytes) -> np.ndarray:
    if isinstance(image, bytes):
        image = Image.open(BytesIO(image))
    image = image.convert("RGB").resize(IMAGE_SIZE)
    arr = np.expand_dims(np.array(image) / 255.0, axis=0)
    return arr


def predict_landscape(model, image: Image.Image | bytes) -> tuple[str, dict[str, float]]:
    arr = preprocess_image(image)
    probs = model.predict(arr, verbose=0)[0]
    labels = _load_class_labels()
    idx = int(np.argmax(probs))
    label = labels[idx] if idx < len(labels) else CLASS_NAMES[idx % len(CLASS_NAMES)]
    confidence = {
        labels[i] if i < len(labels) else f"class_{i}": float(probs[i])
        for i in range(len(probs))
    }
    return label, confidence
