"""Fix known notebook errors: paths, dataset layout, TF/PyTorch mismatch."""

import json
from pathlib import Path

NOTEBOOK = Path(__file__).parent / "Song_recommender_InceptionV3.ipynb"

CELL_0 = '''from pathlib import Path

# Local project paths (run this cell first)
PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "data").exists() and (PROJECT_ROOT.parent / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

DATA_DIR = PROJECT_ROOT / "data"
SPOTIFY_DIR = DATA_DIR / "spotify"
LANDSCAPE_DIR = DATA_DIR / "landscape"
MODELS_DIR = DATA_DIR / "models"
SAMPLES_DIR = DATA_DIR / "samples"

def _find_landscape_dirs(root: Path):
    candidates = [
        root / "Training Data",
        root / "Landscape Classification" / "Landscape Classification" / "Training Data",
        root / "Landscape Classification" / "Training Data",
    ]
    for train in candidates:
        val = train.parent / "Validation Data"
        if train.exists() and val.exists():
            return train, val
    return candidates[1], candidates[1].parent / "Validation Data"

TRAIN_DIR, VAL_DIR = _find_landscape_dirs(LANDSCAPE_DIR)

print("Project root:", PROJECT_ROOT)
print("Training data:", TRAIN_DIR, "| exists:", TRAIN_DIR.exists())
print("Validation data:", VAL_DIR, "| exists:", VAL_DIR.exists())
print("Spotify data:", SPOTIFY_DIR)
'''

CELL_2 = '''import os
if TRAIN_DIR.exists():
    print("Training classes:", os.listdir(TRAIN_DIR))
else:
    print("Training data not found. Run: python setup.py --download-landscape")
'''

CELL_5 = '''if not TRAIN_DIR.exists():
    raise FileNotFoundError(f"Training data not found at {TRAIN_DIR}. Run cell 1 first.")

dataset_path = str(TRAIN_DIR)
dataset_val_path = str(VAL_DIR)

dataset = datasets.ImageFolder(root=dataset_path, transform=transform)
dataset_val = datasets.ImageFolder(root=dataset_val_path, transform=transform)

print(dataset.classes)
print(dataset_val.classes)
'''

CELL_6 = '''import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau

train_dir = str(TRAIN_DIR)
validation_dir = str(VAL_DIR)
NUM_CLASSES = len([d for d in TRAIN_DIR.iterdir() if d.is_dir()]) if TRAIN_DIR.exists() else 5

base_model = InceptionV3(weights='imagenet', include_top=False, input_shape=(299, 299, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
predictions = Dense(NUM_CLASSES, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
)
validation_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(299, 299),
    batch_size=32,
    class_mode='categorical',
)
validation_generator = validation_datagen.flow_from_directory(
    validation_dir,
    target_size=(299, 299),
    batch_size=32,
    class_mode='categorical',
)

for layer in model.layers[:249]:
    layer.trainable = False
for layer in model.layers[249:]:
    layer.trainable = True

reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-5)
model.compile(optimizer=Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])

history = model.fit(
    train_generator,
    steps_per_epoch=max(1, train_generator.samples // train_generator.batch_size),
    validation_data=validation_generator,
    validation_steps=max(1, validation_generator.samples // validation_generator.batch_size),
    epochs=20,
    callbacks=[reduce_lr],
)

model.save(str(MODELS_DIR / 'model_inceptionv3.h5'))
print("Model saved to", MODELS_DIR / 'model_inceptionv3.h5')
'''

CELL_7 = '''# Model is saved in the training cell above as data/models/model_inceptionv3.h5
print("Training complete. Use the next cell to load the model for inference.")
'''

CELL_8 = '''from tensorflow.keras.models import load_model

model_path = MODELS_DIR / 'model_inceptionv3.h5'
model = None

if model_path.exists():
    model = load_model(str(model_path))
    print("Loaded model from", model_path)
else:
    print("No saved model found. Run the training cell (cell 7) first, then re-run this cell.")
'''

CELL_9 = '''import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

if model is None:
    raise RuntimeError("Model not loaded. Run the training cell, then the model load cell above.")

image_path = SAMPLES_DIR / 'test.jpg'
if not image_path.exists():
    sample_images = list(VAL_DIR.glob('*/*.jpg')) + list(VAL_DIR.glob('*/*.jpeg'))
    if not sample_images:
        raise FileNotFoundError("No test.jpg in data/samples/ and no validation images found.")
    image_path = sample_images[0]
    print("Using validation sample:", image_path)

image = Image.open(image_path).convert('RGB').resize((299, 299))
img_array = np.expand_dims(np.array(image) / 255.0, axis=0)

pred = model.predict(img_array, verbose=0)

if "train_generator" in globals() and hasattr(train_generator, "class_indices"):
    class_labels = sorted(train_generator.class_indices, key=lambda k: train_generator.class_indices[k])
else:
    class_labels = sorted([d.name for d in TRAIN_DIR.iterdir() if d.is_dir()])

predicted_label = class_labels[int(np.argmax(pred))]

plt.imshow(image)
plt.title(f"Predicted Label: {predicted_label}")
plt.axis("off")
plt.show()
print(predicted_label)
'''

CELL_28 = '''keyword_associations = {
    "Forest": ["If I Were King Of The Forest - Extended Version", "Into The Forest Of Wild Beasts"],
    "Glacier": ["Glaciers of Ice (feat. Ghostface Killah & Masta Killa)", "Past Ice and Ice and Even More"],
    "Desert": ["Desert Places", "Night On The Desert"],
    "Coast": ["Pacific Coast Highway", "West Coast"],
    "Mountain": ["Mountain Sound", "Mountain at My Gates"],
}

def recommend_songs_by_keyword(keyword, spotify_data, n_songs=10):
    if keyword in keyword_associations:
        associated_songs = keyword_associations[keyword]
        song_list = []
        for song_name in associated_songs:
            if any(data['name'] == song_name):
                year = data[data['name'] == song_name]['year'].values[0]
                song_list.append({'name': song_name, 'year': year})
            else:
                print(f"Warning: Song '{song_name}' not found in data DataFrame.")
        if song_list:
            return recommend_songs(song_list, spotify_data, n_songs)
        return "No associated songs found in data DataFrame."
    return "Keyword not found in associations."

if "predicted_label" not in globals():
    raise RuntimeError("Run the image prediction cell first to set predicted_label.")
if "data" not in globals():
    raise RuntimeError("Run the Spotify data loading cell first.")

recommendations = recommend_songs_by_keyword(predicted_label, data)
print(recommendations)
'''


def main() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    updates = {0: CELL_0, 2: CELL_2, 5: CELL_5, 6: CELL_6, 7: CELL_7, 8: CELL_8, 9: CELL_9, 28: CELL_28}

    for idx, source in updates.items():
        nb["cells"][idx]["source"] = [source]

    # Clear stale errors from all cells so the UI does not show old failures
    for cell in nb["cells"]:
        cell["outputs"] = []
        cell["execution_count"] = None

    NOTEBOOK.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Fixed notebook: {NOTEBOOK}")


if __name__ == "__main__":
    main()
