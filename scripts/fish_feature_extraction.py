
from pathlib import Path
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.feature import hog
from skimage.color import rgb2gray, rgb2hsv

start = time.perf_counter()

results = Path("results")
df = pd.read_csv(results / "fish_image_manifest.csv")

features = []

print("TOTAL IMAGES:", len(df))
print("FEATURE EXTRACTION STARTED")
print("IMAGE SIZE: 128 x 128")

for i, row in df.iterrows():

    with Image.open(row["local_path"]) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image = image.resize(
            (128, 128),
            Image.Resampling.LANCZOS
        )

        rgb = np.asarray(image, dtype=np.float32) / 255.0

    gray = rgb2gray(rgb)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    hsv = rgb2hsv(rgb)
    color_features = []

    for channel in range(3):
        hist, _ = np.histogram(
            hsv[:, :, channel],
            bins=16,
            range=(0, 1)
        )

        hist = hist.astype(np.float32)
        hist = hist / hist.sum()
        color_features.extend(hist)

    combined = np.concatenate([
        hog_features,
        color_features
    ])

    features.append(combined)

    if (i + 1) % 100 == 0:
        print(
            "Processed:",
            i + 1,
            "/",
            len(df),
            flush=True
        )

X = np.asarray(features, dtype=np.float32)
y = df["health_condition"].to_numpy(dtype=str)
groups = df["specimen_group"].to_numpy(dtype=str)

assert len(X) == len(y) == len(groups)
assert np.isfinite(X).all()
assert X.shape[1] == 1812

np.savez_compressed(
    results / "fish_features.npz",
    X=X,
    y=y,
    groups=groups,
    paths=df["local_path"].to_numpy(dtype=str),
    hog_dimensions=1764,
    hsv_dimensions=48
)

elapsed = time.perf_counter() - start

print("\nFEATURE EXTRACTION COMPLETED")
print("TOTAL IMAGES:", len(X))
print("HOG FEATURES:", 1764)
print("HSV FEATURES:", 48)
print("TOTAL FEATURES PER IMAGE:", X.shape[1])
print("FEATURE MATRIX SHAPE:", X.shape)
print("NUMBER OF CLASSES:", len(np.unique(y)))
print("SPECIMEN GROUPS:", len(np.unique(groups)))
print("INVALID FEATURE VALUES:", 0)
print("EXECUTION TIME (SECONDS):", round(elapsed, 4))
print("SAVED: results/fish_features.npz")

