
from pathlib import Path
import hashlib
import pandas as pd
from PIL import Image

root = Path("datasets/fish_images")
results = Path("results")
results.mkdir(exist_ok=True)

metadata = next(Path("datasets/fish_disease").rglob("metadata.csv"))
df = pd.read_csv(metadata, dtype=str)

def normalize(path):
    return str(path).replace("\\", "/").strip()

df["image_path"] = df["image_path"].map(normalize)
df["specimen_group"] = df["image_path"].map(
    lambda p: p.rsplit("/", 1)[0]
)

print("TOTAL METADATA RECORDS:", len(df))
print("DUPLICATE METADATA PATHS:",
      df["image_path"].duplicated().sum())

assert not df["image_path"].duplicated().any()

print("\nIMAGES PER HEALTH CONDITION:")
print(df["health_condition"].value_counts())

print("\nTOTAL SPECIMEN GROUPS:",
      df["specimen_group"].nunique())

print("\nSPECIMENS PER HEALTH CONDITION:")
print(df.groupby("health_condition")["specimen_group"].nunique())

print("\nFISH SPECIES DISTRIBUTION:")
print(pd.crosstab(df["fish_category"], df["health_condition"]))

missing = []
corrupted = []
records = []

for i, row in df.iterrows():
    relative = Path(row["image_path"])
    path = root / relative.parts[0] / relative

    if not path.is_file():
        missing.append(str(relative))
        continue

    try:
        with Image.open(path) as img:
            img.verify()

        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        records.append({
            **row.to_dict(),
            "local_path": path.as_posix(),
            "sha256": digest
        })

    except Exception as e:
        corrupted.append((str(relative), str(e)))

    if (i + 1) % 250 == 0:
        print("Processed:", i + 1, "/", len(df), flush=True)

manifest = pd.DataFrame(records)

print("\nVALIDATED IMAGES:", len(manifest))
print("MISSING IMAGES:", len(missing))
print("CORRUPTED OR UNREADABLE IMAGES:", len(corrupted))

if not manifest.empty:
    duplicates = manifest[
        manifest.duplicated("sha256", keep=False)
    ]

    cross_group = (
        manifest.groupby("sha256")["specimen_group"].nunique() > 1
    ).sum()

    print("DUPLICATE CONTENT ROWS:", len(duplicates))
    print("DUPLICATE HASHES ACROSS SPECIMENS:", cross_group)

    manifest.to_csv(
        results / "fish_image_manifest.csv", index=False
    )

    duplicates.to_csv(
        results / "fish_duplicate_images.csv", index=False
    )

pd.DataFrame({"missing_path": missing}).to_csv(
    results / "fish_missing_images.csv", index=False
)

pd.DataFrame(corrupted, columns=["path", "error"]).to_csv(
    results / "fish_corrupted_images.csv", index=False
)

print("\nDATASET AUDIT COMPLETED")
