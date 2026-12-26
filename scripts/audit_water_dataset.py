"""Reproduce the original workbook integrity checks (added convenience script)."""
from pathlib import Path
import hashlib
import pandas as pd

paths = list(Path("datasets").rglob("Data IoTMLCQ.xlsx"))
if len(paths) != 1:
    raise SystemExit(f"Expected one original workbook, found {len(paths)}.")
path = paths[0]
digest = hashlib.sha256(path.read_bytes()).hexdigest()
expected = "a93c35045672a49f54153572fb84f8f569de3d2c728db24c20d9ce5bb22c21c7"
assert digest == expected, "Workbook differs from original dataset."
df = pd.read_excel(path)
assert df.shape == (37284, 10)
assert df["id"].nunique() == 6214
assert not df.isna().any().any()
assert df.duplicated().sum() == 0
assert df.groupby("id").size().eq(6).all()
print("SHA256:", digest)
print("ROWS, COLUMNS:", df.shape)
print("MISSING CELLS:", df.isna().sum().sum())
print("DUPLICATE ROWS:", df.duplicated().sum())
print("UNIQUE IDS:", df["id"].nunique())
print("Repeated month/day/hour beyond first:", df.duplicated(["month", "day", "hour"]).sum())
print(df.describe().round(4).to_string())
print("WATER AUDIT PASSED")
