# Dataset acquisition and layout

The original datasets are not included in this repository-sized package. Existing experimental results and the derived feature cache are in results/. You do not need to repeat the download to inspect saved results.

## 1. Environmental data (Mendeley v1)

Source: [Baena-Navarro, Carriazo-Regino and Torres-Hoyos, Environmental Parameters in Aquaculture](https://doi.org/10.17632/8s73jfvgr5.1).

Download Data IoTMLCQ.xlsx (extract the outer archive if necessary) into any subdirectory of datasets/. The scripts find it recursively. Original SHA-256:

```text
a93c35045672a49f54153572fb84f8f569de3d2c728db24c20d9ce5bb22c21c7
```

To check on Windows:

```powershell
Get-ChildItem .\datasets -Recurse -Filter "Data IoTMLCQ.xlsx" | Get-FileHash -Algorithm SHA256
```

## 2. Fish disease images (MatsyaDx-BD v2)

Source: [Salam et al., MatsyaDx-BD dataset](https://doi.org/10.17632/sxkynv9t7n.2) (CC BY 4.0). The original downloaded outer ZIP was approximately 5.3 GB. Download all files and extract the outer ZIP to datasets/fish_disease/. It contains metadata.csv and four .7z disease/healthy archives. Preserve the original class/species/specimen hierarchy. From the repository root after environment setup, copy these two commands into PowerShell as one block:

```powershell
$zip = Get-ChildItem "$HOME\Downloads" -Filter "MatsyaDx-BD*.zip" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
.\.venv\Scripts\python.exe -m zipfile -e "$($zip.FullName)" ".\datasets\fish_disease"
```

Then extract each inner .7z archive into a directory named for its stem, preserving the archive's existing top-level folder:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; import py7zr; root=Path('datasets/fish_images'); root.mkdir(exist_ok=True); files=list(Path('datasets/fish_disease').rglob('*.7z')); assert len(files)==4; [(print('Extracting:',p.name,flush=True), py7zr.SevenZipFile(p).extractall(path=root/p.stem)) for p in files]; print('EXTRACTION COMPLETED')"
```

Expected structure (example):
```text
datasets/
  environmental/
    Data IoTMLCQ.xlsx
  fish_disease/
    <outer archive folder>/
      metadata.csv
      Bacterial Gill Diseases.7z
      Bacterial Red Diseases.7z
      Epizootic Ulcerative Syndrome (EUS).7z
      Healthy Fish.7z
  fish_images/
    Bacterial Gill Diseases/
      Bacterial Gill Diseases/
        Grass_carp_(Ctenopharyngodon idella)/
          Fish_1/
            IMG20260207072954.jpg
    Bacterial Red Diseases/
      Bacterial Red Diseases/
        ...
    Epizootic Ulcerative Syndrome (EUS)/
      Epizootic Ulcerative Syndrome (EUS)/
        ...
    Healthy Fish/
      Healthy Fish/
        ...
```

The double class folder is intentional and matches the original audit script. Check the expected metadata-to-image paths in results/fish_image_manifest.csv. Do not move or flatten images or put multiple photographs of the same specimen in different train and test groups.

Check 2,137 images, 86 specimen groups and no missing/unreadable/exact-duplicate images using scripts/fish_dataset_audit.py. The dataset labels are supplied annotations; this study did not conduct independent pathogen testing.

## Data terms

Cite both original datasets and follow their repository-specific licensing terms. Do not upload the original archives or raw data to GitHub. The .gitignore excludes raw datasets by default.
