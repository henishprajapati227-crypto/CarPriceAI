"""Download the public Indian used-car dataset (Car details v3).
Source: Kaggle Vehicle Dataset from CarDekho, mirrored in the linked GitHub repo.
Run: python download_dataset.py
"""
from pathlib import Path
import urllib.request

URL = "https://raw.githubusercontent.com/swetaswarupa/Car-Price-Prediction/main/Car%20details%20v3.csv"
OUT = Path(__file__).resolve().parent / "CarPrice_Assignment.csv"

try:
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response, OUT.open("wb") as f:
        f.write(response.read())
    # Basic safeguard: the intended CarDekho v3 source has 8,128 rows.
    with OUT.open("r", encoding="utf-8-sig") as check:
        row_count = sum(1 for _ in check) - 1
    if row_count < 5000:
        OUT.unlink(missing_ok=True)
        raise ValueError(f"Downloaded only {row_count} data rows; expected at least 5,000. File removed.")
    print(f"Downloaded {row_count:,} data rows to: {OUT}")
except Exception as exc:
    print("Automatic download failed.")
    print("Download 'Car details v3.csv' from the Kaggle source linked in README.md,")
    print("then save/rename it as CarPrice_Assignment.csv in this folder.")
    raise SystemExit(str(exc))
