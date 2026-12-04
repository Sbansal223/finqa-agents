"""Download the FinQA dev and test splits into data/ (skips files that already exist)."""
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{split}.json"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main(splits=("dev", "test")):
    DATA_DIR.mkdir(exist_ok=True)
    for split in splits:
        path = DATA_DIR / f"{split}.json"
        if path.exists():
            print(f"{path} already exists, skipping")
            continue
        print(f"downloading {split} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(split=split), tmp)
        tmp.rename(path)
        print(f"  saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(sys.argv[1:] or ("dev", "test"))
