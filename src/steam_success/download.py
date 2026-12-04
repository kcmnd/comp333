"""Download the two raw datasets into data/raw/.

    uv run steam-download

* Kaggle  artermiloff/steam-games-dataset -> data/raw/kaggle/games_march2025_full.csv
  (public; kagglehub downloads it without credentials)
* Zenodo  record 17266923 (Steam Dataset 2025) -> data/raw/zenodo/reviews.csv
"""

import shutil
import urllib.request
import zipfile

from steam_success import config


def download_kaggle() -> None:
    import kagglehub

    target = config.GAMES_CSV
    if target.exists():
        print(f"[kaggle] already present: {target}")
        return
    cache = kagglehub.dataset_download(config.KAGGLE_DATASET)
    config.RAW_KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("games_march2025_full.csv", "games_march2025_cleaned.csv"):
        shutil.copy2(f"{cache}/{name}", config.RAW_KAGGLE_DIR / name)
        print(f"[kaggle] {name} -> {config.RAW_KAGGLE_DIR}")


def download_zenodo() -> None:
    target = config.REVIEWS_CSV
    if target.exists():
        print(f"[zenodo] already present: {target}")
        return
    config.RAW_ZENODO_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = config.RAW_ZENODO_DIR / config.ZENODO_CSV_PACKAGE
    if not zip_path.exists():
        url = (
            f"https://zenodo.org/api/records/{config.ZENODO_RECORD}"
            f"/files/{config.ZENODO_CSV_PACKAGE}/content"
        )
        print(f"[zenodo] downloading {url} (~320 MB)")
        urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        member = next(m for m in zf.namelist() if m.endswith("reviews.csv"))
        with zf.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"[zenodo] {member} -> {target}")


def main() -> None:
    download_kaggle()
    download_zenodo()


if __name__ == "__main__":
    main()
