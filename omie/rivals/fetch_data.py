"""Fetch the original datasets, published forecasts and hyperparameter files.

Cached under data/omie/rivals/ (git-ignored). Resumable: existing files are kept.
Sources: Zenodo record 4624805 (datasets) and epftoolbox pinned commit.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASETS, FORECASTS, HYPERPARAMS

COMMIT = "47d6e0629f65ebd19d3c12cb5689dbad0c2ea078"
BASE_RAW = f"https://raw.githubusercontent.com/jeslago/epftoolbox/{COMMIT}"
HEADERS = {"User-Agent": "omie-rivals-reproduction/0.1"}

FILES = [
    ("https://zenodo.org/records/4624805/files/BE.csv", DATASETS / "BE.csv"),
    (f"{BASE_RAW}/forecasts/Forecasts_BE_DNN_LEAR_ensembles.csv", FORECASTS / "Forecasts_BE_DNN_LEAR_ensembles.csv"),
    (
        f"{BASE_RAW}/examples/experimental_files/DNN_hyperparameters_nl2_datBE_YT2_SF_CW4_1",
        HYPERPARAMS / "DNN_hyperparameters_nl2_datBE_YT2_SF_CW4_1",
    ),
    (
        f"{BASE_RAW}/examples/experimental_files/DNN_hyperparameters_nl2_datBE_YT2_SF_DA_CW4_1",
        HYPERPARAMS / "DNN_hyperparameters_nl2_datBE_YT2_SF_DA_CW4_1",
    ),
    (
        f"{BASE_RAW}/examples/experimental_files/DNN_hyperparameters_nl2_datBE_YT2_SF_SF_CW4_1",
        HYPERPARAMS / "DNN_hyperparameters_nl2_datBE_YT2_SF_SF_CW4_1",
    ),
    (
        f"{BASE_RAW}/examples/experimental_files/DNN_hyperparameters_nl2_datBE_YT2_SF_SF_DA_CW4_1",
        HYPERPARAMS / "DNN_hyperparameters_nl2_datBE_YT2_SF_SF_DA_CW4_1",
    ),
]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"cached {dest}")
        return
    for attempt in range(5):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=(15, 120)) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        if chunk:
                            f.write(chunk)
                tmp.replace(dest)
            print(f"downloaded {dest} ({dest.stat().st_size} bytes)")
            return
        except Exception as exc:  # noqa: BLE001
            print(f"attempt {attempt + 1} failed for {url}: {exc}")
            time.sleep(2**attempt)
    raise RuntimeError(f"failed to download {url}")


def main() -> None:
    for url, dest in FILES:
        download(url, dest)


if __name__ == "__main__":
    main()
