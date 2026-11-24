"""Fetch benchmark assets with checksum verification.

  python -m evaluation.download osnet      OSNet-x1.0 MSMT17 weights (11 MB) -> models/
  python -m evaluation.download market     Market-1501 test+query split (153 MB) -> datasets/

COCO128 for the detection benchmark is downloaded automatically by Ultralytics.
Market-1501 is licensed for academic research; it is not redistributed with this
project and datasets/ is git-ignored.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

from core.config import ROOT
from services.correlation.osnet import WEIGHTS, WEIGHTS_SHA256, WEIGHTS_URL

MARKET_URL = "https://huggingface.co/datasets/aveocr/Market-1501-v15.09.15.zip/resolve/main/Market-1501-v15.09.15.zip"
MARKET_ZIP = ROOT / "datasets" / "market1501_dl" / "Market-1501-v15.09.15.zip"
MARKET_EXPECTED = {"query": 3368, "bounding_box_test": 19732}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def osnet() -> None:
    if not WEIGHTS.is_file():
        _fetch(WEIGHTS_URL, WEIGHTS)
    digest = _sha256(WEIGHTS)
    if digest != WEIGHTS_SHA256:
        WEIGHTS.unlink()
        raise SystemExit(f"Checksum mismatch ({digest}); file removed.")
    print("OSNet weights verified:", WEIGHTS)


def market() -> None:
    if not MARKET_ZIP.is_file():
        _fetch(MARKET_URL, MARKET_ZIP)
    with zipfile.ZipFile(MARKET_ZIP) as z:
        names = z.namelist()
        if any(n.startswith("/") or ".." in n for n in names):
            raise SystemExit("Archive contains unsafe paths; refusing to extract.")
        members = [n for n in names if n.endswith(".jpg") and n.split("/")[1:2] in (["query"], ["bounding_box_test"])]
        counts = {k: sum(1 for n in members if n.split("/")[1] == k) for k in MARKET_EXPECTED}
        if counts != MARKET_EXPECTED:
            raise SystemExit(f"Unexpected archive contents {counts}; expected {MARKET_EXPECTED}.")
        z.extractall(ROOT / "datasets", members=members)
    print("Market-1501 extracted and verified:", counts)


def panns_weights() -> None:
    from services.forensics import panns as P

    if not P.WEIGHTS.is_file():
        _fetch(P.WEIGHTS_URL, P.WEIGHTS)
    if _sha256(P.WEIGHTS) != P.WEIGHTS_SHA256:
        P.WEIGHTS.unlink()
        raise SystemExit("PANNs checksum mismatch; file removed.")
    if not P.LABELS.is_file():
        _fetch(P.LABELS_URL, P.LABELS)
    print("PANNs CNN14 weights verified:", P.WEIGHTS)


if __name__ == "__main__":
    targets = sys.argv[1:] or ["osnet", "market", "panns"]
    for t in targets:
        {"osnet": osnet, "market": market, "panns": panns_weights}[t]()
