"""Export the per-split sample IDs of an extracted-feature dataset.

Writes ``data/splits/<dataset>_split_ids.csv`` with columns ``split,sample_id,label``
(rows in the order they are stored in the feature files) and prints a SHA-256 checksum of
the ordered ``split:sample_id`` list so a later re-extraction can be verified.

Text datasets: reads ``<features_root>/<ds>/electra/preprocessed/{train,val,test}.h5``.
Image datasets: reads the single DINOv3 HDF5 (``splits`` / ``sample_ids`` or ``file_names``).

The features root comes from ``--features-root`` or the ``PAL_FEATURES_ROOT`` env var.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path

import h5py
import numpy as np

TEXT = {"imdb", "20news", "ag_news", "yelp"}
IMAGE_H5 = {
    "rsna": "rsna/dinov3/rsna_dinov3_features.h5",
    "butterfly": "butterfly/dinov3/butterfly_dinov3_features.h5",
    "coco": "coco/dinov3/coco_dinov3_features.h5",
    "open_images": "open_images/dinov3/open_images_dinov3_features.h5",
}


def _dec(a):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def rows_for(ds: str, root: Path):
    if ds in TEXT:
        for split in ("train", "val", "test"):
            with h5py.File(root / ds / "electra" / "preprocessed" / f"{split}.h5", "r") as hf:
                ids, y = hf["sample_ids"][:], hf["targets"][:]
            for i, t in zip(ids, y):
                yield split, str(int(i)), int(t)
    else:
        with h5py.File(root / IMAGE_H5[ds], "r") as hf:
            splits = _dec(hf["splits"][:])
            if "file_names" in hf:
                ids = _dec(hf["file_names"][:])
            else:
                ids = _dec(hf["sample_ids"][:])
            y = hf["targets"][:]
        for s, i, t in zip(splits, ids, y):
            yield s, i, int(t)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=sorted(TEXT | set(IMAGE_H5)))
    p.add_argument("--features-root", type=Path,
                   default=os.environ.get("PAL_FEATURES_ROOT"))
    p.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "splits")
    a = p.parse_args()
    if a.features_root is None:
        raise SystemExit("set --features-root or PAL_FEATURES_ROOT")
    rows = list(rows_for(a.dataset, a.features_root))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"{a.dataset}_split_ids.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "sample_id", "label"])
        w.writerows(rows)
    h = hashlib.sha256("\n".join(f"{s}:{i}" for s, i, _ in rows).encode()).hexdigest()
    counts = {s: sum(r[0] == s for r in rows) for s in ("train", "val", "test")}
    print(f"{a.dataset}: wrote {out} rows={len(rows)} counts={counts} sha256={h}")


if __name__ == "__main__":
    main()
