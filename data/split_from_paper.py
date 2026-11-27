"""Rebuild the single-label MS COCO and Open Images tasks (paper Appendix A.6, Tables 10-11).

Writes, for each dataset,
  * ``data/splits/<name>_split.csv``  (committed): ``split,image_id,label`` in storage order
  * ``<root>/<dataset dir>/<split json>``: the JSON consumed by the feature-extraction scripts
    (``coco/single_label_top50_no_person.json`` / ``open_images/single_label_top50.json``)

Raw data are read from ``--data-root`` (default: ``$PAL_DATA_ROOT``):
  coco/annotations/instances_{train,val}2017.json
  open_images/oidv6-train-annotations-bbox.csv
  open_images/oidv7-class-descriptions-boxable.csv

MS COCO (membership reproduces the paper exactly; see data/README.md)
  1. Labels per image = categories of its instance annotations (train2017 / val2017).
  2. Drop "person"; the 50 most frequent remaining labels (image counts on train2017) are the
     classes of Table 10.
  3. Keep images with exactly ONE of those 50 labels (other, non-top-50 labels are allowed).
     train2017 -> 41,777 images (per-class totals == Table 10), val2017 -> 1,759 images.
  4. Within train2017, per class: val = round(0.25 * n) images (Python round), rest train.
     This matches every Table 10 count, but the original random assignment/order could not be
     recovered, so the partition here is a fresh seeded one (``--seed``).
  Splits: "train" (31,335) and "val" (10,442) from train2017 = Table 1 support / query sets;
  "test" (1,759, val2017) is unused by Table 1.

Open Images (paper recipe with a fixed seed; the original random sample is not recoverable)
  1. Labels per image = distinct bbox labels in oidv6-train-annotations-bbox.csv (OID train).
     Image-level labels were not used: they include hierarchy parents (e.g. every Duck image is
     also labelled Bird, and both are classes), which leaves only 164 Duck images.
  2. Keep images with exactly ONE of the 50 classes of Table 11a (the Table 11b labels and any
     other label may co-occur).
  3. Per class (sorted image ids), draw 600 train + 200 test images with
     ``np.random.default_rng(seed)``; then shuffle each split with the same generator.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SPLITS_DIR = Path(__file__).parent / "splits"

OI_CLASSES = [
    "Beer", "Bench", "Bicycle", "Bird", "Boat", "Book", "Bottle", "Bus", "Butterfly", "Cake",
    "Camera", "Car", "Castle", "Cat", "Chair", "Coffee cup", "Computer monitor", "Dog", "Drum",
    "Duck", "Fish", "Fixed-wing aircraft", "Flag", "Flowerpot", "Football", "Guitar", "Helmet",
    "Horse", "Houseplant", "Laptop", "Microphone", "Mobile phone", "Motorcycle", "Palm tree",
    "Picture frame", "Poster", "Rose", "Salad", "Sculpture", "Shelf", "Stairs", "Street light",
    "Swimming pool", "Table", "Tent", "Toy", "Train", "Truck", "Van", "Wine glass",
]
# Table 11b as printed (78 names; the caption says 66).  Listed for documentation: these labels
# are excluded from the top-50 ranking and are allowed to co-occur with the class label.
OI_IGNORED = [
    "Man", "Woman", "Girl", "Boy", "Person", "Human face", "Human body", "Human arm", "Human hair",
    "Human head", "Human leg", "Human mouth", "Human eye", "Human nose", "Human hand",
    "Human foot", "Human ear", "Human beard", "Clothing", "Footwear", "Suit", "Dress", "Jeans",
    "Hat", "Shirt", "Shorts", "Glove", "Coat", "Sock", "Tie", "Swimwear", "Trousers", "Scarf",
    "Fashion accessory", "Sunglasses", "Glasses", "Mammal", "Land vehicle", "Vehicle",
    "Furniture", "Animal", "Plant", "Tree", "Flower", "Food", "Drink", "Building", "House",
    "Tower", "Skyscraper", "Wheel", "Tire", "Sports equipment", "Auto part", "Tableware",
    "Musical instrument", "Insect", "Bicycle wheel", "Vehicle registration plate", "Jacket",
    "Sports uniform", "Goggles", "Window", "Door", "Snack", "Fast food", "Baked goods", "Dessert",
    "Fruit", "Vegetable", "Bicycle helmet", "Wine", "Sun hat", "Dairy Product", "Ball (Object)",
    "Bookcase", "Desk", "Office building",
]


def _write(name: str, records: dict[str, list[dict]], json_path: Path, id_key: str) -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = SPLITS_DIR / f"{name}_split.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "image_id", "label"])
        for split, recs in records.items():
            w.writerows((split, r[id_key], r["label"]) for r in recs)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(records, f)
    counts = {k: len(v) for k, v in records.items()}
    print(f"[{name}] {counts} -> {csv_path} , {json_path}")


# ---------------------------------------------------------------------------
# MS COCO
# ---------------------------------------------------------------------------

def _coco_labels(path: Path):
    with open(path) as f:
        d = json.load(f)
    cats = {c["id"]: c["name"] for c in d["categories"]}
    files = {im["id"]: im["file_name"] for im in d["images"]}
    labels: dict[int, set] = defaultdict(set)
    for a in d["annotations"]:
        labels[a["image_id"]].add(cats[a["category_id"]])
    return labels, files, {v: k for k, v in cats.items()}


def build_coco(root: Path, seed: int) -> None:
    coco = root / "coco"
    tr_labels, tr_files, name2id = _coco_labels(coco / "annotations" / "instances_train2017.json")
    va_labels, va_files, _ = _coco_labels(coco / "annotations" / "instances_val2017.json")

    freq = Counter(c for s in tr_labels.values() for c in s - {"person"})
    top = {c for c, _ in freq.most_common(50)}

    def single(labels):
        out = {}
        for iid in sorted(labels):
            hit = (labels[iid] - {"person"}) & top
            if len(hit) == 1:
                out[iid] = next(iter(hit))
        return out

    tr, va = single(tr_labels), single(va_labels)
    rec = lambda iid, lab, files: {"file_name": files[iid], "label": lab,
                                   "label_id": name2id[lab], "image_id": iid}
    rng = np.random.default_rng(seed)
    per_class = defaultdict(list)
    for iid, lab in tr.items():
        per_class[lab].append(iid)
    train, val = [], []
    for lab in sorted(per_class):
        ids = [per_class[lab][k] for k in rng.permutation(len(per_class[lab]))]
        n_val = round(0.25 * len(ids))
        val += [rec(i, lab, tr_files) for i in ids[:n_val]]
        train += [rec(i, lab, tr_files) for i in ids[n_val:]]
    train = [train[k] for k in rng.permutation(len(train))]
    val = [val[k] for k in rng.permutation(len(val))]
    test = [rec(i, lab, va_files) for i, lab in va.items()]
    assert (len(train), len(val), len(test)) == (31335, 10442, 1759), (len(train), len(val), len(test))
    _write("coco", {"train": train, "val": val, "test": test},
           coco / "single_label_top50_no_person.json", "image_id")


# ---------------------------------------------------------------------------
# Open Images
# ---------------------------------------------------------------------------

def build_open_images(root: Path, seed: int, n_train: int = 600, n_test: int = 200) -> None:
    import pandas as pd

    oi = root / "open_images"
    cd = pd.read_csv(oi / "oidv7-class-descriptions-boxable.csv")
    cd.columns = ["mid", "name"]
    n2m = dict(zip(cd.name, cd.mid))
    missing = [c for c in OI_CLASSES if c not in n2m]
    assert not missing, missing
    m2n = {n2m[c]: c for c in OI_CLASSES}

    bb = pd.read_csv(oi / "oidv6-train-annotations-bbox.csv", usecols=["ImageID", "LabelName"])
    bb = bb[bb.LabelName.isin(m2n)].drop_duplicates()
    k = bb.groupby("ImageID").LabelName.nunique()
    bb = bb[bb.ImageID.isin(k[k == 1].index)]

    class_names = sorted(OI_CLASSES)
    rng = np.random.default_rng(seed)
    train, test = [], []
    for name in class_names:
        ids = np.sort(bb.loc[bb.LabelName == n2m[name], "ImageID"].to_numpy())
        assert len(ids) >= n_train + n_test, (name, len(ids))
        pick = ids[rng.permutation(len(ids))[: n_train + n_test]]
        recs = [{"image_id": str(i), "file_name": f"{i}.jpg", "label_id": n2m[name],
                 "label": name, "label_idx": class_names.index(name)} for i in pick]
        train += recs[:n_train]
        test += recs[n_train:]
    train = [train[j] for j in rng.permutation(len(train))]
    test = [test[j] for j in rng.permutation(len(test))]
    _write("open_images", {"train": train, "test": test},
           oi / "single_label_top50.json", "image_id")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", choices=["coco", "open_images"])
    p.add_argument("--data-root", type=Path, default=os.environ.get("PAL_DATA_ROOT"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.data_root is None:
        raise SystemExit("set --data-root or PAL_DATA_ROOT")
    for ds in a.datasets:
        (build_coco if ds == "coco" else build_open_images)(a.data_root, a.seed)


if __name__ == "__main__":
    main()
