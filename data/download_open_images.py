"""Download the Open Images (OID train) images listed in a split JSON from the public S3 bucket.

usage: python data/download_open_images.py [--data-root $PAL_DATA_ROOT] [--workers 4]
Images go to <root>/open_images/images/<image_id>.jpg; existing files are skipped (resumable).
"""
import argparse, json, os
from concurrent import futures
from pathlib import Path

import boto3, botocore


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=os.environ.get("PAL_DATA_ROOT"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    oi = a.data_root / "open_images"
    img_dir = oi / "images"; img_dir.mkdir(parents=True, exist_ok=True)
    data = json.load(open(oi / "single_label_top50.json"))
    ids = sorted({r["image_id"] for recs in data.values() for r in recs})
    todo = [i for i in ids if not (img_dir / f"{i}.jpg").exists()]
    print(f"{len(ids)} images, {len(todo)} to fetch", flush=True)
    bucket = boto3.resource("s3", config=botocore.config.Config(signature_version=botocore.UNSIGNED,
                                                                max_pool_connections=a.workers)).Bucket("open-images-dataset")

    def get(i):
        dst = img_dir / f"{i}.jpg"; tmp = dst.with_suffix(".part")
        try:
            bucket.download_file(f"train/{i}.jpg", str(tmp)); tmp.rename(dst); return None
        except Exception as e:  # noqa: BLE001
            return f"{i}: {e}"

    with futures.ThreadPoolExecutor(a.workers) as ex:
        errs = [e for e in ex.map(get, todo) if e]
    print(f"done; {len(errs)} failures", *errs[:20], sep="\n")


if __name__ == "__main__":
    main()
