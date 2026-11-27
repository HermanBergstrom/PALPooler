# Datasets and feature extraction

This file records how the frozen-backbone features used by PALPooling were built, so they can be
rebuilt from scratch. Paths below are relative to two configurable roots:

- `$PAL_DATA_ROOT`: raw datasets (images, CSV/JSON files)
- `$PAL_FEATURES_ROOT`: extracted features (`<dataset>/<backbone>/<dataset>_<backbone>_features.h5`)

`pal_pooling/config.py` holds the default locations used on our machines.

Per-split sample-ID lists are in `data/splits/<dataset>_split_ids.csv` (`split,sample_id,label`,
in storage order). `data/export_split_ids.py` regenerates them from the feature files and prints a
SHA-256 of the ordered `split:sample_id` list (recorded below) for verification.

## Backbones

| Modality | Model id (HuggingFace) | Input | Output stored |
|---|---|---|---|
| image | `facebook/dinov3-vitb16-pretrain-lvd1689m` | RGB, `Resize(256, bicubic)` → `CenterCrop(256)`, ImageNet mean/std | CLS `[768]` + 16×16 = 256 patch tokens `[256, 768]`, float16 |
| text | `google/electra-base-discriminator` | `padding="max_length"`, truncation, `max_length=512` (AG News: 256) | CLS `[768]`, token embeddings `[L, 768]` float16, `token_ids`, `attention_masks`, `token_to_word` |

Text extraction arguments (all four text datasets): `--batch-size 64 --device cuda --token-embeddings`
(Yelp additionally `--max-samples 100000`, sampling seed 42).

## Text datasets

All four share the same split procedure (`preprocess_<ds>_dataset`): stratified
`train_test_split` with `random_state=42`, ratios train/val/test = 0.5 / 0.1 / 0.4 (the test split
is drawn first, then val from the remainder). PALPooling uses `train` as support and `test` as query.

| Dataset | Source | Filtering / sampling | N (train/val/test) |
|---|---|---|---|
| IMDB | `IMDB_Dataset.csv` (50k-review CSV, columns `review,sentiment`) | none; label = sentiment (2 classes) | 50,000 total |
| 20 Newsgroups | `sklearn.datasets.fetch_20newsgroups(subset="all", remove=("headers","footers","quotes"), shuffle=True, random_state=42)` | none (20 classes) | 18,846 total |
| AG News | `train.csv` + `test.csv` (AG News classification CSVs, 120,000 + 7,600) concatenated, then re-split as above | none (4 classes) | 127,600 total |
| Yelp | Yelp Open Dataset, `yelp_academic_dataset_review.json` | label = stars 1–5 (5 classes); 100,000 reviews sampled with `random.Random(42).shuffle` over line indices, first 100k kept, sorted; `sample_id` = line index in the JSON | 49,999 / 10,001 / 40,000 |

Table 1 sizes: Yelp uses 6,000 (20%) / 30,000 (100%) train reviews and 10,000 test reviews; the
other text datasets use the full train / test splits (20% = random subsample of train per seed).

## Image datasets

| Dataset | Source | Split | Notes |
|---|---|---|---|
| Pneumonia (RSNA) | RSNA Pneumonia Detection Challenge, `stage_2_train_labels.csv` + `stage_2_train_images/*.dcm` | one label per patient (max over annotations, 2 classes); 80/20 train/test with `np.random.RandomState(42)` | `sample_id` = patientId |
| Butterflies | Kaggle "Butterfly Image Classification" `Training_set.csv` (75 classes) | 80/20 train/test with `np.random.RandomState(42)` | `sample_id` = filename |
| MS COCO | COCO 2017 (`train2017`, `val2017`, `instances_*2017.json`) | see below and `data/split_from_paper.py` | object crop = union of the label's boxes, expanded to a square |
| Open Images | OID train images (S3 bucket `open-images-dataset`), `oidv6-train-annotations-bbox.csv`, `oidv7-class-descriptions-boxable.csv` | see below and `data/split_from_paper.py` | object crop as for COCO; `sample_id` = OID ImageID |

All image datasets: one HDF5 per dataset with `cls_embeddings`, `patch_embeddings`, `targets`,
`sample_ids`, `splits`, `file_names`, `crop_boxes`; `class_names` attribute sorted alphabetically.

### MS COCO single-label task (Appendix A.6, Table 10)

1. Labels of an image = categories of its instance annotations.
2. Drop `person`; the 50 most frequent remaining categories (image counts on train2017) are the
   Table 10 classes.
3. Keep images with exactly one of these 50 categories (other categories may co-occur).
   train2017 gives 41,777 images and every per-class total equals Table 10 (Train + Test);
   val2017 gives 1,759 images.
4. train2017 images are split per class into `train` / `val` with `val = round(0.25 n)`
   (Python rounding), which reproduces every per-class count in Table 10.
   Table 1 uses `train` (31,335) as support and `val` (10,442) as query; the 1,759 val2017
   images (`test`) are not used. Table 10's "Train/Test" columns are these `train`/`val` splits.

The membership and per-class counts above are exact. The original random train/val assignment
could not be recovered: 32 images shown in stored visualisations (positions and image ids in
`data/splits/coco_paper_anchors.json`) are not reproduced by common seeded recipes.
`split_from_paper.py coco` therefore writes a fresh seeded partition (`--seed 42`) with the same
per-class counts (`data/splits/coco_split.csv`); the rebuilt features, Table 1 COCO row and the
ablations all use this partition.

### Open Images single-label task (Appendix A.6, Table 11)

1. Single-label according to bounding-box annotations: the labels of an image are the distinct
   bounding-box labels in `oidv6-train-annotations-bbox.csv` (OID train split; class names from
   the v7 boxable class list, e.g. "Fixed-wing aircraft").
2. Keep images with exactly one of the 50 Table 11a classes. Labels in Table 11b (78 names as
   printed) and any other label may co-occur.
   Image-level labels are not used: they include hierarchy parents (e.g. Duck images are also
   labelled Bird, itself a class), which leaves only 164 Duck images.
3. Per class, sample 600 train + 200 test images with `np.random.default_rng(42)` (30,000 / 10,000).

The original random sample is not recoverable; `data/splits/open_images_split.csv` is the
rebuilt split used for the rebuilt features.

## Rebuild record

Checksums are SHA-256 of the newline-joined `split:sample_id` list in storage order
(`data/export_split_ids.py`).

| Dataset | Split sizes (train / val / test) | SHA-256 | Notes |
|---|---|---|---|
| Butterflies | 5,200 / 0 / 1,299 | `6e165559c91ee4e83fe46da31cbbaa4c10e10c4c11235a39d6f9740c5c9c5f1c` | original features; 100 re-extracted images have cosine 1.000000 to the stored ones |
| Pneumonia (RSNA) | 21,348 / 0 / 5,336 | `532c747989de798dca2519c3814e55998cfb4f8f0056405db56515c982319281` | re-extracted |
| MS COCO (rebuilt partition) | 31,335 / 10,442 / 1,759 | `e75977f2b4df154dbc2aa9340a9477c2dd09195364da542ba77fafb081305aac` | exact membership, fresh seeded train/val partition (seed 42) |
| Open Images (rebuilt split) | 30,000 / 0 / 10,000 | `59894ffeafbbd27de320c1d39a4d136404ce6c54739620f42e14cbc04b80142f` | new seeded sample (seed 42), bbox-label rule |
| 20 Newsgroups | 9,422 / 1,885 / 7,539 | `24e73ac697c39f186484d0bf063c4ba6a839d0efce89a30cb544038b2150f713` | re-extracted |
| IMDB | 24,999 / 5,001 / 20,000 | `1000a2e57eaddb493a3a7ec85ce017ec0935c2532f26c72ff8ee6fc0ce5e2182` | re-extracted |
| Yelp | 49,999 / 10,001 / 40,000 | `6e427cb11a529d94d1f6ef5d83dd496ef917207a18da8f9339c4dd1bfc0e2683` | re-extracted; `sample_id` = line index in the review JSON |
| AG News | 63,799 / 12,761 / 51,040 | `a1019682946f31e7936e0018bc9312cada83e31cdc086dfa3bbeff835f3f7d62` | re-extracted |
