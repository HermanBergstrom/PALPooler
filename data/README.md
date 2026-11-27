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
| MS COCO | COCO 2017 (`train2017`, `val2017`, `instances_*2017.json`) | see `data/split_from_paper.py` and Appendix A.6 | object crop = union of the label's boxes, expanded to a square |
| Open Images | Open Images V6 train bbox annotations (`oidv6-train-annotations-bbox.csv`) | see `data/split_from_paper.py` and Appendix A.6 / Table 11 | object crop as for COCO |

## Rebuild record

Results of the November 2026 rebuild (checksums, exactness checks) are added below per dataset
as they complete.
