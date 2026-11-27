"""PALPooling ablations requested in the TMLR review.

Three experiments plus a summary command, all run on the unimodal PALPooling
setup of Table 1 (same datasets, sizes, seeds and hyperparameters):

``scoring``
    Swap the pseudo-attention-label scoring function s(.) and report downstream
    accuracy.  Default methods: js_div (paper), entropy, max_prob,
    correct_class_prob.  Any method accepted by ``--weight-method`` works.

``sensitivity``
    One-at-a-time sweep of a PALPooling hyperparameter around the Table 1
    default: ``temperature`` (tau), ``ridge_alpha`` (lambda) or
    ``max_query_rows`` (q_max).

``backprop``
    Learnable-pooling baseline with exactly PALPooling's parameterisation
    (one scoring vector theta in R^D, weights = softmax(X theta), theta = 0 at
    init, i.e. mean pooling) trained end-to-end by backpropagating through a
    frozen TabICL, instead of by ridge regression on pseudo-labels.  The PCA +
    standardisation + outlier clipping that TabICLClassifier applies at
    evaluation time is reproduced inside the graph, so training and evaluation
    see the same input distribution.  Early stopping uses a held-out split of
    the *training* set (never the test set).  With ``--with-pal`` the PAL
    pooler is fit in the same process, so fit time and peak GPU memory are
    directly comparable.

``summarize``
    Aggregate all result files into a mean +- std table (markdown + CSV).

Every condition is evaluated like Table 1: pool train and test with the fitted
pooler, fit PCA(128) on the pooled train set, TabICLClassifier(n_estimators=1)
with the full training set as support, accuracy on the test set.  For PAL the
reported stage is the one with the best validation accuracy, and fit time is
cumulative up to that stage (as in ``plotting/make_*_latex_table.py``).

Results are written to ``<output-dir>/<experiment>/<dataset>_<size>/seed_<s>.json``
and saved after every condition; re-running skips conditions already present.

Usage
-----
    # scoring-function ablation (20% training data, 5 seeds, all 8 datasets)
    python pal_pooling/ablations.py scoring --sizes n02

    # one dataset, extra methods
    python pal_pooling/ablations.py scoring --datasets rsna \\
        --methods js_div entropy max_prob correct_class_prob kl_div tvd

    # hyperparameter sensitivity
    python pal_pooling/ablations.py sensitivity --param ridge_alpha --datasets rsna imdb
    python pal_pooling/ablations.py sensitivity --param temperature --values 0.25 0.5 1 2

    # backprop baseline + PAL under identical hardware settings (for timing)
    python pal_pooling/ablations.py backprop --datasets rsna --with-pal --device cuda

    # tables
    python pal_pooling/ablations.py summarize
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import dataclasses
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from tabicl import TabICLClassifier

from pal_pooling.config import (
    AG_NEWS_DATASET_PATH,
    BUTTERFLY_DATASET_PATH,
    COCO_DATASET_PATH,
    FEATURES_DIR,
    IMDB_DATASET_PATH,
    OPEN_IMAGES_DATASET_PATH,
    RSNA_DATASET_PATH,
    TWENTY_NEWS_DATASET_PATH,
    YELP_DATASET_PATH,
    DatasetConfig,
    ImagePALConfig,
    TextPALConfig,
)
from pal_pooling.data_loading import _load_features
from pal_pooling.pal_pooler import IterativePALPooler
from pal_pooling.tabicl_gpu_adapter import TabICLGPUAdapter


# ===========================================================================
# Table 1 presets (verified against the stored results.json args)
# ===========================================================================

CLS_TOKEN_ID = 101  # ELECTRA uses the BERT vocabulary

# device = the --device each Table 1 run used.  "cpu" selects the plain
# TabICLClassifier + CPU sklearn Ridge path; "cuda" selects TabICLGPUAdapter +
# GPU Ridge.  TabICL itself runs on the GPU in both cases.
DATASETS: dict[str, dict] = {
    "rsna":        dict(modality="image", path=RSNA_DATASET_PATH,        device="cpu"),
    "butterfly":   dict(modality="image", path=BUTTERFLY_DATASET_PATH,   device="cpu"),
    "coco":        dict(modality="image", path=COCO_DATASET_PATH,        device="cpu"),
    "open-images": dict(modality="image", path=OPEN_IMAGES_DATASET_PATH, device="cpu"),
    "imdb":        dict(modality="text",  path=IMDB_DATASET_PATH,        device="cuda"),
    "20news":      dict(modality="text",  path=TWENTY_NEWS_DATASET_PATH, device="cuda"),
    "ag_news":     dict(modality="text",  path=AG_NEWS_DATASET_PATH,     device="cpu"),
    "yelp":        dict(modality="text",  path=YELP_DATASET_PATH,        device="cpu",
                        n_train={"n02": 6000, "nfull": 30000}, n_test=10000),
}
SIZES = {"n02": 0.2, "nfull": None}

# Table 1 PALPooling hyperparameters.  model_selection is "validation_accuracy"
# here; the Table 1 runs used "last_iteration" and picked the best-val stage in
# the table script, which is the same computation (stage fitting is identical).
PAL_COMMON = dict(
    weight_method="js_div",
    ridge_alpha=[1e4],
    normalize_features=False,
    batch_size=1000,
    max_query_rows=500_000,
    use_random_subsampling=True,
    gpu_ridge=True,
    tabicl_n_estimators=1,
    tabicl_pca_dim=128,
    train_val_fraction=0.5,
    model_selection="validation_accuracy",
)
PAL_IMAGE = dict(temperature=[0.5], patch_size=16, patch_group_sizes=[16, 4, 1])
PAL_TEXT = dict(temperature=[1.0], text_group_modes=["none", "none", "none"],
                length_importance_weight_basis="full_length")

SENSITIVITY_GRIDS = {
    "temperature":    [0.25, 0.5, 1.0, 2.0, 4.0],
    "ridge_alpha":    [1e2, 1e3, 1e4, 1e5, 1e6],
    "max_query_rows": [50_000, 100_000, 250_000, 500_000, 1_000_000],
}


def make_pal_cfg(modality: str, **overrides):
    """Table 1 PAL config for *modality*, with optional field overrides."""
    cls = ImagePALConfig if modality == "image" else TextPALConfig
    values = {**PAL_COMMON, **(PAL_IMAGE if modality == "image" else PAL_TEXT), **overrides}
    allowed = {f.name for f in dataclasses.fields(cls)}
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} field(s): {sorted(unknown)}")
    return cls(**{k: v for k, v in values.items() if k in allowed})


# ===========================================================================
# Utilities
# ===========================================================================

def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _Measure:
    """Wall time and peak GPU memory of a code block."""
    wall_s: float = float("nan")
    peak_gpu_mem_gb: Optional[float] = None


@contextlib.contextmanager
def measure():
    m = _Measure()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        yield m
    finally:
        if cuda:
            torch.cuda.synchronize()
            m.peak_gpu_mem_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        m.wall_s = round(time.perf_counter() - t0, 2)


def _acc_auroc(clf, proba: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    classes = np.asarray(clf.classes_)
    acc = float((classes[np.argmax(proba, axis=1)] == y).mean())
    try:
        if proba.shape[1] == 2:
            auroc = float(roc_auc_score(y, proba[:, 1]))
        else:
            auroc = float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes))
    except ValueError:
        auroc = float("nan")
    return acc, auroc


def tabicl_eval(sup, y_sup, qry, y_qry, seed: int, n_estimators: int = 1) -> tuple[float, float]:
    clf = TabICLClassifier(n_estimators=n_estimators, random_state=seed)
    clf.fit(sup, y_sup)
    return _acc_auroc(clf, clf.predict_proba(qry), y_qry)


def pca_tabicl_eval(train_feat, y_train, test_feat, y_test, seed: int,
                    pca_dim: int = 128, n_estimators: int = 1) -> tuple[float, float]:
    """Table 1 evaluation: PCA fit on the pooled train set → TabICL."""
    n_comp = min(pca_dim, train_feat.shape[0], train_feat.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    sup = pca.fit_transform(train_feat).astype(np.float32)
    qry = pca.transform(test_feat).astype(np.float32)
    return tabicl_eval(sup, y_train, qry, y_test, seed, n_estimators)


def _nan_to_none(x):
    if isinstance(x, float) and np.isnan(x):
        return None
    return x


# ===========================================================================
# Data
# ===========================================================================

@dataclasses.dataclass
class Data:
    modality: str
    train_x: np.ndarray            # image [N, P, D] patches | text [N, T, D] tokens
    train_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    cls_train: Optional[np.ndarray] = None
    cls_test: Optional[np.ndarray] = None
    train_ids: Optional[np.ndarray] = None    # text only
    train_attn: Optional[np.ndarray] = None
    test_ids: Optional[np.ndarray] = None
    test_attn: Optional[np.ndarray] = None

    @property
    def train_valid(self) -> Optional[np.ndarray]:
        """Text tokens PAL pools over: not [CLS], not padding."""
        return None if self.train_ids is None else _valid_tokens(self.train_ids)

    @property
    def test_valid(self) -> Optional[np.ndarray]:
        return None if self.test_ids is None else _valid_tokens(self.test_ids)


def _valid_tokens(ids: np.ndarray) -> np.ndarray:
    valid = (ids != 0) & (ids != CLS_TOKEN_ID)
    empty = ~valid.any(axis=1)
    valid[empty, 0] = True       # guard: never leave a row with no valid position
    return valid


def load_data(dataset: str, size: str, seed: int, features_dir: Path,
              dataset_path: Optional[Path]) -> Data:
    spec = DATASETS[dataset]
    n_train = spec.get("n_train", SIZES)[size] if "n_train" in spec else SIZES[size]
    ds_cfg = DatasetConfig(
        dataset=dataset,
        backbone="dinov3" if spec["modality"] == "image" else "electra",
        features_dir=features_dir,
        dataset_path=dataset_path or spec["path"],
        n_train=n_train,
        n_test=spec.get("n_test"),
        n_val=None,
        n_sample=0,
        balance_train=False,
        balance_test=False,
    )
    (train_x, train_y, test_x, test_y, cls_train, cls_test,
     _idx_to_class, _tr_idx, _te_idx, extra) = _load_features(dataset_cfg=ds_cfg, seed=seed)
    data = Data(
        modality=spec["modality"],
        train_x=train_x, train_y=np.asarray(train_y), test_x=test_x, test_y=np.asarray(test_y),
        cls_train=cls_train, cls_test=cls_test,
    )
    if data.modality == "text":
        data.train_ids = np.asarray(extra["train_token_ids"])
        data.train_attn = np.asarray(extra["train_attention_mask"])
        data.test_ids = np.asarray(extra["test_token_ids"])
        data.test_attn = np.asarray(extra["test_attention_mask"])
    print(f"[data] {dataset}/{size} seed={seed}: train={train_x.shape} test={test_x.shape} "
          f"classes={len(np.unique(data.train_y))}")
    return data


def _mean_pool(x: np.ndarray, valid: Optional[np.ndarray]) -> np.ndarray:
    if valid is None:
        return x.astype(np.float32).mean(axis=1)
    w = valid.astype(np.float32)
    return (np.einsum("np,npd->nd", w, x.astype(np.float32))
            / w.sum(axis=1, keepdims=True).clip(min=1))


def run_baselines(data: Data, seed: int) -> dict:
    out = {}
    acc, auroc = pca_tabicl_eval(_mean_pool(data.train_x, data.train_valid), data.train_y,
                                 _mean_pool(data.test_x, data.test_valid), data.test_y, seed)
    out["mean_pool"] = {"test_acc": acc, "test_auroc": _nan_to_none(auroc)}
    if data.cls_train is not None and data.cls_test is not None:
        acc, auroc = pca_tabicl_eval(data.cls_train, data.train_y, data.cls_test, data.test_y, seed)
        out["cls_token"] = {"test_acc": acc, "test_auroc": _nan_to_none(auroc)}
    print("[baselines] " + "  ".join(f"{k}={v['test_acc']:.4f}" for k, v in out.items()))
    return out


# ===========================================================================
# PALPooling
# ===========================================================================

def run_pal(data: Data, cfg, seed: int, device: str, verbose: bool = False) -> dict:
    """Fit IterativePALPooler and evaluate every stage on the test set."""
    _set_seeds(seed)
    use_cuda = device == "cuda" and torch.cuda.is_available()
    if use_cuda:
        tabicl = TabICLGPUAdapter(n_estimators=cfg.tabicl_n_estimators, random_state=seed)
        ridge_dev = "cuda" if cfg.gpu_ridge else ""
    else:
        tabicl = TabICLClassifier(n_estimators=cfg.tabicl_n_estimators, random_state=seed)
        ridge_dev = ""
    pooler = IterativePALPooler(tabicl=tabicl, refinement_cfg=cfg, modality=data.modality,
                                gpu_ridge_device=ridge_dev, seed=seed, verbose=verbose)

    with measure() as m:
        if data.modality == "image":
            pooler.fit(data.train_x, data.train_y)
        else:
            pooler.fit(data.train_x, data.train_y,
                       token_ids=data.train_ids, attention_mask=data.train_attn)

    stages = []
    for stage in pooler.stages_:
        if data.modality == "image":
            test_pooled = stage.transform(data.test_x)
        else:
            test_pooled = stage.transform(data.test_x, data.test_ids, data.test_attn, None)
        query = (stage._pca_.transform(test_pooled).astype(np.float32)
                 if stage._pca_ is not None else test_pooled.astype(np.float32))
        acc, auroc = tabicl_eval(stage._support_projected_, stage.support_labels_, query,
                                 data.test_y, seed, cfg.tabicl_n_estimators)
        stages.append({
            "test_acc": acc,
            "test_auroc": _nan_to_none(auroc),
            "val_acc": getattr(stage, "_val_accuracy_", None),
            "fit_time_s": round(float(stage.fit_time_s_), 2),
            "pool_time_s": round(float(stage.pool_time_s_), 2),
        })

    val_accs = [s["val_acc"] for s in stages]
    best = (int(np.argmax(val_accs)) if all(v is not None for v in val_accs)
            else len(stages) - 1)
    result = {
        "test_acc": stages[best]["test_acc"],
        "test_auroc": stages[best]["test_auroc"],
        "best_stage": best,
        "cum_fit_time_s": round(sum(s["fit_time_s"] for s in stages[: best + 1]), 2),
        "fit_wall_time_s": m.wall_s,          # all stages, including val evaluation
        "peak_gpu_mem_gb": m.peak_gpu_mem_gb,
        "device": "cuda" if use_cuda else "cpu",
        "ridge_backend": "gpu" if ridge_dev else "cpu",
        "stages": stages,
    }
    print(f"[pal] test={result['test_acc']:.4f} (stage {best})  "
          f"cum_fit={result['cum_fit_time_s']}s  wall={m.wall_s}s  peak_mem={m.peak_gpu_mem_gb}GB")
    return result


# ===========================================================================
# Backprop baseline: same parameterisation as PALPooling, trained end-to-end
# ===========================================================================

class LinearScoringPool(nn.Module):
    """weights = softmax(X theta) over tokens; output = weighted mean of raw tokens.

    Identical to the pooler PALPooling fits by ridge regression (the ridge
    intercept is softmax-invariant).  theta = 0 gives mean pooling, the same
    starting point as PALPooling.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits = x @ self.theta                                   # [B, P]
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))
        w = torch.softmax(logits, dim=-1)
        return torch.einsum("bp,bpd->bd", w, x)


class InGraphAdaptor:
    """Differentiable version of the evaluation-time preprocessing.

    Fixed PCA projection (refreshed at every validation step), then standard
    scaling with support-set statistics and clipping, approximating what
    TabICLClassifier's preprocessing does before the model sees the features.
    """

    def __init__(self, pca: PCA, clip: Optional[float], device: torch.device) -> None:
        self.mean = torch.as_tensor(pca.mean_, dtype=torch.float32, device=device)
        self.comp = torch.as_tensor(pca.components_, dtype=torch.float32, device=device)
        self.clip = clip

    def __call__(self, z_sup: torch.Tensor, z_qry: torch.Tensor):
        p_sup = (z_sup - self.mean) @ self.comp.T
        p_qry = (z_qry - self.mean) @ self.comp.T
        mu = p_sup.mean(dim=0, keepdim=True)
        sd = p_sup.std(dim=0, keepdim=True).clamp_min(1e-6)
        p_sup, p_qry = (p_sup - mu) / sd, (p_qry - mu) / sd
        if self.clip is not None:
            p_sup, p_qry = p_sup.clamp(-self.clip, self.clip), p_qry.clamp(-self.clip, self.clip)
        return p_sup, p_qry


def _to_device_batch(x: np.ndarray, valid: Optional[np.ndarray], idx: np.ndarray,
                     device: torch.device):
    """Gather rows idx; for text, trim to the longest valid prefix in the batch."""
    if valid is None:
        xb = np.ascontiguousarray(x[idx], dtype=np.float32)
        return torch.from_numpy(xb).to(device), None
    m = valid[idx]
    length = int(np.nonzero(m.any(axis=0))[0].max()) + 1
    xb = np.ascontiguousarray(x[idx, :length], dtype=np.float32)
    return torch.from_numpy(xb).to(device), torch.from_numpy(m[:, :length]).to(device)


@torch.no_grad()
def _pool_all(head: LinearScoringPool, x: np.ndarray, valid: Optional[np.ndarray],
              idx: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    head.eval()
    out = []
    for start in range(0, len(idx), batch_size):
        xb, mb = _to_device_batch(x, valid, idx[start:start + batch_size], device)
        out.append(head(xb, mb).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, x.shape[-1]), np.float32)


@dataclasses.dataclass
class BackpropConfig:
    lr: float = 1e-3
    steps: int = 1000
    eval_every: int = 50
    max_step_samples: int = 1024
    val_fraction: float = 0.2
    weight_decay: float = 0.0
    grad_clip: Optional[float] = 1.0
    feature_clip: Optional[float] = 4.0
    feature_shuffles: int = 8
    query_fraction_min: float = 0.1
    query_fraction_max: float = 0.4
    pca_dim: int = 128


def train_backprop(data: Data, seed: int, bp: BackpropConfig, device: torch.device) -> dict:
    """Train LinearScoringPool through a frozen TabICL; evaluate as in Table 1."""
    from pal_pooling.frozen_tabicl import (
        FrozenTabICLConfig,
        _class_safe_support_query_indices,
        _remap_labels_from_support,
        build_frozen_tabicl_backbone,
    )

    _set_seeds(seed)
    rng = np.random.default_rng(seed)
    x, y, valid = data.train_x, data.train_y, data.train_valid
    N, D = len(y), x.shape[-1]

    perm = rng.permutation(N)
    n_val = int(round(N * bp.val_fraction))
    val_idx, fit_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    y_fit_t = torch.as_tensor(y, dtype=torch.long)

    head = LinearScoringPool(D).to(device)

    def validate() -> tuple[float, PCA]:
        pooled_fit = _pool_all(head, x, valid, fit_idx, device)
        pooled_val = _pool_all(head, x, valid, val_idx, device)
        n_comp = min(bp.pca_dim, pooled_fit.shape[0], D)
        pca = PCA(n_components=n_comp, random_state=seed).fit(pooled_fit)
        acc, _ = tabicl_eval(pca.transform(pooled_fit).astype(np.float32), y[fit_idx],
                             pca.transform(pooled_val).astype(np.float32), y[val_idx], seed)
        return acc, pca

    history = {"step": [], "loss": [], "val_step": [], "val_acc": []}
    eval_time = 0.0

    with measure() as m:
        t_eval = time.perf_counter()
        best_acc, pca = validate()                 # step 0 = mean pooling
        eval_time += time.perf_counter() - t_eval
        best_step, best_theta = 0, head.theta.detach().clone()
        history["val_step"].append(0)
        history["val_acc"].append(best_acc)

        adaptor = InGraphAdaptor(pca, bp.feature_clip, device)
        backbone = build_frozen_tabicl_backbone(
            input_dim=pca.n_components_,
            config=FrozenTabICLConfig(n_feature_shuffles=bp.feature_shuffles, shuffle_seed=seed),
            device=device,
        )
        backbone.eval()
        opt = torch.optim.AdamW(head.parameters(), lr=bp.lr, weight_decay=bp.weight_decay)
        criterion = nn.CrossEntropyLoss()

        for step in range(1, bp.steps + 1):
            head.train()
            n_step = min(bp.max_step_samples, len(fit_idx))
            sub = np.sort(rng.choice(fit_idx, size=n_step, replace=False))
            y_sub = y_fit_t[sub]
            s_idx, q_idx = _class_safe_support_query_indices(
                y=y_sub, rng=rng, frac_min=bp.query_fraction_min,
                frac_max=bp.query_fraction_max, min_query_size=8,
            )
            xb, mb = _to_device_batch(x, valid, sub, device)
            z = head(xb, mb)
            s_t = torch.as_tensor(s_idx, device=device)
            q_t = torch.as_tensor(q_idx, device=device)
            z_sup, z_qry = adaptor(z.index_select(0, s_t), z.index_select(0, q_t))
            y_sup, y_qry = _remap_labels_from_support(y_sub[s_idx].to(device), y_sub[q_idx].to(device))
            logits = backbone(z_sup, y_sup, z_qry, step_index=step - 1)
            loss = criterion(logits, y_qry)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if bp.grad_clip is not None:
                nn.utils.clip_grad_norm_(head.parameters(), bp.grad_clip)
            opt.step()
            history["step"].append(step)
            history["loss"].append(float(loss.detach().cpu()))

            if step % bp.eval_every == 0 or step == bp.steps:
                t_eval = time.perf_counter()
                acc, pca = validate()
                eval_time += time.perf_counter() - t_eval
                adaptor = InGraphAdaptor(pca, bp.feature_clip, device)   # refresh PCA
                history["val_step"].append(step)
                history["val_acc"].append(acc)
                if acc > best_acc:
                    best_acc, best_step = acc, step
                    best_theta = head.theta.detach().clone()
                print(f"[backprop lr={bp.lr:g}] step {step:5d}  loss={history['loss'][-1]:.4f}  "
                      f"val_acc={acc:.4f}  (best {best_acc:.4f} @ {best_step})")

    with torch.no_grad():
        head.theta.copy_(best_theta)

    all_idx = np.arange(N)
    test_idx = np.arange(len(data.test_y))
    train_pooled = _pool_all(head, x, valid, all_idx, device)
    test_pooled = _pool_all(head, data.test_x, data.test_valid, test_idx, device)
    acc, auroc = pca_tabicl_eval(train_pooled, y, test_pooled, data.test_y, seed, bp.pca_dim)

    result = {
        "test_acc": acc,
        "test_auroc": _nan_to_none(auroc),
        "best_val_acc": best_acc,
        "best_step": best_step,
        "fit_wall_time_s": m.wall_s,                          # training + validation
        "train_time_s": round(m.wall_s - eval_time, 2),       # excluding validation passes
        "peak_gpu_mem_gb": m.peak_gpu_mem_gb,
        "config": dataclasses.asdict(bp),
        "n_fit": int(len(fit_idx)),
        "n_val": int(len(val_idx)),
        "history": history,
    }
    print(f"[backprop lr={bp.lr:g}] test={acc:.4f}  best_val={best_acc:.4f}@{best_step}  "
          f"wall={m.wall_s}s  peak_mem={m.peak_gpu_mem_gb}GB")
    return result


# ===========================================================================
# Experiment drivers
# ===========================================================================

def _result_path(output_dir: Path, experiment: str, dataset: str, size: str, seed: int) -> Path:
    return output_dir / experiment / f"{dataset}_{size}" / f"seed_{seed}.json"


def _load_record(path: Path) -> dict:
    if path.exists():
        with path.open() as f:
            return json.load(f)
    return {}


def _save_record(path: Path, record: dict) -> dict:
    """Merge *record* into the file at *path* under an exclusive lock and return the result.

    Several jobs may write the same (experiment, dataset, size, seed) file when conditions are
    split across jobs: runs already on disk are kept (ours win on a label clash); baselines
    are taken from *record* when present, else from disk.
    """
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".json.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        on_disk = _load_record(path)
        merged = {**on_disk, **{k: v for k, v in record.items() if k not in ("runs", "baselines")}}
        merged["runs"] = {**on_disk.get("runs", {}), **record.get("runs", {})}
        if "baselines" in on_disk or "baselines" in record:
            merged["baselines"] = record.get("baselines") or on_disk.get("baselines")
        tmp = path.with_suffix(f".json.tmp{os.getpid()}")
        with tmp.open("w") as f:
            json.dump(merged, f, indent=2)
        tmp.replace(path)
    return merged


def _resolve_device(args, dataset: str) -> str:
    return DATASETS[dataset]["device"] if args.device == "table1" else args.device


def _conditions(args) -> list[tuple[str, dict]]:
    """(label, spec) pairs for the chosen experiment."""
    if args.experiment == "scoring":
        return [(m, {"weight_method": m}) for m in args.methods]
    if args.experiment == "sensitivity":
        values = args.values or SENSITIVITY_GRIDS[args.param]
        conds = []
        for v in values:
            if args.param == "max_query_rows":
                conds.append((f"max_query_rows={int(v)}", {"max_query_rows": int(v)}))
            else:
                conds.append((f"{args.param}={v:g}", {args.param: [float(v)]}))
        return conds
    if args.experiment == "backprop":
        conds = [("pal", {})] if args.with_pal else []
        conds += [(f"backprop_lr{lr:g}", {"lr": lr}) for lr in args.lrs]
        return conds
    raise ValueError(args.experiment)


def run_experiment(args) -> None:
    exp_dir_name = (f"sensitivity_{args.param}" if args.experiment == "sensitivity"
                    else args.experiment)
    conditions = _conditions(args)

    for dataset in args.datasets:
        modality = DATASETS[dataset]["modality"]
        device = _resolve_device(args, dataset)
        for size in args.sizes:
            for seed in args.seeds:
                path = _result_path(args.output_dir, exp_dir_name, dataset, size, seed)
                record = _load_record(path)
                done = set(record.get("runs", {}))
                todo = [(lbl, spec) for lbl, spec in conditions
                        if args.overwrite or lbl not in done]
                if not todo and "baselines" in record:
                    print(f"[skip] {path} complete")
                    continue

                print(f"\n{'=' * 70}\n {exp_dir_name}  {dataset}/{size}  seed={seed}  "
                      f"({len(todo)} condition(s) to run)\n{'=' * 70}")
                data = load_data(dataset, size, seed, args.features_dir, args.dataset_path)
                record.setdefault("experiment", exp_dir_name)
                record.update(dataset=dataset, size=size, seed=seed, modality=modality,
                              n_train=int(len(data.train_y)), n_test=int(len(data.test_y)),
                              n_classes=int(len(np.unique(data.train_y))))
                record.setdefault("runs", {})
                if "baselines" not in record or args.overwrite:
                    record["baselines"] = run_baselines(data, seed)
                    record = _save_record(path, record)

                for label, spec in todo:
                    print(f"\n--- {label} ---")
                    t0 = datetime.now(timezone.utc).isoformat()
                    if args.experiment == "backprop" and label != "pal":
                        bp = BackpropConfig(
                            lr=spec["lr"], steps=args.bp_steps, eval_every=args.bp_eval_every,
                            max_step_samples=args.bp_max_step_samples,
                            val_fraction=args.bp_val_fraction, weight_decay=args.bp_weight_decay,
                            feature_clip=args.bp_feature_clip, feature_shuffles=args.bp_feature_shuffles,
                        )
                        if not torch.cuda.is_available():
                            raise SystemExit("[error] the backprop baseline needs a GPU")
                        res = train_backprop(data, seed, bp, torch.device("cuda"))
                    else:
                        cfg = make_pal_cfg(modality, **spec)
                        res = run_pal(data, cfg, seed, device, verbose=args.verbose)
                        res["config"] = _jsonable(dataclasses.asdict(cfg))
                    res["started_at"] = t0
                    record["runs"][label] = res
                    record = _save_record(path, record)

                if args.experiment == "backprop":
                    bp_runs = {k: v for k, v in record["runs"].items()
                               if k.startswith("backprop_lr")}
                    if bp_runs:
                        best_lbl = max(bp_runs, key=lambda k: bp_runs[k]["best_val_acc"])
                        sel = dict(bp_runs[best_lbl])
                        sel.pop("history", None)
                        sel["selected_from"] = best_lbl
                        sel["total_tuning_wall_time_s"] = round(
                            sum(v["fit_wall_time_s"] for v in bp_runs.values()), 2)
                        record["runs"]["backprop"] = sel
                        record = _save_record(path, record)
                print(f"[saved] {path}")


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


# ===========================================================================
# Summary
# ===========================================================================

def summarize(args) -> None:
    rows = defaultdict(lambda: defaultdict(list))   # key -> metric -> values
    for path in sorted(args.output_dir.glob("*/*/seed_*.json")):
        rec = _load_record(path)
        if not rec:
            continue
        base = (rec["experiment"], rec["dataset"], rec["size"])
        for name, b in rec.get("baselines", {}).items():
            rows[base + (f"[{name}]",)]["test_acc"].append(b["test_acc"])
        for label, r in rec.get("runs", {}).items():
            key = base + (label,)
            rows[key]["test_acc"].append(r["test_acc"])
            time_s = r.get("cum_fit_time_s", r.get("train_time_s"))
            if time_s is not None:
                rows[key]["time_s"].append(time_s)
            if r.get("fit_wall_time_s") is not None:
                rows[key]["wall_s"].append(r["fit_wall_time_s"])
            if r.get("peak_gpu_mem_gb") is not None:
                rows[key]["mem_gb"].append(r["peak_gpu_mem_gb"])

    if not rows:
        print(f"No results under {args.output_dir}")
        return

    def fmt(vals, scale=1.0, nd=2):
        if not vals:
            return "–"
        a = np.asarray(vals, dtype=float) * scale
        return f"{a.mean():.{nd}f} ± {a.std(ddof=1) if len(a) > 1 else 0.0:.{nd}f}"

    header = ["experiment", "dataset", "size", "condition", "n_seeds",
              "test_acc_%", "fit_time_s", "wall_s", "peak_mem_gb"]
    table = []
    for key in sorted(rows):
        r = rows[key]
        table.append(list(key) + [len(r["test_acc"]), fmt(r["test_acc"], 100), fmt(r["time_s"], 1, 1),
                                  fmt(r["wall_s"], 1, 1), fmt(r["mem_gb"], 1, 2)])

    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in table:
        print("| " + " | ".join(str(c) for c in row) + " |")

    csv_path = args.output_dir / "summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(table)
    print(f"\n[summary] → {csv_path}")
    print("fit_time_s = PAL cumulative fit time to the selected stage (as in Table 1), "
          "or backprop training time excluding validation passes.")


# ===========================================================================
# CLI
# ===========================================================================

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PALPooling ablations (TMLR review)")
    sub = p.add_subparsers(dest="experiment", required=True)

    def common(sp):
        sp.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
        sp.add_argument("--sizes", nargs="+", default=["n02"], choices=list(SIZES),
                        help="n02 = 20%% of the training set (Yelp: 6000), nfull = full (Yelp: 30000)")
        sp.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
        sp.add_argument("--device", default="table1", choices=["table1", "cpu", "cuda"],
                        help="PAL fitting path. 'table1' reproduces each dataset's Table 1 setting; "
                             "use a single value (e.g. cuda) when comparing fit times.")
        sp.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
        sp.add_argument("--dataset-path", type=Path, default=None,
                        help="Override the dataset root (only sensible with a single dataset)")
        sp.add_argument("--output-dir", type=Path, default=Path("results/ablations"))
        sp.add_argument("--overwrite", action="store_true", help="Re-run conditions already saved")
        sp.add_argument("--verbose", action="store_true", help="Verbose PAL pooler logging")

    sp = sub.add_parser("scoring", help="Scoring-function ablation")
    common(sp)
    sp.add_argument("--methods", nargs="+",
                    default=["js_div", "entropy", "max_prob", "correct_class_prob"],
                    choices=["js_div", "entropy", "max_prob", "correct_class_prob",
                             "kl_div", "tvd", "wasserstein", "cjs_div"])

    sp = sub.add_parser("sensitivity", help="One-at-a-time hyperparameter sweep")
    common(sp)
    sp.add_argument("--param", required=True, choices=list(SENSITIVITY_GRIDS))
    sp.add_argument("--values", nargs="+", type=float, default=None,
                    help="Override the default grid for --param")

    sp = sub.add_parser("backprop", help="Backprop-trained pooler with PALPooling's parameterisation")
    common(sp)
    sp.add_argument("--with-pal", action="store_true",
                    help="Also fit PAL in the same process (for matched timing/memory)")
    sp.add_argument("--lrs", nargs="*", type=float, default=[1e-4, 1e-3, 1e-2],
                    help="Learning rates; the one with the best validation accuracy is reported. "
                         "Pass --lrs with no values (and --with-pal) to run only the PAL condition.")
    sp.add_argument("--bp-steps", type=int, default=1000)
    sp.add_argument("--bp-eval-every", type=int, default=50)
    sp.add_argument("--bp-max-step-samples", type=int, default=1024,
                    help="Rows per episode (support + query)")
    sp.add_argument("--bp-val-fraction", type=float, default=0.2,
                    help="Fraction of the training set held out for early stopping")
    sp.add_argument("--bp-weight-decay", type=float, default=0.0)
    sp.add_argument("--bp-feature-clip", type=float, default=4.0,
                    help="Clip standardised features at ±this (TabICL outlier threshold); <=0 disables")
    sp.add_argument("--bp-feature-shuffles", type=int, default=8)

    sp = sub.add_parser("summarize", help="Aggregate results into a table")
    sp.add_argument("--output-dir", type=Path, default=Path("results/ablations"))

    args = p.parse_args()
    if getattr(args, "bp_feature_clip", None) is not None and args.bp_feature_clip <= 0:
        args.bp_feature_clip = None
    if getattr(args, "dataset_path", None) is not None and len(args.datasets) > 1:
        p.error("--dataset-path only makes sense with a single --datasets entry")
    return args


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    _args = _parse_args()
    if _args.experiment == "summarize":
        summarize(_args)
    else:
        run_experiment(_args)