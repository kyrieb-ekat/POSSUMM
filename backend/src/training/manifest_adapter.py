#!/usr/bin/env python3
"""
Manifest Data Adapter for POSSUMM Training

- Normalizes column names (strip + lowercase) to avoid header mismatches.
- Adds page-level grouping so K-folds can be stratified across many groups
  ((manuscript_id, page_id)) while preventing page leakage.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Ensure backend root is importable (…/backend/)
backend_dir = Path(__file__).parent.parent.parent  # training/ -> src/ -> backend/
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))


# ----------------------- Round-robin group balancer -----------------------

def build_group_stratified_folds(
    image_paths: List[str],
    labels: List[int],
    group_ids: List[str],
    n_folds: int,
    seed: int = 42,
    min_per_class_per_fold: int = 1,   # soft target
    balance_by: str = "samples",       # "samples" or "groups"
    auto_reduce_folds: bool = False,
    max_repairs: int = 100,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Class-aware, round-robin assignment of (manuscript,page) groups to folds.

    Returns:
        List of (train_idx, val_idx) for each fold.
    """
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels, dtype=np.int32)
    group_ids = np.asarray(group_ids)
    n = len(labels)

    # Map group -> indices
    group_to_indices: Dict[str, List[int]] = {}
    for i, g in enumerate(group_ids):
        group_to_indices.setdefault(g, []).append(i)

    # Majority class per group & group size
    class_set = set(labels.tolist())
    class_to_groups: Dict[int, List[Tuple[str, int]]] = {c: [] for c in class_set}
    for g, idxs in group_to_indices.items():
        g_labels = labels[idxs]
        vals, counts = np.unique(g_labels, return_counts=True)
        maj = int(vals[np.argmax(counts)])
        size = len(idxs)
        class_to_groups[maj].append((g, size))

    # Feasibility check
    min_groups_any = min(len(v) for v in class_to_groups.values())
    if min_groups_any < n_folds:
        msg = (f"⚠️  Some classes have fewer groups ({min_groups_any}) than n_folds ({n_folds}). "
               f"Per-fold coverage for those classes is impossible.")
        print(msg)
        if auto_reduce_folds:
            new_n_folds = max(2, min(max(len(v) for v in class_to_groups.values()), n_folds))
            if new_n_folds != n_folds:
                print(f"   → Auto-reducing n_folds from {n_folds} to {new_n_folds}")
                n_folds = new_n_folds

    # Prepare fold state
    folds_groups: List[List[str]] = [[] for _ in range(n_folds)]
    folds_class_counts: List[Dict[int, int]] = [{c: 0 for c in class_set} for _ in range(n_folds)]
    folds_samples: List[int] = [0 for _ in range(n_folds)]

    # Shuffle per-class group lists
    for c, glist in class_to_groups.items():
        rng.shuffle(glist)
        class_to_groups[c] = glist

    # Round-robin by class with load balance
    for c in sorted(class_to_groups.keys()):
        for g, size in class_to_groups[c]:
            order = sorted(
                range(n_folds),
                key=lambda k: (folds_class_counts[k][c],
                               folds_samples[k] if balance_by == "samples" else len(folds_groups[k]))
            )
            k = order[0]
            folds_groups[k].append(g)
            folds_class_counts[k][c] += 1
            folds_samples[k] += size

    # Optional light repairs
    repairs = 0
    for c in sorted(class_set):
        missing = [k for k in range(n_folds) if folds_class_counts[k][c] == 0]
        donors = [k for k in range(n_folds) if folds_class_counts[k][c] > 1]
        for k_missing in missing:
            if repairs >= max_repairs or not donors:
                break
            k_donor = sorted(
                donors, key=lambda k: (-folds_class_counts[k][c], folds_samples[k])
            )[0]
            donor_groups_c = [(g, next(sz for (gg, sz) in class_to_groups[c] if gg == g))
                              for g in folds_groups[k_donor]
                              if any(gg == g for (gg, _) in class_to_groups[c])]
            if not donor_groups_c:
                donors.remove(k_donor)
                continue
            g_move, g_size = sorted(donor_groups_c, key=lambda t: t[1])[0]

            folds_groups[k_donor].remove(g_move)
            folds_class_counts[k_donor][c] -= 1
            folds_samples[k_donor] -= g_size

            folds_groups[k_missing].append(g_move)
            folds_class_counts[k_missing][c] += 1
            folds_samples[k_missing] += g_size

            repairs += 1
            if folds_class_counts[k_donor][c] <= 1:
                donors.remove(k_donor)

    # Build (train_idx, val_idx)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        val_groups = set(folds_groups[k])
        val_idx = np.array([i for i in range(n) if group_ids[i] in val_groups], dtype=np.int64)
        train_idx = np.setdiff1d(np.arange(n, dtype=np.int64), val_idx, assume_unique=False)
        splits.append((train_idx, val_idx))

    # Summary
    print("\nFold assignment summary (samples per fold):", folds_samples)
    for k in range(n_folds):
        cc = folds_class_counts[k]
        cc_str = ", ".join(f"class{c}:{cc[c]}" for c in sorted(cc))
        print(f"  Fold {k+1}: groups={len(folds_groups[k])}, samples={folds_samples[k]}, {cc_str}")

    return splits


# ----------------------- Adapter -----------------------

class ManifestDataAdapter:
    """Adapter to make manifest-based data work with the POSSUMM training pipeline."""

    def __init__(self, manifest_path: str):
        self.manifest_path = manifest_path
        df = pd.read_csv(manifest_path)

        # Normalize column names to avoid subtle mismatches
        df.columns = [c.strip() for c in df.columns]
        # Keep a lowercase alias map so we can find 'page_id' regardless of case
        lower_map = {c.lower(): c for c in df.columns}

        required = ["path", "manuscript_id", "script_class"]
        missing = [c for c in required if c not in df.columns and c.lower() not in lower_map]
        if missing:
            raise ValueError(f"Missing required columns in manifest: {missing}")

        # Re-map canonical names to actual frame columns
        self.col_path = lower_map.get("path", "path")
        self.col_manu = lower_map.get("manuscript_id", "manuscript_id")
        self.col_class = lower_map.get("script_class", "script_class")
        # Optional page-like columns (in priority order)
        self.page_candidates = ["page_id", "page", "folio", "folio_id"]
        self.col_page = None
        for cand in self.page_candidates:
            if cand in lower_map:
                self.col_page = lower_map[cand]
                break

        self.df = df

        # Class mapping
        self.class_names = sorted(self.df[self.col_class].unique())
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        print(f"Loaded manifest with {len(self.df)} samples")
        print(f"Classes found: {self.class_names}")

        # Warn for missing files
        missing_files = [p for p in self.df[self.col_path] if not os.path.exists(p)]
        if missing_files:
            print(f"Warning: {len(missing_files)} files not found on disk")
            for f in missing_files[:5]:
                print(f"  Missing: {f}")
            if len(missing_files) > 5:
                print(f"  ... and {len(missing_files) - 5} more")

        # Debug: show which column is used for page grouping
        print(f"Page column detected: {self.col_page!r}")

    # ---------- Public helpers ----------

    def get_class_names(self) -> List[str]:
        return self.class_names

    def get_num_classes(self) -> int:
        return len(self.class_names)

    def create_train_val_split(
        self,
        val_size: float = 0.2,
        random_state: int = 42,
        stratify_by_manuscript: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if stratify_by_manuscript:
            manuscript_groups = self.df.groupby(self.col_manu)
            manuscript_classes: List[str] = []
            manuscript_dfs: List[pd.DataFrame] = []
            for _, group in manuscript_groups:
                main_class = group[self.col_class].mode().iloc[0]
                manuscript_classes.append(main_class)
                manuscript_dfs.append(group)

            try:
                train_idx, val_idx = train_test_split(
                    list(range(len(manuscript_dfs))),
                    test_size=val_size,
                    random_state=random_state,
                    stratify=manuscript_classes,
                )
            except ValueError as e:
                print(
                    f"⚠️ Stratified manuscript split not possible ({e}). "
                    f"Falling back to unstratified group split."
                )
                train_idx, val_idx = train_test_split(
                    list(range(len(manuscript_dfs))),
                    test_size=val_size,
                    random_state=random_state,
                    stratify=None,
                )

            train_df = pd.concat([manuscript_dfs[i] for i in train_idx], ignore_index=True)
            val_df = pd.concat([manuscript_dfs[i] for i in val_idx], ignore_index=True)

        else:
            try:
                train_df, val_df = train_test_split(
                    self.df,
                    test_size=val_size,
                    random_state=random_state,
                    stratify=self.df[self.col_class],
                )
            except ValueError as e:
                print(
                    f"⚠️ Stratified sample split not possible ({e}). "
                    f"Falling back to unstratified split."
                )
                train_df, val_df = train_test_split(
                    self.df,
                    test_size=val_size,
                    random_state=random_state,
                    stratify=None,
                )

        print(f"Train/val split: {len(train_df)} train, {len(val_df)} val")
        return train_df, val_df

    def get_data_for_training(
        self,
        subset_df: Optional[pd.DataFrame] = None,
        return_raw_data_metadata: bool = False,
    ) -> Tuple[List[str], List[int], Optional[List], int]:
        if subset_df is None:
            subset_df = self.df

        image_paths = subset_df[self.col_path].tolist()
        labels = [self.class_to_idx[cls] for cls in subset_df[self.col_class]]
        features_data = None
        total_samples = len(subset_df)

        if return_raw_data_metadata:
            return image_paths, labels, features_data, total_samples
        else:
            return image_paths, labels, features_data, total_samples

    def make_group_ids_pagelevel(self, subset_df: Optional[pd.DataFrame] = None) -> List[str]:
        """
        Build page-level group ids:  manuscript__page
        Falls back to manuscript-only if no page column is available.
        """
        if subset_df is None:
            subset_df = self.df

        manu = subset_df[self.col_manu].astype(str)
        if self.col_page is not None:
            page = subset_df[self.col_page].astype(str)
            # replace empty/NaN with 'NA'
            if page.dtype.kind in {"O", "U"}:
                page = page.replace({"": "NA"})
            page = page.where(~subset_df[self.col_page].isna(), other="NA")
            groups = (manu + "__" + page).tolist()
            return groups
        else:
            return manu.tolist()


# ----------------------- Public adapter utilities -----------------------

def create_manifest_based_config(
    manifest_adapter: ManifestDataAdapter, output_dir: str = "manifest_training_output"
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "logs"), exist_ok=True)

    config: Dict[str, Any] = {
        "PROCESSED_DATA_ROOT": output_dir,
        "TRAIN_DIR": None,
        "VAL_DIR": None,
        "TEST_DIR": None,
        "FEATURES_DB_PATH": None,
        "MODELS_DIR": os.path.join(output_dir, "models"),
        "LOGS_DIR": os.path.join(output_dir, "logs"),
        "OUTPUT_DIR": output_dir,
        "IMAGE_SIZE": (224, 224),
        "BATCH_SIZE": 32,
        "NUM_CLASSES": manifest_adapter.get_num_classes(),
        "CLASS_NAMES": manifest_adapter.get_class_names(),
        "EXPECTED_FEATURE_DIM": 0,
        "EPOCHS": 20,
        "LEARNING_RATE": 0.0001,
        "EARLY_STOPPING_PATIENCE": 8,
        "REDUCE_LR_PATIENCE": 3,
        "MIN_SAMPLES_PER_CLASS": 100,
        "DATASET_TYPE": "manifest",
    }
    return config


def patch_training_script_for_manifest(
    manifest_path: str = "dataset/balanced_diverse_5k_manifest.csv",
    output_dir: str = "manifest_training_output",
):
    if manifest_path is None:
        possible_paths = [
            Path("balanced_diverse_5k_manifest.csv"),
            Path("../dataset/balanced_diverse_5k_manifest.csv"),
            Path("dataset/balanced_diverse_5k_manifest.csv"),
        ]
        for path in possible_paths:
            if path.exists():
                manifest_path = str(path)
                break
        else:
            raise FileNotFoundError("Could not find manifest file in expected locations")

    adapter = ManifestDataAdapter(manifest_path)
    config = create_manifest_based_config(adapter, output_dir)
    train_df, val_df = adapter.create_train_val_split()
    print_distribution(adapter, train_df, "Training")
    print_distribution(adapter, val_df, "Validation")
    return adapter, config, train_df, val_df


def print_distribution(adapter: ManifestDataAdapter, subset_df: pd.DataFrame, title: str):
    dist = subset_df[adapter.col_class].value_counts()
    total = len(subset_df)
    print(f"\n{title} Class Distribution:")
    for cls in adapter.class_names:
        cnt = int(dist.get(cls, 0))
        pct = (cnt / total) * 100 if total else 0
        print(f"  {cls}: {cnt} ({pct:.1f}%)")


def get_training_data_for_kfold(
    adapter: ManifestDataAdapter,
    use_full_dataset: bool = True,
) -> Tuple[List[str], List[int], List[str], int]:
    """
    Returns:
        image_paths, labels, group_ids (page-level if available), total_samples
    """
    if use_full_dataset:
        subset_df = None
    else:
        train_df, _ = adapter.create_train_val_split()
        subset_df = train_df

    image_paths, labels, _, total_samples = adapter.get_data_for_training(
        subset_df, return_raw_data_metadata=True
    )

    # ✅ Force page-level group ids when possible
    group_ids = adapter.make_group_ids_pagelevel(subset_df)

    return image_paths, labels, group_ids, total_samples
