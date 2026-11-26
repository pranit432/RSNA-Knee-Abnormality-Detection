import os

import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # torch isn't needed for CSV-only local EDA
    torch = None
    Dataset = object

LABEL_COLS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]


def kaggle_data_root() -> str:
    # Kaggle's mount layout has changed over time: newer environments nest
    # competition data under input/competitions/<slug>, older ones mount it
    # flat at input/<slug>. Check both.
    candidates = [
        "/kaggle/input/competitions/rsna-knee-abnormality-detection",
        "/kaggle/input/rsna-knee-abnormality-detection",
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(here, "data")


def pick_series(series_df: pd.DataFrame) -> str:
    """Prefer a sagittal, fluid-sensitive series (most diagnostic for most of
    the 12 findings); fall back progressively if that combination is absent."""
    for cond in [
        (series_df["Anatomical_Plane"] == "Sagittal") & (series_df["Fluid_Sensitive"] == 1),
        series_df["Fluid_Sensitive"] == 1,
        series_df["Anatomical_Plane"] == "Sagittal",
    ]:
        subset = series_df[cond]
        if len(subset):
            return subset.iloc[0]["SeriesInstanceUID"]
    return series_df.iloc[0]["SeriesInstanceUID"]


def load_series_volume(series_dir: str, n_slices: int = 24, image_size: int = 224, preproc: str = "v1") -> np.ndarray:
    """Load a DICOM series, sample n_slices evenly across the stack, resize
    each slice, and normalize. Returns (n_slices, H, W) float32 in [0, 1].

    preproc="v1": slices spread over the whole stack, each min-max normalized
    on its own (a near-empty slice gets stretched into noise).
    preproc="v2": slices from the central 70% of the stack (the ends are mostly
    soft tissue/air), one percentile clip (1-99.5) for the whole volume."""
    import cv2
    import pydicom

    files = sorted(os.listdir(series_dir))
    dcms = [pydicom.dcmread(os.path.join(series_dir, f)) for f in files]
    dcms = [d for d in dcms if hasattr(d, "pixel_array")]
    dcms.sort(key=lambda d: getattr(d, "InstanceNumber", 0))

    if preproc == "v3":
        # 2.5D: each of the n_slices positions becomes 3 channels = the slice
        # before, the slice itself, and the slice after (clamped at the ends),
        # so a pretrained 3-channel first layer is used as designed and the
        # network sees a little through-plane context. Same central-70% sampling
        # and per-volume percentile clip as v2. Returns (n_slices, 3, H, W).
        last = len(dcms) - 1
        centers = np.linspace(round(0.15 * last), round(0.85 * last), n_slices).round().astype(int)
        needed = sorted(set(np.clip(centers[:, None] + np.array([-1, 0, 1]), 0, last).ravel().tolist()))
        decoded = {i: cv2.resize(dcms[i].pixel_array.astype(np.float32), (image_size, image_size)) for i in needed}
        stack = np.stack([np.stack([decoded[int(np.clip(c + o, 0, last))] for o in (-1, 0, 1)]) for c in centers])
        lo, hi = np.percentile(stack, (1.0, 99.5))
        if hi <= lo:
            return np.zeros_like(stack)
        return np.clip((stack - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    if preproc == "v2":
        last = len(dcms) - 1
        idxs = np.linspace(round(0.15 * last), round(0.85 * last), n_slices).round().astype(int)
        stack = np.stack([cv2.resize(dcms[i].pixel_array.astype(np.float32), (image_size, image_size)) for i in idxs])
        lo, hi = np.percentile(stack, (1.0, 99.5))
        if hi <= lo:
            return np.zeros_like(stack)
        return np.clip((stack - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    idxs = np.linspace(0, len(dcms) - 1, n_slices).astype(int)
    slices = []
    for i in idxs:
        arr = dcms[i].pixel_array.astype(np.float32)
        arr -= arr.min()
        if arr.max() > 0:
            arr /= arr.max()
        arr = cv2.resize(arr, (image_size, image_size))
        slices.append(arr)
    return np.stack(slices, axis=0)


class KneeStudyDataset(Dataset):
    """One item = one study. Picks a single representative series per study
    (see pick_series) and samples a fixed number of slices from it.

    When has_labels=True, labels_df may contain NaN entries (e.g. weak
    labels from src/report_labeler.py, which doesn't call every label for
    every study) - __getitem__ also returns a mask so the loss can ignore
    unknown labels instead of treating them as negatives."""

    def __init__(self, labels_df, series_df, data_root, n_slices=24, image_size=224, has_labels=True,
                 cache_dir=None, preproc="v1"):
        self.preproc = preproc
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        self.labels_df = labels_df.reset_index(drop=True)
        self.series_df = series_df
        self.data_root = data_root
        self.n_slices = n_slices
        self.image_size = image_size
        self.has_labels = has_labels

    def __len__(self):
        return len(self.labels_df)

    def _pick_series(self, study_series):
        return pick_series(study_series)

    def _load_volume(self, study_id, series_id, series_dir):
        """DICOM decoding dominates epoch time, so cache the preprocessed
        volume as uint8 (~1.2MB/study) and reuse it on later epochs/runs."""
        if not self.cache_dir:
            return load_series_volume(series_dir, self.n_slices, self.image_size, self.preproc)
        suffix = "" if self.preproc == "v1" else f"_{self.preproc}"  # keep old caches valid
        name = f"{study_id}_{series_id}_{self.n_slices}_{self.image_size}{suffix}.npy"
        path = os.path.join(self.cache_dir, name)
        if os.path.exists(path):
            try:
                return np.load(path).astype(np.float32) / 255.0
            except Exception:
                pass  # partial/corrupt file - rebuild below
        volume = load_series_volume(series_dir, self.n_slices, self.image_size, self.preproc)
        tmp = f"{path}.{os.getpid()}.tmp.npy"
        try:
            np.save(tmp, np.round(volume * 255).astype(np.uint8))
            os.replace(tmp, path)
        except OSError:  # e.g. disk full: keep going without caching this study
            try:
                os.remove(tmp)
            except OSError:
                pass
        return volume

    def __getitem__(self, idx):
        row = self.labels_df.iloc[idx]
        study_id = row["StudyInstanceUID"]
        study_series = self.series_df[self.series_df["StudyInstanceUID"] == study_id]
        series_id = self._pick_series(study_series)
        series_subdir = "train_series" if self.has_labels else "test_series"
        series_dir = os.path.join(self.data_root, series_subdir, study_id, series_id)

        volume = self._load_volume(study_id, series_id, series_dir)
        if volume.ndim == 4:  # v3: (n_slices, 3, H, W) -> (3, n_slices, H, W)
            volume = torch.from_numpy(np.ascontiguousarray(volume.transpose(1, 0, 2, 3)))
        else:
            volume = torch.from_numpy(volume).unsqueeze(0)  # (1, n_slices, H, W)

        if self.has_labels:
            raw = row[LABEL_COLS].values.astype(np.float32)
            mask = (~np.isnan(raw)).astype(np.float32)
            target = np.nan_to_num(raw, nan=0.0)
            return volume, torch.from_numpy(target), torch.from_numpy(mask)
        return volume, study_id


PLANES = ("Sagittal", "Coronal", "Axial")


def pick_series_for_plane(series_df: pd.DataFrame, plane: str):
    """Fluid-sensitive series in the given plane if there is one, else any
    series in that plane, else None (the plane is missing for this study)."""
    in_plane = series_df[series_df["Anatomical_Plane"] == plane]
    if len(in_plane) == 0:
        return None
    fluid = in_plane[in_plane["Fluid_Sensitive"] == 1]
    return (fluid if len(fluid) else in_plane).iloc[0]["SeriesInstanceUID"]


class MultiPlaneStudyDataset(KneeStudyDataset):
    """One item = one study as a (3, 1, n_slices, H, W) tensor: sagittal,
    coronal and axial series. A missing or unreadable plane is all zeros,
    which MultiPlaneCNN detects and ignores."""

    def __getitem__(self, idx):
        row = self.labels_df.iloc[idx]
        study_id = row["StudyInstanceUID"]
        study_series = self.series_df[self.series_df["StudyInstanceUID"] == study_id]
        series_subdir = "train_series" if self.has_labels else "test_series"

        planes = []
        for plane in PLANES:
            series_id = pick_series_for_plane(study_series, plane)
            vol = None
            if series_id is not None:
                series_dir = os.path.join(self.data_root, series_subdir, study_id, series_id)
                try:
                    vol = self._load_volume(study_id, series_id, series_dir)
                except Exception as e:
                    print("plane load failed", study_id[-8:], plane, repr(e)[:120])
            if vol is None:
                vol = np.zeros((self.n_slices, self.image_size, self.image_size), dtype=np.float32)
            planes.append(vol)
        volume = torch.from_numpy(np.stack(planes)).unsqueeze(1)  # (3, 1, N, H, W)

        if self.has_labels:
            raw = row[LABEL_COLS].values.astype(np.float32)
            mask = (~np.isnan(raw)).astype(np.float32)
            return volume, torch.from_numpy(np.nan_to_num(raw, nan=0.0)), torch.from_numpy(mask)
        return volume, study_id


class PlaneStudyDataset(KneeStudyDataset):
    """Like KneeStudyDataset but always uses the given plane's series
    ("Sagittal", "Coronal" or "Axial"), preferring fluid-sensitive ones. If a
    study has no series in that plane, falls back to the default pick."""

    def __init__(self, *args, plane="Coronal", **kwargs):
        super().__init__(*args, **kwargs)
        self.plane = plane

    def _pick_series(self, study_series):
        return pick_series_for_plane(study_series, self.plane) or pick_series(study_series)
