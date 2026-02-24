"""Pixel-based land cover classification."""

from __future__ import annotations

import numpy as np

from terrapipe.core.config import PipelineConfig
from terrapipe.io.readers import RasterDataset


def threshold_classify(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    band_idx: int = 0,
    breaks: list[float],
    labels: list[int] | None = None,
) -> RasterDataset:
    """Classify a raster band using threshold breaks.

    Values are binned according to *breaks*. For *n* break values, the
    result contains *n + 1* classes labelled 0 .. n (or custom labels).

    Parameters
    ----------
    data : RasterDataset
        Input raster.
    config : PipelineConfig
        Pipeline configuration.
    band_idx : int
        Band to classify.
    breaks : list[float]
        Sorted list of threshold values.
    labels : list[int] | None
        Class labels for each bin. Length must be ``len(breaks) + 1``.

    Returns
    -------
    RasterDataset
        Single-band classified raster (uint8).

    Example
    -------
    Classify NDVI into 4 classes::

        threshold_classify(ndvi_ds, config, breaks=[-0.1, 0.2, 0.5],
                          labels=[0, 1, 2, 3])
        # 0 = water/bare, 1 = sparse, 2 = moderate, 3 = dense
    """
    arr = data.band(band_idx).astype(np.float32)
    indices = np.digitize(arr, breaks)

    if labels is not None:
        if len(labels) != len(breaks) + 1:
            raise ValueError(
                f"labels length ({len(labels)}) must be len(breaks)+1 ({len(breaks)+1})"
            )
        lut = np.array(labels, dtype=np.uint8)
        classified = lut[indices]
    else:
        classified = indices.astype(np.uint8)

    profile = dict(data.profile)
    profile.update(count=1, dtype="uint8", nodata=255)
    return RasterDataset(classified, profile, band_names=["class"])


def supervised_classify(
    data: RasterDataset,
    config: PipelineConfig,
    *,
    training_points: dict[int, list[tuple[int, int]]],
    classifier: str = "random_forest",
    n_estimators: int = 100,
    random_state: int = 42,
) -> RasterDataset:
    """Supervised pixel classification using scikit-learn.

    Requires ``terrapipe[ml]`` extra.

    Parameters
    ----------
    data : RasterDataset
        Multi-band raster to classify.
    config : PipelineConfig
        Pipeline configuration.
    training_points : dict[int, list[tuple[int, int]]]
        Mapping of class label -> list of (row, col) pixel coordinates
        used as training samples.
    classifier : str
        One of ``"random_forest"`` or ``"svm"``.
    n_estimators : int
        Number of trees for Random Forest.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    RasterDataset
        Single-band classification raster.
    """
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required: pip install terrapipe[ml]"
        ) from exc

    bands, h, w = data.shape
    flat = data.data.reshape(bands, -1).T  # (pixels, bands)

    x_train = []
    y_train = []
    for label, coords in training_points.items():
        for r, c in coords:
            x_train.append(data.data[:, r, c])
            y_train.append(label)

    x_train = np.array(x_train)
    y_train = np.array(y_train)

    if classifier == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state
        )
    elif classifier == "svm":
        clf = SVC(random_state=random_state)
    else:
        raise ValueError(f"Unknown classifier: {classifier!r}")

    clf.fit(x_train, y_train)
    prediction = clf.predict(flat).reshape(h, w).astype(np.uint8)

    profile = dict(data.profile)
    profile.update(count=1, dtype="uint8", nodata=255)
    return RasterDataset(prediction, profile, band_names=["class"])
