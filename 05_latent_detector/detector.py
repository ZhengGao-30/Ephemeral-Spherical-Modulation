"""Pure image-level features and grouped tests for the finite-sampler study.

Every row passed to the classifiers and two-sample tests represents one whole
source latent.  Blocks and coordinates are used only to construct a feature for
that image; they are never promoted to independent statistical observations.
"""
from __future__ import annotations

from itertools import product

import numpy as np


ARMS = ("gaussian", "esm_unique_nonce", "shared_frame_positive_control")


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return one-based average ranks, including exact ties."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    return ranks


def binary_auc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    """Mann--Whitney AUC, with tied scores receiving half credit."""
    positive = np.asarray(positive_scores, dtype=np.float64).reshape(-1)
    negative = np.asarray(negative_scores, dtype=np.float64).reshape(-1)
    if not len(positive) or not len(negative):
        raise ValueError("both AUC arms must be nonempty")
    if not np.isfinite(positive).all() or not np.isfinite(negative).all():
        raise ValueError("AUC scores must be finite")
    ranks = _average_ranks(np.concatenate((positive, negative)))
    n, m = len(positive), len(negative)
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * m))


def make_random_projections(seed: int, count: int, dimension: int) -> np.ndarray:
    if count < 1 or dimension < 1:
        raise ValueError("projection count and dimension must be positive")
    matrix = np.random.default_rng(int(seed)).standard_normal((count, dimension))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix.astype(np.float64, copy=False)


def feature_names(projection_count: int) -> list[str]:
    base = [
        "coordinate_mean", "coordinate_variance", "coordinate_skew",
        "coordinate_excess_kurtosis", "coordinate_mean_abs",
        "normalized_coordinate_second", "normalized_coordinate_fourth",
        "radius_mean", "radius_variance", "radius_skew",
        "gram_grid_score", "gram_mean_abs", "gram_second", "gram_max_abs",
        "projection_mean", "projection_variance", "projection_excess_kurtosis",
        "projection_max_abs",
    ]
    return base + [f"random_projection_{index:03d}" for index in range(projection_count)]


def image_features(latent: np.ndarray, projections: np.ndarray) -> np.ndarray:
    """Map one [block,width] latent to one finite feature vector."""
    z = np.asarray(latent, dtype=np.float64)
    projections = np.asarray(projections, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] != z.shape[1]:
        raise ValueError("latent must be a square [block,width] matrix")
    if projections.ndim != 2 or projections.shape[1] != z.size:
        raise ValueError("projection dimension does not match latent")
    if not np.isfinite(z).all() or not np.isfinite(projections).all():
        raise ValueError("latent and projections must be finite")

    flat = z.reshape(-1)
    centered = flat - flat.mean()
    variance = float(np.mean(centered * centered))
    scale = np.sqrt(max(variance, np.finfo(np.float64).tiny))
    standardized = centered / scale

    radii = np.linalg.norm(z, axis=1)
    if np.any(radii == 0):
        raise ValueError("zero-norm block cannot be normalized")
    radius_centered = radii - radii.mean()
    radius_variance = float(np.mean(radius_centered * radius_centered))
    radius_scale = np.sqrt(max(radius_variance, np.finfo(np.float64).tiny))

    width = z.shape[1]
    unit = z / radii[:, None]
    scaled_unit = unit * np.sqrt(width)
    gram = unit @ unit.T
    upper = gram[np.triu_indices(len(gram), 1)]
    grid = (1.0 - upper) * width / 2.0
    grid_score = -float(np.mean(np.abs(grid - np.rint(grid))))

    projected = projections @ flat
    projected_centered = projected - projected.mean()
    projected_variance = float(np.mean(projected_centered * projected_centered))
    projected_scale = np.sqrt(max(projected_variance, np.finfo(np.float64).tiny))
    values = [
        float(flat.mean()), variance, float(np.mean(standardized ** 3)),
        float(np.mean(standardized ** 4) - 3.0), float(np.mean(np.abs(flat))),
        float(np.mean(scaled_unit ** 2)), float(np.mean(scaled_unit ** 4)),
        float(radii.mean()), radius_variance,
        float(np.mean((radius_centered / radius_scale) ** 3)),
        grid_score, float(np.mean(np.abs(upper))), float(np.mean(upper ** 2)),
        float(np.max(np.abs(upper))), float(projected.mean()), projected_variance,
        float(np.mean((projected_centered / projected_scale) ** 4) - 3.0),
        float(np.max(np.abs(projected))),
    ]
    result = np.asarray(values + projected.tolist(), dtype=np.float64)
    if not np.isfinite(result).all():
        raise FloatingPointError("non-finite image feature")
    return result


def fit_diagonal_discriminant(features: np.ndarray, labels: np.ndarray, ridge: float = 1e-3) -> dict:
    """Fit a deterministic image-level linear C2ST on the supplied rows."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int8).reshape(-1)
    if x.ndim != 2 or len(x) != len(y) or set(np.unique(y)) != {0, 1}:
        raise ValueError("features must be 2D and labels must contain both 0 and 1")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardized = (x - mean) / scale
    positive = standardized[y == 1]
    negative = standardized[y == 0]
    midpoint = 0.5 * (positive.mean(axis=0) + negative.mean(axis=0))
    within = 0.5 * (positive.var(axis=0) + negative.var(axis=0))
    weight = (positive.mean(axis=0) - negative.mean(axis=0)) / (within + float(ridge))
    return {"mean": mean, "scale": scale, "midpoint": midpoint, "weight": weight,
            "ridge": float(ridge)}


def discriminant_scores(model: dict, features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    standardized = (x - model["mean"]) / model["scale"]
    return (standardized - model["midpoint"]) @ model["weight"]


def cluster_bootstrap_auc(positive_scores: np.ndarray, negative_scores: np.ndarray,
                          positive_keys: np.ndarray, negative_keys: np.ndarray,
                          draws: int, seed: int) -> dict:
    """Bootstrap whole held-out keys, retaining all images within a sampled key."""
    positive_scores = np.asarray(positive_scores, dtype=np.float64)
    negative_scores = np.asarray(negative_scores, dtype=np.float64)
    positive_keys = np.asarray(positive_keys)
    negative_keys = np.asarray(negative_keys)
    keys = np.intersect1d(np.unique(positive_keys), np.unique(negative_keys))
    if len(keys) < 2 or draws < 1:
        raise ValueError("cluster bootstrap needs at least two shared keys and one draw")
    rng = np.random.default_rng(int(seed))
    samples = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        selected = rng.choice(keys, size=len(keys), replace=True)
        pos = np.concatenate([positive_scores[positive_keys == key] for key in selected])
        neg = np.concatenate([negative_scores[negative_keys == key] for key in selected])
        samples[draw] = binary_auc(pos, neg)
    return {
        "draws": int(draws), "seed": int(seed),
        "lower_2.5pct": float(np.quantile(samples, 0.025)),
        "median": float(np.quantile(samples, 0.5)),
        "upper_97.5pct": float(np.quantile(samples, 0.975)),
    }


def _squared_distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    distances = (x * x).sum(axis=1)[:, None] + (y * y).sum(axis=1)[None, :] - 2 * x @ y.T
    return np.maximum(distances, 0.0)


def mmd_bandwidth_from_train(train: np.ndarray) -> dict:
    x = np.asarray(train, dtype=np.float64)
    distances = _squared_distances(x, x)
    upper = distances[np.triu_indices(len(x), 1)]
    positive = upper[upper > 0]
    median_squared_distance = float(np.median(positive)) if len(positive) else 1.0
    gamma = 1.0 / max(2.0 * median_squared_distance, np.finfo(np.float64).tiny)
    return {"median_squared_distance": median_squared_distance, "gamma": float(gamma)}


def _mmd_from_kernel(kernel: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    first, second = np.flatnonzero(labels), np.flatnonzero(~labels)
    if not len(first) or not len(second):
        raise ValueError("MMD labels must contain both arms")
    value = (kernel[np.ix_(first, first)].mean() + kernel[np.ix_(second, second)].mean()
             - 2.0 * kernel[np.ix_(first, second)].mean())
    return float(max(value, 0.0))


def grouped_mmd_permutation(positive: np.ndarray, negative: np.ndarray,
                            positive_keys: np.ndarray, negative_keys: np.ndarray,
                            gamma: float) -> dict:
    """RBF MMD with exact whole-key label swaps on held-out paired key groups."""
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    positive_keys = np.asarray(positive_keys)
    negative_keys = np.asarray(negative_keys)
    keys = np.intersect1d(np.unique(positive_keys), np.unique(negative_keys))
    if len(keys) < 2:
        raise ValueError("grouped MMD needs at least two shared keys")
    for key in keys:
        if np.sum(positive_keys == key) != np.sum(negative_keys == key):
            raise ValueError("each key must have equal paired arm sizes")
    combined = np.vstack((positive, negative))
    group = np.concatenate((positive_keys, negative_keys))
    original = np.concatenate((np.ones(len(positive), dtype=bool),
                               np.zeros(len(negative), dtype=bool)))
    kernel = np.exp(-float(gamma) * _squared_distances(combined, combined))
    observed = _mmd_from_kernel(kernel, original)
    values = []
    for choices in product((False, True), repeat=len(keys)):
        permuted = original.copy()
        for key, swap in zip(keys, choices):
            if swap:
                mask = group == key
                permuted[mask] = ~permuted[mask]
        values.append(_mmd_from_kernel(kernel, permuted))
    values = np.asarray(values, dtype=np.float64)
    tolerance = 1e-12 * max(1.0, abs(observed))
    return {
        "mmd2_biased": observed,
        "gamma": float(gamma),
        "test_key_count": int(len(keys)),
        "enumerated_group_swaps": int(len(values)),
        "p_value_ge": float(np.mean(values >= observed - tolerance)),
        "permutation_min": float(values.min()),
        "permutation_median": float(np.median(values)),
        "permutation_max": float(values.max()),
    }


def grouped_feature_summary(features: np.ndarray, arms: np.ndarray, keys: np.ndarray,
                            names: list[str]) -> dict:
    x = np.asarray(features, dtype=np.float64)
    arms = np.asarray(arms)
    keys = np.asarray(keys)
    result = {}
    for arm in ARMS:
        by_key = {}
        for key in sorted(np.unique(keys[arms == arm]).tolist()):
            rows = x[(arms == arm) & (keys == key)]
            by_key[str(int(key))] = {
                "images": int(len(rows)),
                "mean": {name: float(value) for name, value in zip(names, rows.mean(axis=0))},
                "sample_sd": {name: float(value) for name, value in zip(
                    names, rows.std(axis=0, ddof=1) if len(rows) > 1 else np.zeros(x.shape[1]))},
            }
        result[arm] = by_key
    return result


def heldout_univariate_diagnostics(features: np.ndarray, arms: np.ndarray, keys: np.ndarray,
                                   names: list[str], test_keys: list[int],
                                   positive_arm: str) -> dict:
    """Report transparent single-feature effects on held-out keys only.

    AUC is oriented toward a larger feature value in the named positive arm.
    ``two_sided_separation`` is descriptive ``max(AUC, 1-AUC)`` and is not a
    separately fitted detector or a p-value.
    """
    x = np.asarray(features, dtype=np.float64)
    arms = np.asarray(arms)
    keys = np.asarray(keys)
    selected_names = (
        "coordinate_variance", "coordinate_excess_kurtosis",
        "normalized_coordinate_fourth", "radius_mean", "radius_variance",
        "gram_grid_score", "gram_mean_abs", "gram_second", "gram_max_abs",
        "projection_mean", "projection_variance", "projection_excess_kurtosis",
        "projection_max_abs",
    )
    test = np.isin(keys, test_keys)
    positive = test & (arms == positive_arm)
    negative = test & (arms == "gaussian")
    if not positive.any() or not negative.any():
        raise ValueError("held-out univariate diagnostics require both arms")
    result = {}
    for name in selected_names:
        index = names.index(name)
        auc = binary_auc(x[positive, index], x[negative, index])
        by_key = {
            str(int(key)): binary_auc(x[positive & (keys == key), index],
                                      x[negative & (keys == key), index])
            for key in sorted(np.unique(keys[test]).tolist())
        }
        result[name] = {
            "larger_value_auc": auc,
            "two_sided_separation": max(auc, 1.0 - auc),
            "positive_mean": float(x[positive, index].mean()),
            "gaussian_mean": float(x[negative, index].mean()),
            "mean_difference": float(x[positive, index].mean() - x[negative, index].mean()),
            "per_test_key_larger_value_auc": by_key,
        }
    return result


def analyze_contrast(features: np.ndarray, arms: np.ndarray, keys: np.ndarray,
                     train_keys: list[int], test_keys: list[int], positive_arm: str,
                     bootstrap_draws: int, bootstrap_seed: int,
                     names: list[str] | None = None) -> dict:
    """Fit on train keys and evaluate one arm against Gaussian on test keys."""
    x = np.asarray(features, dtype=np.float64)
    arms = np.asarray(arms)
    keys = np.asarray(keys)
    if set(train_keys) & set(test_keys):
        raise ValueError("train and test key sets must be disjoint")
    for split_name, split_keys in (("train", train_keys), ("test", test_keys)):
        for key in split_keys:
            positive_count = int(np.sum((keys == key) & (arms == positive_arm)))
            gaussian_count = int(np.sum((keys == key) & (arms == "gaussian")))
            if positive_count < 1 or positive_count != gaussian_count:
                raise ValueError(
                    f"{split_name} key {key} has unpaired/missing image groups: "
                    f"{positive_arm}={positive_count}, gaussian={gaussian_count}")
    relevant = np.isin(arms, (positive_arm, "gaussian"))
    train = relevant & np.isin(keys, train_keys)
    test = relevant & np.isin(keys, test_keys)
    labels_train = (arms[train] == positive_arm).astype(np.int8)
    model = fit_diagonal_discriminant(x[train], labels_train)
    scores = discriminant_scores(model, x[test])
    labels_test = arms[test] == positive_arm
    test_keys_array = keys[test]
    positive_scores = scores[labels_test]
    negative_scores = scores[~labels_test]
    positive_keys = test_keys_array[labels_test]
    negative_keys = test_keys_array[~labels_test]
    auc = binary_auc(positive_scores, negative_scores)
    per_key_auc = {
        str(int(key)): binary_auc(positive_scores[positive_keys == key],
                                  negative_scores[negative_keys == key])
        for key in sorted(np.unique(test_keys_array).tolist())
    }

    train_x = x[train]
    train_mean = train_x.mean(axis=0)
    train_scale = train_x.std(axis=0)
    train_scale = np.where(train_scale > 1e-12, train_scale, 1.0)
    standardized_train = (train_x - train_mean) / train_scale
    bandwidth = mmd_bandwidth_from_train(standardized_train)
    positive_test = (x[test][labels_test] - train_mean) / train_scale
    negative_test = (x[test][~labels_test] - train_mean) / train_scale
    mmd = grouped_mmd_permutation(positive_test, negative_test, positive_keys,
                                  negative_keys, bandwidth["gamma"])
    mmd["bandwidth_train_only"] = bandwidth
    result = {
        "positive_arm": positive_arm,
        "reference_arm": "gaussian",
        "train_keys": [int(value) for value in train_keys],
        "test_keys": [int(value) for value in test_keys],
        "train_images": int(np.sum(train)),
        "test_images": int(np.sum(test)),
        "heldout_auc": auc,
        "per_test_key_auc": per_key_auc,
        "heldout_auc_cluster_bootstrap": cluster_bootstrap_auc(
            positive_scores, negative_scores, positive_keys, negative_keys,
            bootstrap_draws, bootstrap_seed),
        "grouped_mmd": mmd,
        "c2st": {
            "kind": "diagonal linear discriminant",
            "ridge": model["ridge"],
            "fit_unit": "one feature row per image",
            "number_of_features": int(x.shape[1]),
        },
    }
    if names is not None:
        result["heldout_univariate"] = heldout_univariate_diagnostics(
            x, arms, keys, names, test_keys, positive_arm)
    return result
