"""Run the finite ESM sampler/source-latent detectability diagnostic."""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time

import numpy as np

if __package__:
    from . import detector
else:
    import detector


SOURCE = Path(__file__).resolve().parent
REPOSITORY = SOURCE.parents[1]
DEFAULT_PROTOCOL = SOURCE / "protocol.json"
if (SOURCE / "deps").is_dir():
    DEFAULT_MODULATION = SOURCE / "deps" / "modulation.py"
    DEFAULT_LEGACY_FIT = SOURCE / "deps" / "riemann_fit.py"
    DEFAULT_LEGACY_SCORE = SOURCE / "deps" / "ica_pilot.py"
else:
    DEFAULT_MODULATION = REPOSITORY / "experiments" / "revision" / "modulation.py"
    DEFAULT_LEGACY_FIT = REPOSITORY / "experiments" / "riemann_fit.py"
    DEFAULT_LEGACY_SCORE = REPOSITORY / "experiments" / "ica_pilot.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    sampling = protocol["sampling"]
    key_count = int(sampling["key_count"])
    train_keys = [int(value) for value in sampling["train_key_indices"]]
    test_keys = [int(value) for value in sampling["test_key_indices"]]
    if sorted(train_keys + test_keys) != list(range(key_count)) or set(train_keys) & set(test_keys):
        raise ValueError("train/test keys must be disjoint and partition range(key_count)")
    dimensions = protocol["dimensions"]
    if (dimensions["payload_bits"], dimensions["blocks"], dimensions["block_width"],
            dimensions["latent_dtype"]) != (512, 128, 128, "float64"):
        raise ValueError("this v1 protocol is fixed to the canonical 512-bit 128x128 float64 study")
    expected = key_count * int(sampling["images_per_key"])
    for name in ("expected_esm_images", "expected_gaussian_images", "expected_shared_frame_images"):
        if int(protocol["execution"][name]) != expected:
            raise ValueError(f"{name} disagrees with key/image budget")
    learned = protocol["appendix_f_learned_detector"]
    learned_total = len(learned["key_indices"]) * (
        int(learned["train_images_per_key"]) + int(learned["test_images_per_arm_key"]))
    for name in ("expected_appendix_f_esm_images",
                 "expected_appendix_f_shared_frame_images",
                 "expected_appendix_f_gaussian_draws"):
        if int(protocol["execution"][name]) != learned_total:
            raise ValueError(f"{name} disagrees with Appendix-F learned-detector budget")
    if set(learned["key_indices"]) & set(train_keys + test_keys):
        raise ValueError("Appendix-F learned-detector keys must be disjoint from generic C2ST keys")
    acceptance = protocol["analysis"]["positive_control_acceptance"]
    for name in ("cross_key_min_heldout_auc", "cross_key_min_gram_grid_auc",
                 "cross_key_max_grouped_mmd_p_value_ge", "appendix_f_min_per_key_auc"):
        value = float(acceptance[name])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"positive-control threshold {name} must lie in [0,1]")
    if float(acceptance["appendix_f_min_per_key_auc"]) != float(
            learned["positive_control_threshold"]):
        raise ValueError("cross-protocol Appendix-F positive-control thresholds disagree")
    layout = protocol["execution"]["remote_layout"]
    if (layout["smoke_attempt_id"], layout["formal_attempt_id"]) != (
            "smoke-primary", "formal-primary"):
        raise ValueError("v1 remote attempts are fixed to one canonical smoke and formal id")
    return protocol


def audit_canonical_source(protocol: dict, modulation_path: Path) -> dict:
    expected = protocol["canonical_modulation"]
    actual_hash = _sha256(modulation_path)
    if actual_hash != expected["sha256"]:
        raise ValueError(
            f"canonical modulation hash mismatch: expected {expected['sha256']}, got {actual_hash}")
    return {"path": str(modulation_path.resolve()), "sha256": actual_hash,
            "bytes": modulation_path.stat().st_size, "schema": expected["schema"]}


def audit_legacy_sources(protocol: dict, fit_path: Path, score_path: Path) -> dict:
    learned = protocol["appendix_f_learned_detector"]
    rows = {}
    for label, path, expected in (
            ("fit", fit_path, learned["fit_source_sha256"]),
            ("score", score_path, learned["score_source_sha256"])):
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"Appendix-F {label} source hash mismatch: expected {expected}, got {actual}")
        rows[label] = {"path": str(path.resolve()), "sha256": actual, "bytes": path.stat().st_size}
    return rows


def import_canonical_modulation(protocol: dict, modulation_path: Path):
    audit_canonical_source(protocol, modulation_path)
    spec = importlib.util.spec_from_file_location("esm_revision_canonical_modulation", modulation_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import canonical modulation from {modulation_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = protocol["canonical_modulation"]["required_entry_points"]
    missing = [name for name in required if not callable(getattr(module, name, None))]
    if missing:
        raise AttributeError(f"canonical modulation lacks entry points: {missing}")
    if getattr(module, "SCHEMA", None) != protocol["canonical_modulation"]["schema"]:
        raise ValueError("canonical modulation schema mismatch")
    if tuple(getattr(module, "LATENT_SHAPE", ())) != (128, 128):
        raise ValueError("canonical modulation latent shape mismatch")
    return module


def import_legacy_detector(protocol: dict, fit_path: Path, score_path: Path):
    """Import the two hash-pinned frozen Appendix-F implementation modules."""
    audit_legacy_sources(protocol, fit_path, score_path)
    experiments_path = str(fit_path.resolve().parent)
    inserted = experiments_path not in sys.path
    if inserted:
        sys.path.insert(0, experiments_path)
    try:
        modules = []
        for module_name, path in (("esm_appendix_f_fit", fit_path),
                                  ("esm_appendix_f_score", score_path)):
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot import frozen Appendix-F source from {path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules.append(module)
    finally:
        if inserted:
            sys.path.remove(experiments_path)
    fit_module, score_module = modules
    if not callable(getattr(fit_module, "fit", None)) or not callable(
            getattr(score_module, "features", None)):
        raise AttributeError("frozen Appendix-F fit/score entry points are missing")
    return fit_module, score_module


def _domain_bytes(domain: str, key_index: int, image_index: int | None = None) -> bytes:
    if not isinstance(domain, str) or not domain or domain.endswith("/"):
        raise ValueError("derivation domains must be nonempty strings without a trailing slash")
    suffix = f"/{key_index}" if image_index is None else f"/{key_index}/{image_index}"
    return hashlib.sha256((domain + suffix).encode("utf-8")).digest()


def descriptor(protocol: dict, key_index: int, image_index: int) -> dict:
    sampling = protocol["sampling"]
    key = _domain_bytes(sampling["key_domain"], key_index)
    payload_seed = int.from_bytes(_domain_bytes(sampling["payload_domain"], key_index)[:8], "little")
    payload = np.random.default_rng(payload_seed).integers(0, 2, 512, dtype=np.uint8)
    nonce = _domain_bytes(sampling["nonce_domain"], key_index, image_index)[:12]
    amplitude_seed = int.from_bytes(
        _domain_bytes(sampling["amplitude_domain"], key_index, image_index)[:8], "little")
    shared_nonce = _domain_bytes(sampling["shared_frame_domain"], key_index)[:12]
    return {"key": key, "payload": payload, "nonce": nonce,
            "amplitude_seed": amplitude_seed, "shared_nonce": shared_nonce}


def shared_frame_control(canonical, payload: np.ndarray, key: bytes, shared_nonce: bytes,
                         gaussian: np.ndarray, factors=None) -> tuple[np.ndarray, object]:
    """Use the canonical sampler/applicator with one frame broadcast to all rows."""
    signs = np.tile(2.0 * payload.astype(np.float64) - 1.0, 32).reshape(128, 128)
    sphere = signs * np.linalg.norm(gaussian, axis=1, keepdims=True) / np.sqrt(128.0)
    if factors is None:
        factors = canonical._factors(key, shared_nonce, blocks=1, width=128)
    latent = canonical._apply_factors(sphere, factors)
    return np.asarray(latent, dtype=np.float64), factors


def generate_dataset(protocol: dict, canonical, *, key_indices: list[int] | None = None,
                     images_per_key: int | None = None, projection_count: int | None = None,
                     progress=None) -> dict:
    sampling = protocol["sampling"]
    keys_to_run = (list(range(int(sampling["key_count"]))) if key_indices is None
                   else [int(value) for value in key_indices])
    count = int(sampling["images_per_key"] if images_per_key is None else images_per_key)
    if count < 1 or len(set(keys_to_run)) != len(keys_to_run):
        raise ValueError("key indices must be unique and images_per_key positive")
    projection_count = int(protocol["features"]["random_projection_count"]
                           if projection_count is None else projection_count)
    projections = detector.make_random_projections(
        int(protocol["features"]["random_projection_seed"]), projection_count, 128 * 128)
    names = detector.feature_names(projection_count)

    feature_rows, arm_rows, key_rows, image_rows = [], [], [], []
    input_hash_rows = []
    esm_nonces = set()
    shared_nonces = set()
    maximum_paired_radius_error = 0.0
    maximum_shared_radius_error = 0.0
    for key_index in keys_to_run:
        cached_shared_factors = None
        for image_index in range(count):
            item = descriptor(protocol, key_index, image_index)
            if item["nonce"] in esm_nonces:
                raise AssertionError("ESM nonce collision")
            esm_nonces.add(item["nonce"])
            shared_nonces.add(item["shared_nonce"])
            gaussian = np.random.default_rng(item["amplitude_seed"]).standard_normal((128, 128))
            gaussian = np.asarray(gaussian, dtype=np.float64)
            esm, state = canonical.encode("esm", item["payload"], item["key"], item["nonce"],
                                          item["amplitude_seed"])
            if state.get("schema") != protocol["canonical_modulation"]["schema"]:
                raise AssertionError("unexpected canonical ESM state schema")
            shared, cached_shared_factors = shared_frame_control(
                canonical, item["payload"], item["key"], item["shared_nonce"], gaussian,
                cached_shared_factors)
            paired_error = np.max(np.abs(np.sum(esm * esm, axis=1)
                                         - np.sum(gaussian * gaussian, axis=1)))
            shared_error = np.max(np.abs(np.sum(shared * shared, axis=1)
                                         - np.sum(gaussian * gaussian, axis=1)))
            maximum_paired_radius_error = max(maximum_paired_radius_error, float(paired_error))
            maximum_shared_radius_error = max(maximum_shared_radius_error, float(shared_error))
            for arm, latent in (("gaussian", gaussian), ("esm_unique_nonce", esm),
                                ("shared_frame_positive_control", shared)):
                feature_rows.append(detector.image_features(latent, projections))
                arm_rows.append(arm)
                key_rows.append(key_index)
                image_rows.append(image_index)
            input_hash_rows.append(hashlib.sha256(
                item["key"] + item["nonce"] + item["payload"].tobytes()
                + item["amplitude_seed"].to_bytes(8, "little")).hexdigest())
            if progress is not None:
                progress(key_index, image_index, len(keys_to_run) * count)
    expected_images = len(keys_to_run) * count
    if len(esm_nonces) != expected_images or len(shared_nonces) != len(keys_to_run):
        raise AssertionError("nonce cardinality check failed")
    features = np.asarray(feature_rows, dtype=np.float64)
    arms = np.asarray(arm_rows, dtype="U32")
    keys = np.asarray(key_rows, dtype=np.int16)
    images = np.asarray(image_rows, dtype=np.int16)
    if len(features) != 3 * expected_images or not np.isfinite(features).all():
        raise AssertionError("dataset row count or finiteness check failed")
    tolerance = float(protocol["execution"]["maximum_block_squared_norm_error_tolerance"])
    if maximum_paired_radius_error > tolerance or maximum_shared_radius_error > tolerance:
        raise AssertionError(
            "canonical pairing no longer preserves the predeclared block squared norms: "
            f"ESM error={maximum_paired_radius_error}, shared error={maximum_shared_radius_error}, "
            f"tolerance={tolerance}")
    return {
        "features": features, "arms": arms, "keys": keys, "images": images,
        "feature_names": names,
        "input_descriptor_sha256": np.asarray(input_hash_rows, dtype="U64"),
        "checks": {
            "key_count": len(keys_to_run), "images_per_key": count,
            "images_per_arm": expected_images,
            "unique_esm_nonces": len(esm_nonces),
            "unique_shared_frame_nonces": len(shared_nonces),
            "maximum_esm_vs_gaussian_block_squared_norm_error": maximum_paired_radius_error,
            "maximum_shared_vs_gaussian_block_squared_norm_error": maximum_shared_radius_error,
            "maximum_block_squared_norm_error_tolerance": tolerance,
            "all_features_finite": True,
        },
    }


def run_appendix_f_learned(protocol: dict, canonical, fit_callable, score_callable, *,
                           key_indices: list[int] | None = None,
                           train_images: int | None = None,
                           test_images: int | None = None,
                           iterations: int | None = None,
                           progress=None) -> dict:
    """Rerun the hash-pinned Appendix-F learner with within-key image splits.

    The frozen implementation expects matrices whose columns are blocks.  ESM
    uses row blocks, so the only layout adaptation is a transpose before fit or
    scoring.  No Gaussian or test image is supplied to ``fit_callable``.
    """
    learned = protocol["appendix_f_learned_detector"]
    selected_keys = ([int(value) for value in learned["key_indices"]]
                     if key_indices is None else [int(value) for value in key_indices])
    n_train = int(learned["train_images_per_key"] if train_images is None else train_images)
    n_test = int(learned["test_images_per_arm_key"] if test_images is None else test_images)
    fit_iterations = int(learned["fit_iterations"] if iterations is None else iterations)
    if len(set(selected_keys)) != len(selected_keys) or n_train < 2 or n_test < 1:
        raise ValueError("learned-detector keys must be unique, train>=2, and test>=1")
    offset = int(learned["image_index_offset"])
    tolerance = float(protocol["execution"]["maximum_block_squared_norm_error_tolerance"])
    rows = []
    all_nonces = set()
    completed = 0
    total_descriptors = len(selected_keys) * (n_train + n_test)
    maximum_esm_error = 0.0
    maximum_shared_error = 0.0
    for key_index in selected_keys:
        esm_rows, shared_rows, gaussian_rows, hashes = [], [], [], []
        cached_shared_factors = None
        for local_index in range(n_train + n_test):
            image_index = offset + local_index
            item = descriptor(protocol, key_index, image_index)
            payload_seed = int.from_bytes(
                _domain_bytes(learned["payload_domain"], key_index, image_index)[:8], "little")
            payload = np.random.default_rng(payload_seed).integers(0, 2, 512, dtype=np.uint8)
            if item["nonce"] in all_nonces:
                raise AssertionError("learned-detector ESM nonce collision")
            all_nonces.add(item["nonce"])
            gaussian = np.random.default_rng(item["amplitude_seed"]).standard_normal((128, 128))
            gaussian = np.asarray(gaussian, dtype=np.float64)
            esm, state = canonical.encode(
                "esm", payload, item["key"], item["nonce"], item["amplitude_seed"])
            if state.get("schema") != protocol["canonical_modulation"]["schema"]:
                raise AssertionError("unexpected canonical ESM state schema in learned detector")
            shared, cached_shared_factors = shared_frame_control(
                canonical, payload, item["key"], item["shared_nonce"], gaussian,
                cached_shared_factors)
            esm = np.asarray(esm, dtype=np.float64)
            maximum_esm_error = max(maximum_esm_error, float(np.max(np.abs(
                np.sum(esm * esm, axis=1) - np.sum(gaussian * gaussian, axis=1)))))
            maximum_shared_error = max(maximum_shared_error, float(np.max(np.abs(
                np.sum(shared * shared, axis=1) - np.sum(gaussian * gaussian, axis=1)))))
            esm_rows.append(esm)
            shared_rows.append(shared)
            gaussian_rows.append(gaussian)
            hashes.append(hashlib.sha256(
                item["key"] + item["nonce"] + payload.tobytes()
                + item["amplitude_seed"].to_bytes(8, "little")).hexdigest())
            completed += 1
            if progress is not None:
                progress(completed, total_descriptors)

        arrays = {
            "esm_unique_nonce": np.stack(esm_rows),
            "shared_frame_positive_control": np.stack(shared_rows),
        }
        gaussian_test = np.stack(gaussian_rows[n_train:]).transpose(0, 2, 1)
        key_result = {
            "key_index": key_index,
            "train_images": n_train,
            "test_images_per_arm": n_test,
            "train_descriptor_sha256": hashlib.sha256(
                "".join(hashes[:n_train]).encode("ascii")).hexdigest(),
            "test_descriptor_sha256": hashlib.sha256(
                "".join(hashes[n_train:]).encode("ascii")).hexdigest(),
            "arms": {},
        }
        for arm, values in arrays.items():
            # Frozen Appendix-F code consumes [image, coordinate, block].
            train_column_layout = values[:n_train].transpose(0, 2, 1)
            test_column_layout = values[n_train:].transpose(0, 2, 1)
            matrix, metadata = fit_callable(
                train_column_layout, seed=int(learned["fit_seed"]),
                iterations=fit_iterations)
            positive_scores = np.asarray(score_callable(test_column_layout, matrix), dtype=np.float64)
            gaussian_scores = np.asarray(score_callable(gaussian_test, matrix), dtype=np.float64)
            if (positive_scores.shape != (n_test,) or gaussian_scores.shape != (n_test,)
                    or not np.isfinite(positive_scores).all()
                    or not np.isfinite(gaussian_scores).all()):
                raise AssertionError("frozen Appendix-F scorer returned invalid image-level scores")
            key_result["arms"][arm] = {
                "heldout_auc": detector.binary_auc(positive_scores, gaussian_scores),
                "positive_scores": positive_scores.tolist(),
                "gaussian_scores": gaussian_scores.tolist(),
                "fit_metadata": metadata,
            }
        rows.append(key_result)

    if len(all_nonces) != total_descriptors:
        raise AssertionError("learned-detector nonce cardinality check failed")
    if maximum_esm_error > tolerance or maximum_shared_error > tolerance:
        raise AssertionError(
            "Appendix-F learned-detector inputs violate paired block squared norms: "
            f"ESM error={maximum_esm_error}, shared error={maximum_shared_error}, "
            f"tolerance={tolerance}")
    summaries = {}
    for arm in ("esm_unique_nonce", "shared_frame_positive_control"):
        aucs = [row["arms"][arm]["heldout_auc"] for row in rows]
        summaries[arm] = {
            "per_key_auc": {str(row["key_index"]): row["arms"][arm]["heldout_auc"]
                            for row in rows},
            "arithmetic_mean_auc": float(np.mean(aucs)),
            "minimum_auc": float(np.min(aucs)),
            "maximum_auc": float(np.max(aucs)),
        }
    threshold = float(learned["positive_control_threshold"])
    positive_control_pass = all(
        value >= threshold
        for value in summaries["shared_frame_positive_control"]["per_key_auc"].values())
    return {
        "status": "complete",
        "algorithm": "hash-pinned Appendix-F monotone quartic fit plus normalized fourth-power score",
        "fit_seed": int(learned["fit_seed"]),
        "fit_iterations": fit_iterations,
        "key_indices": selected_keys,
        "train_images_per_key": n_train,
        "test_images_per_arm_key": n_test,
        "payload_policy": learned["payload_policy"],
        "layout_adapter": learned["layout_adapter"],
        "unique_esm_nonces": len(all_nonces),
        "maximum_esm_vs_gaussian_block_squared_norm_error": maximum_esm_error,
        "maximum_shared_vs_gaussian_block_squared_norm_error": maximum_shared_error,
        "maximum_block_squared_norm_error_tolerance": tolerance,
        "summaries": summaries,
        "positive_control_threshold": threshold,
        "positive_control_passed_every_key": positive_control_pass,
        "per_key": rows,
        "scope": learned["interpretation"],
    }


def analyze(protocol: dict, dataset: dict, train_keys: list[int], test_keys: list[int],
            bootstrap_draws: int | None = None) -> dict:
    analysis = protocol["analysis"]
    draws = int(analysis["test_auc_cluster_bootstrap_draws"]
                if bootstrap_draws is None else bootstrap_draws)
    result = {
        "primary": detector.analyze_contrast(
            dataset["features"], dataset["arms"], dataset["keys"], train_keys, test_keys,
            "esm_unique_nonce", draws, int(analysis["test_auc_cluster_bootstrap_seed"]),
            dataset["feature_names"]),
        "positive_control": detector.analyze_contrast(
            dataset["features"], dataset["arms"], dataset["keys"], train_keys, test_keys,
            "shared_frame_positive_control", draws,
            int(analysis["test_auc_cluster_bootstrap_seed"]) + 1,
            dataset["feature_names"]),
        "grouped_feature_summary": detector.grouped_feature_summary(
            dataset["features"], dataset["arms"], dataset["keys"], dataset["feature_names"]),
    }
    return result


def interpretability_gate(protocol: dict, analysis_result: dict) -> dict:
    """Evaluate the predeclared positive-control power checks for formal interpretation."""
    acceptance = protocol["analysis"]["positive_control_acceptance"]
    cross_key = analysis_result["positive_control"]
    observed_auc = float(cross_key["heldout_auc"])
    observed_grid_auc = float(
        cross_key["heldout_univariate"]["gram_grid_score"]["larger_value_auc"])
    observed_mmd_p = float(cross_key["grouped_mmd"]["p_value_ge"])
    appendix = analysis_result["appendix_f_learned_detector"]
    checks = {
        "cross_key_heldout_auc": {
            "observed": observed_auc,
            "criterion": ">=",
            "threshold": float(acceptance["cross_key_min_heldout_auc"]),
            "passed": observed_auc >= float(acceptance["cross_key_min_heldout_auc"]),
        },
        "cross_key_gram_grid_auc": {
            "observed": observed_grid_auc,
            "criterion": ">=",
            "threshold": float(acceptance["cross_key_min_gram_grid_auc"]),
            "passed": observed_grid_auc >= float(acceptance["cross_key_min_gram_grid_auc"]),
        },
        "cross_key_grouped_mmd_p_value_ge": {
            "observed": observed_mmd_p,
            "criterion": "<=",
            "threshold": float(acceptance["cross_key_max_grouped_mmd_p_value_ge"]),
            "passed": observed_mmd_p <= float(
                acceptance["cross_key_max_grouped_mmd_p_value_ge"]),
        },
        "appendix_f_every_key_auc": {
            "observed_minimum": float(
                appendix["summaries"]["shared_frame_positive_control"]["minimum_auc"]),
            "criterion": ">= for every key",
            "threshold": float(acceptance["appendix_f_min_per_key_auc"]),
            "passed": bool(appendix["positive_control_passed_every_key"]),
        },
    }
    return {
        "schema": "esm-detector-interpretability-gate-v1",
        "checks": checks,
        "all_positive_controls_passed": all(row["passed"] for row in checks.values()),
        "rule": acceptance["rule"],
    }


def plan(protocol_path: Path, modulation_path: Path, fit_path: Path,
         score_path: Path, smoke: bool) -> dict:
    protocol = load_protocol(protocol_path)
    canonical = audit_canonical_source(protocol, modulation_path)
    legacy_sources = audit_legacy_sources(protocol, fit_path, score_path)
    if smoke:
        key_count, images, train_keys, test_keys, projections = 4, 2, [0, 1], [2, 3], 4
        learned_keys, learned_train, learned_test, learned_iterations = [16, 17], 4, 2, 2
    else:
        key_count = int(protocol["sampling"]["key_count"])
        images = int(protocol["sampling"]["images_per_key"])
        train_keys = protocol["sampling"]["train_key_indices"]
        test_keys = protocol["sampling"]["test_key_indices"]
        projections = int(protocol["features"]["random_projection_count"])
        learned = protocol["appendix_f_learned_detector"]
        learned_keys = learned["key_indices"]
        learned_train = int(learned["train_images_per_key"])
        learned_test = int(learned["test_images_per_arm_key"])
        learned_iterations = int(learned["fit_iterations"])
    return {
        "study_id": protocol["study_id"], "protocol_version": protocol["protocol_version"],
        "mode": "smoke" if smoke else "formal", "canonical_modulation": canonical,
        "appendix_f_sources": legacy_sources,
        "key_count": key_count, "images_per_key": images,
        "train_keys": train_keys, "test_keys": test_keys,
        "random_projection_count": projections,
        "images_per_arm": key_count * images, "total_image_level_observations": 3 * key_count * images,
        "appendix_f_learned_detector": {
            "keys": learned_keys, "train_images_per_key": learned_train,
            "test_images_per_arm_key": learned_test, "fit_iterations": learned_iterations,
            "generated_descriptors": len(learned_keys) * (learned_train + learned_test),
            "fits": 2 * len(learned_keys),
        },
        "statistical_unit": protocol["analysis"]["statistical_unit"],
        "will_submit_remote_job": False,
    }


def _jsonable_result(protocol: dict, protocol_path: Path, modulation_path: Path,
                     fit_path: Path, score_path: Path, dataset: dict,
                     analysis_result: dict, mode: str, started: float) -> dict:
    numpy_configuration = io.StringIO()
    with contextlib.redirect_stdout(numpy_configuration):
        np.show_config()
    try:
        import scipy
        scipy_version = scipy.__version__
    except Exception as error:  # pragma: no cover - production dependency gate
        scipy_version = "unavailable: " + repr(error)
    try:
        import torch
        torch_version = torch.__version__
        torch_threads = torch.get_num_threads()
    except Exception as error:  # pragma: no cover - production dependency gate
        torch_version = "unavailable: " + repr(error)
        torch_threads = None
    try:
        import Crypto
        crypto_version = getattr(Crypto, "__version__", None)
        if crypto_version is None:
            crypto_version = importlib.metadata.version("pycryptodome")
    except Exception as error:  # pragma: no cover - production dependency gate
        crypto_version = "unavailable: " + repr(error)
    try:
        from threadpoolctl import threadpool_info
        threadpools = threadpool_info()
    except Exception as error:  # pragma: no cover - optional diagnostic only
        threadpools = {"unavailable": repr(error)}
    return {
        "status": "complete",
        "study_id": protocol["study_id"],
        "protocol_version": protocol["protocol_version"],
        "mode": mode,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "source": {
            "run_detector_sha256": _sha256(Path(__file__)),
            "detector_sha256": _sha256(SOURCE / "detector.py"),
            "protocol_sha256": _sha256(protocol_path),
            "canonical_modulation": audit_canonical_source(protocol, modulation_path),
            "appendix_f": audit_legacy_sources(protocol, fit_path, score_path),
        },
        "runtime": {
            "python": sys.version,
            "python_executable": sys.executable,
            "numpy": np.__version__,
            "scipy": scipy_version,
            "torch": torch_version,
            "pycryptodome": crypto_version,
            "torch_num_threads_at_report": torch_threads,
            "threadpools": threadpools,
            "numpy_configuration": numpy_configuration.getvalue(),
            "thread_environment": {
                name: os.environ.get(name) for name in (
                    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE")
            },
            "argv": sys.argv,
            "platform": platform.platform(),
            "hostname": platform.node(),
            "pid": os.getpid(),
        },
        "checks": dataset["checks"],
        "feature_names": dataset["feature_names"],
        "analysis": analysis_result,
        "scope": protocol["analysis"]["interpretation"],
    }


def write_fresh_output(output: Path, protocol: dict, protocol_path: Path, modulation_path: Path,
                       dataset: dict, result: dict, fit_path: Path = DEFAULT_LEGACY_FIT,
                       score_path: Path = DEFAULT_LEGACY_SCORE) -> None:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + ".tmp-", dir=output.parent))
    try:
        (temporary / "protocol.snapshot.json").write_bytes(
            (json.dumps(protocol, indent=2) + "\n").encode("utf-8"))
        (temporary / "source-provenance.json").write_bytes((json.dumps({
            "run_detector.py": _sha256(Path(__file__)),
            "detector.py": _sha256(SOURCE / "detector.py"),
            "protocol.json": _sha256(protocol_path),
            "canonical_modulation.py": _sha256(modulation_path),
            "appendix_f_fit.py": _sha256(fit_path),
            "appendix_f_score.py": _sha256(score_path),
        }, indent=2) + "\n").encode("utf-8"))
        np.savez_compressed(
            temporary / "image-level-features.npz", features=dataset["features"],
            arms=dataset["arms"], keys=dataset["keys"], images=dataset["images"],
            feature_names=np.asarray(dataset["feature_names"], dtype="U64"),
            input_descriptor_sha256=dataset["input_descriptor_sha256"])
        (temporary / "result.json").write_bytes(
            (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--modulation", type=Path, default=DEFAULT_MODULATION)
    parser.add_argument("--appendix-f-fit", type=Path, default=DEFAULT_LEGACY_FIT)
    parser.add_argument("--appendix-f-score", type=Path, default=DEFAULT_LEGACY_SCORE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    protocol = load_protocol(args.protocol)
    planned = plan(args.protocol, args.modulation, args.appendix_f_fit,
                   args.appendix_f_score, args.smoke)
    if args.dry_run:
        print(json.dumps(planned, indent=2))
        return 0
    if args.output is None:
        parser.error("--output is required unless --dry-run is used")

    started = time.time()
    canonical = import_canonical_modulation(protocol, args.modulation)
    fit_module, score_module = import_legacy_detector(
        protocol, args.appendix_f_fit, args.appendix_f_score)
    if args.smoke:
        key_indices, images, projections, train_keys, test_keys, draws = (
            [0, 1, 2, 3], 2, 4, [0, 1], [2, 3], 100)
        learned_keys, learned_train, learned_test, learned_iterations = [16, 17], 4, 2, 2
    else:
        key_indices = list(range(int(protocol["sampling"]["key_count"])))
        images = int(protocol["sampling"]["images_per_key"])
        projections = int(protocol["features"]["random_projection_count"])
        train_keys = [int(value) for value in protocol["sampling"]["train_key_indices"]]
        test_keys = [int(value) for value in protocol["sampling"]["test_key_indices"]]
        draws = None
        learned = protocol["appendix_f_learned_detector"]
        learned_keys = [int(value) for value in learned["key_indices"]]
        learned_train = int(learned["train_images_per_key"])
        learned_test = int(learned["test_images_per_arm_key"])
        learned_iterations = int(learned["fit_iterations"])

    completed = 0
    def progress(key_index, image_index, total):
        nonlocal completed
        completed += 1
        if completed == total or completed % max(1, total // 20) == 0:
            print(f"generated {completed}/{total} paired descriptors", flush=True)

    dataset = generate_dataset(protocol, canonical, key_indices=key_indices,
                               images_per_key=images, projection_count=projections,
                               progress=progress)
    analysis_result = analyze(protocol, dataset, train_keys, test_keys, draws)
    def learned_progress(done, total):
        if done == total or done % max(1, total // 20) == 0:
            print(f"generated Appendix-F descriptor {done}/{total}", flush=True)
    analysis_result["appendix_f_learned_detector"] = run_appendix_f_learned(
        protocol, canonical, fit_module.fit, score_module.features,
        key_indices=learned_keys, train_images=learned_train,
        test_images=learned_test, iterations=learned_iterations,
        progress=learned_progress)
    analysis_result["interpretability_gate"] = interpretability_gate(
        protocol, analysis_result)
    result = _jsonable_result(
        protocol, args.protocol, args.modulation, args.appendix_f_fit,
        args.appendix_f_score, dataset, analysis_result,
        "smoke" if args.smoke else "formal", started)
    write_fresh_output(
        args.output, protocol, args.protocol, args.modulation, dataset, result,
        args.appendix_f_fit, args.appendix_f_score)
    print(json.dumps({
        "status": "complete", "output": str(args.output.resolve()),
        "primary_heldout_auc": analysis_result["primary"]["heldout_auc"],
        "primary_grouped_mmd_p": analysis_result["primary"]["grouped_mmd"]["p_value_ge"],
        "positive_control_heldout_auc": analysis_result["positive_control"]["heldout_auc"],
        "positive_control_grouped_mmd_p": analysis_result["positive_control"]["grouped_mmd"]["p_value_ge"],
        "appendix_f_esm_per_key_auc": analysis_result["appendix_f_learned_detector"]
            ["summaries"]["esm_unique_nonce"]["per_key_auc"],
        "appendix_f_positive_control_passed_every_key": analysis_result
            ["appendix_f_learned_detector"]["positive_control_passed_every_key"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
