import json
import copy
import hashlib
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import unittest

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
import detector
import execution_contract
import run_detector
import stage_bundle


def dependency_paths():
    if (SOURCE / "deps").is_dir():
        return (SOURCE / "deps" / "modulation.py", SOURCE / "deps" / "riemann_fit.py",
                SOURCE / "deps" / "ica_pilot.py")
    experiments = SOURCE.parent
    return (experiments / "revision" / "modulation.py", experiments / "riemann_fit.py",
            experiments / "ica_pilot.py")


class FakeCanonical:
    """Cheap dependency injection; integration with Crypto is a separate smoke run."""
    SCHEMA = "esm-revision-512-v1"
    LATENT_SHAPE = (128, 128)

    @staticmethod
    def encode(method, message, key, nonce, amplitude_seed):
        if method != "esm":
            raise ValueError(method)
        latent = np.random.default_rng(amplitude_seed).standard_normal((128, 128))
        return latent, {"schema": FakeCanonical.SCHEMA}

    @staticmethod
    def _factors(key, nonce, blocks=128, width=128):
        return (blocks, width)

    @staticmethod
    def _apply_factors(values, factors):
        return np.array(values, dtype=np.float64, copy=True)


class SpyCanonical(FakeCanonical):
    encode_calls = []
    factor_calls = []

    @classmethod
    def reset(cls):
        cls.encode_calls = []
        cls.factor_calls = []

    @classmethod
    def encode(cls, method, message, key, nonce, amplitude_seed):
        cls.encode_calls.append((method, key, nonce, int(amplitude_seed)))
        return super().encode(method, message, key, nonce, amplitude_seed)

    @classmethod
    def _factors(cls, key, nonce, blocks=128, width=128):
        cls.factor_calls.append((key, nonce, blocks, width))
        return super()._factors(key, nonce, blocks, width)


class BrokenNormCanonical(FakeCanonical):
    @staticmethod
    def encode(method, message, key, nonce, amplitude_seed):
        latent, state = FakeCanonical.encode(method, message, key, nonce, amplitude_seed)
        return 2.0 * latent, state


def fake_appendix_f_fit(train, seed=201, iterations=400):
    if train.ndim != 3 or train.shape[1:] != (128, 128):
        raise AssertionError("unexpected frozen-fit layout")
    return np.eye(128), {"seed": seed, "iterations": iterations, "fixture": True}


def fake_appendix_f_score(values, matrix):
    normalized = values / np.linalg.norm(values, axis=1, keepdims=True) * np.sqrt(128)
    transformed = np.einsum("bkn,kl->bnl", normalized, matrix)
    return -np.mean(transformed ** 4, axis=(1, 2))


def make_tiny_bundle(root, replacements=None):
    files = {
        "run_detector.py": b"run\n", "detector.py": b"detector\n",
        "protocol.json": b"{}\n", "deps/modulation.py": b"modulation\n",
        "deps/riemann_fit.py": b"fit\n", "deps/ica_pilot.py": b"score\n",
    }
    files.update(replacements or {})
    records, lines = [], []
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        records.append({"bundle_path": name, "size": len(content), "sha256": digest})
        lines.append(f"{digest}  {name}\n")
    (root / "source.sha256").write_text("".join(lines), encoding="utf-8")
    digest = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return digest, {row["bundle_path"]: row["sha256"] for row in records}


def tiny_result(hashes, mode="smoke", controls_pass=True):
    return {
        "status": "complete", "mode": mode,
        "source": {
            "run_detector_sha256": hashes["run_detector.py"],
            "detector_sha256": hashes["detector.py"],
            "protocol_sha256": hashes["protocol.json"],
            "canonical_modulation": {"sha256": hashes["deps/modulation.py"]},
            "appendix_f": {
                "fit": {"sha256": hashes["deps/riemann_fit.py"]},
                "score": {"sha256": hashes["deps/ica_pilot.py"]},
            },
        },
        "analysis": {"interpretability_gate": {
            "all_positive_controls_passed": controls_pass,
            "checks": {}, "rule": "fixture",
        }},
    }


class DetectorUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = run_detector.load_protocol(
            Path(__file__).resolve().parents[1] / "protocol.json")

    def test_auc_ties_and_orientation(self):
        self.assertEqual(detector.binary_auc(np.ones(4), np.ones(5)), 0.5)
        self.assertEqual(detector.binary_auc(np.arange(5) + 10, np.arange(5)), 1.0)
        self.assertEqual(detector.binary_auc(np.arange(5), np.arange(5) + 10), 0.0)

    def test_feature_vector_and_grid_positive_control(self):
        projection = detector.make_random_projections(1, 4, 128 * 128)
        gaussian = np.random.default_rng(2).standard_normal((128, 128))
        signs = 2 * np.random.default_rng(3).integers(0, 2, (128, 128)) - 1
        radii = np.linalg.norm(gaussian, axis=1, keepdims=True)
        shared = signs * radii / np.sqrt(128)
        gaussian_features = detector.image_features(gaussian, projection)
        shared_features = detector.image_features(shared, projection)
        names = detector.feature_names(4)
        grid_index = names.index("gram_grid_score")
        self.assertEqual(len(gaussian_features), len(names))
        self.assertTrue(np.isfinite(shared_features).all())
        self.assertGreater(shared_features[grid_index], gaussian_features[grid_index] + 0.1)

    def test_generated_rows_are_image_level_paired_and_nonce_unique(self):
        data = run_detector.generate_dataset(
            self.protocol, FakeCanonical, key_indices=[0, 1, 2, 3],
            images_per_key=2, projection_count=4)
        self.assertEqual(data["features"].shape, (24, len(detector.feature_names(4))))
        self.assertEqual(data["checks"]["unique_esm_nonces"], 8)
        self.assertEqual(data["checks"]["unique_shared_frame_nonces"], 4)
        self.assertLess(data["checks"]["maximum_esm_vs_gaussian_block_squared_norm_error"], 1e-12)
        for key in range(4):
            for image in range(2):
                gaussian = data["features"][(data["arms"] == "gaussian")
                                             & (data["keys"] == key)
                                             & (data["images"] == image)]
                esm = data["features"][(data["arms"] == "esm_unique_nonce")
                                        & (data["keys"] == key)
                                        & (data["images"] == image)]
                np.testing.assert_array_equal(gaussian, esm)

    def test_protocol_domains_drive_descriptors_and_canonical_calls(self):
        changed = copy.deepcopy(self.protocol)
        baseline = run_detector.descriptor(self.protocol, 0, 0)
        changed["sampling"]["key_domain"] += "-changed"
        modified = run_detector.descriptor(changed, 0, 0)
        self.assertNotEqual(baseline["key"], modified["key"])
        self.assertEqual(baseline["nonce"], modified["nonce"])

        SpyCanonical.reset()
        run_detector.generate_dataset(
            self.protocol, SpyCanonical, key_indices=[0, 1], images_per_key=3,
            projection_count=2)
        self.assertEqual(len(SpyCanonical.encode_calls), 6)
        self.assertEqual(len({call[2] for call in SpyCanonical.encode_calls}), 6)
        self.assertTrue(all(call[0] == "esm" for call in SpyCanonical.encode_calls))
        self.assertEqual(len(SpyCanonical.factor_calls), 2)
        self.assertTrue(all(call[2:] == (1, 128) for call in SpyCanonical.factor_calls))

    def test_radius_pairing_fails_closed(self):
        with self.assertRaisesRegex(AssertionError, "block squared norms"):
            run_detector.generate_dataset(
                self.protocol, BrokenNormCanonical, key_indices=[0, 1],
                images_per_key=1, projection_count=2)

    def test_appendix_f_rerun_uses_within_key_disjoint_images_and_positive_control(self):
        result = run_detector.run_appendix_f_learned(
            self.protocol, FakeCanonical, fake_appendix_f_fit, fake_appendix_f_score,
            key_indices=[16, 17], train_images=4, test_images=2, iterations=2)
        self.assertEqual(result["unique_esm_nonces"], 12)
        self.assertEqual(result["fit_iterations"], 2)
        self.assertTrue(result["positive_control_passed_every_key"])
        self.assertEqual(
            set(result["summaries"]["shared_frame_positive_control"]["per_key_auc"]),
            {"16", "17"})
        for row in result["per_key"]:
            self.assertNotEqual(row["train_descriptor_sha256"], row["test_descriptor_sha256"])
            self.assertEqual(
                row["arms"]["esm_unique_nonce"]["fit_metadata"]["iterations"], 2)

    def test_interpretability_gate_is_predeclared_and_fail_closed(self):
        threshold = self.protocol["analysis"]["positive_control_acceptance"]
        analysis = {
            "positive_control": {
                "heldout_auc": threshold["cross_key_min_heldout_auc"],
                "heldout_univariate": {"gram_grid_score": {
                    "larger_value_auc": threshold["cross_key_min_gram_grid_auc"]}},
                "grouped_mmd": {"p_value_ge": threshold["cross_key_max_grouped_mmd_p_value_ge"]},
            },
            "appendix_f_learned_detector": {
                "positive_control_passed_every_key": True,
                "summaries": {"shared_frame_positive_control": {"minimum_auc": 0.9}},
            },
        }
        self.assertTrue(run_detector.interpretability_gate(
            self.protocol, analysis)["all_positive_controls_passed"])
        analysis["positive_control"]["heldout_auc"] = 0.5
        self.assertFalse(run_detector.interpretability_gate(
            self.protocol, analysis)["all_positive_controls_passed"])

    def test_group_split_c2st_and_mmd_use_disjoint_keys(self):
        rng = np.random.default_rng(4)
        rows, arms, keys = [], [], []
        for key in range(6):
            for _ in range(5):
                base = rng.standard_normal(3)
                rows.extend((base, base + np.array([4.0, 0.0, 0.0])))
                arms.extend(("gaussian", "esm_unique_nonce"))
                keys.extend((key, key))
        result = detector.analyze_contrast(
            np.asarray(rows), np.asarray(arms), np.asarray(keys), [0, 1, 2], [3, 4, 5],
            "esm_unique_nonce", bootstrap_draws=50, bootstrap_seed=5)
        self.assertEqual(set(result["train_keys"]) & set(result["test_keys"]), set())
        self.assertGreater(result["heldout_auc"], 0.9)
        self.assertEqual(result["grouped_mmd"]["enumerated_group_swaps"], 8)
        missing = np.asarray(keys) != 5
        with self.assertRaisesRegex(ValueError, "unpaired/missing"):
            detector.analyze_contrast(
                np.asarray(rows)[missing], np.asarray(arms)[missing], np.asarray(keys)[missing],
                [0, 1, 2], [3, 4, 5], "esm_unique_nonce", 10, 6)

    def test_univariate_grid_detector_is_reported_without_coordinate_pseudoreplication(self):
        data = run_detector.generate_dataset(
            self.protocol, FakeCanonical, key_indices=[0, 1, 2, 3],
            images_per_key=2, projection_count=4)
        diagnostics = detector.heldout_univariate_diagnostics(
            data["features"], data["arms"], data["keys"], data["feature_names"],
            [2, 3], "shared_frame_positive_control")
        self.assertIn("gram_grid_score", diagnostics)
        self.assertEqual(set(diagnostics["gram_grid_score"]["per_test_key_larger_value_auc"]),
                         {"2", "3"})
        self.assertGreater(diagnostics["gram_grid_score"]["larger_value_auc"], 0.99)

    def test_output_is_fresh_and_contains_image_level_features(self):
        data = run_detector.generate_dataset(
            self.protocol, FakeCanonical, key_indices=[0, 1, 2, 3],
            images_per_key=1, projection_count=2)
        result = {"status": "fixture"}
        protocol_path = Path(__file__).resolve().parents[1] / "protocol.json"
        canonical_path, _, _ = dependency_paths()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "new-output"
            run_detector.write_fresh_output(
                output, self.protocol, protocol_path, canonical_path, data, result)
            self.assertTrue((output / "result.json").is_file())
            with np.load(output / "image-level-features.npz", allow_pickle=False) as stored:
                self.assertEqual(stored["features"].shape[0], 12)
            with self.assertRaises(FileExistsError):
                run_detector.write_fresh_output(
                    output, self.protocol, protocol_path, canonical_path, data, result)


class ProtocolTests(unittest.TestCase):
    def test_protocol_budget_and_canonical_hash(self):
        protocol_path = Path(__file__).resolve().parents[1] / "protocol.json"
        protocol = run_detector.load_protocol(protocol_path)
        canonical, fit_path, score_path = dependency_paths()
        audit = run_detector.audit_canonical_source(protocol, canonical)
        self.assertEqual(audit["sha256"], protocol["canonical_modulation"]["sha256"])
        legacy = run_detector.audit_legacy_sources(
            protocol, fit_path, score_path)
        self.assertEqual(legacy["fit"]["sha256"],
                         protocol["appendix_f_learned_detector"]["fit_source_sha256"])
        self.assertEqual(protocol["analysis"]["statistical_unit"].split(";")[0], "image")

    def test_bundle_digest_is_content_only_and_remotely_recomputable(self):
        records, digest = stage_bundle.describe_bundle()
        content_records = [
            {"bundle_path": row["bundle_path"], "size": row["size"],
             "sha256": row["sha256"]}
            for row in records
        ]
        expected = __import__("hashlib").sha256(
            json.dumps(content_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(digest, expected)
        mutated_provenance = [dict(row, source_path="/different/checkout/" + row["bundle_path"])
                              for row in records]
        mutated_content = [
            {"bundle_path": row["bundle_path"], "size": row["size"],
             "sha256": row["sha256"]}
            for row in mutated_provenance
        ]
        self.assertEqual(content_records, mutated_content)

    def test_pbs_has_full_digest_dependency_and_atomic_attempt_gates(self):
        script = (SOURCE / "katana_detector.pbs").read_text(encoding="utf-8")
        self.assertIn("full bundle digest mismatch", script)
        self.assertIn("reserve-attempt", script)
        self.assertIn("smoke-primary", script)
        self.assertNotIn("WM_ATTEMPT", script)
        self.assertNotIn("WM_SMOKE_MANIFEST", script)
        self.assertNotIn("WM_PYTHON", script)
        self.assertNotIn("WM_SHARED_DEPS", script)
        self.assertIn("verify-smoke", script)
        self.assertGreaterEqual(script.count("verify-bundle"), 2)
        self.assertIn("PYTHONDONTWRITEBYTECODE=1", script)

    def test_bundle_verifier_rejects_wrong_digest_missing_and_extra_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "bundle"
            root.mkdir()
            digest, _ = make_tiny_bundle(root)
            self.assertEqual(execution_contract.verify_bundle(root, digest), digest)
            with self.assertRaisesRegex(ValueError, "full bundle digest mismatch"):
                execution_contract.verify_bundle(root, "0" * 64)
            (root / "unexpected.txt").write_text("extra", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                execution_contract.verify_bundle(root, digest)
            (root / "unexpected.txt").unlink()
            (root / "detector.py").unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                execution_contract.verify_bundle(root, digest)

    def test_publication_is_exclusive_read_only_and_non_overwriting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            incoming = root / ".incoming-placeholder-one"
            incoming.mkdir()
            digest, _ = make_tiny_bundle(incoming)
            incoming_bound = root / f".incoming-{digest[:16]}-one"
            incoming.rename(incoming_bound)
            final = root / "bundles" / digest[:16]
            final.parent.mkdir()
            execution_contract.publish_bundle(incoming_bound, final, digest)
            self.assertEqual(execution_contract.verify_bundle(final, digest), digest)
            self.assertEqual(final.stat().st_mode & stat.S_IWUSR, 0)

            second = root / f".incoming-{digest[:16]}-two"
            shutil.copytree(final, second)
            for path in [second, *second.rglob("*")]:
                path.chmod(path.stat().st_mode | stat.S_IWUSR)
            with self.assertRaises(FileExistsError):
                execution_contract.publish_bundle(second, final, digest)
            self.assertEqual(execution_contract.verify_bundle(final, digest), digest)

    def test_fixed_attempt_ids_refuse_duplicate_formal(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_root = Path(temporary).resolve() / "runs"
            digest = "a" * 64
            first = execution_contract.reserve_attempt(run_root, digest, "formal")
            self.assertEqual(first.name, "formal-primary")
            with self.assertRaises(FileExistsError):
                execution_contract.reserve_attempt(run_root, digest, "formal")

    def test_runtime_fingerprint_mismatch_fails(self):
        first = {"python": "fixed", "numpy": "1"}
        execution_contract.compare_runtime_fingerprints(first, copy.deepcopy(first))
        with self.assertRaisesRegex(ValueError, "differs"):
            execution_contract.compare_runtime_fingerprints(
                first, {"python": "fixed", "numpy": "2"})

    def test_forged_or_tampered_smoke_evidence_cannot_unlock_formal(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            source_seed = base / "seed"
            source_seed.mkdir()
            digest, hashes = make_tiny_bundle(source_seed)
            smoke = base / "runs" / digest[:16] / "smoke-primary"
            smoke.mkdir(parents=True)
            shutil.copytree(source_seed, smoke / "source")
            (smoke / "result").mkdir()
            (smoke / "result" / "result.json").write_text(
                json.dumps(tiny_result(hashes)) + "\n", encoding="utf-8")
            fingerprint = {"schema": "fixture", "versions": {"numpy": "fixed"}}
            (smoke / "runtime-fingerprint.json").write_text(
                json.dumps(fingerprint) + "\n", encoding="utf-8")
            execution_contract.finalize_attempt(
                smoke, smoke / "source", digest, "smoke", "fixture-job")
            execution_contract.verify_smoke_evidence(smoke, digest, fingerprint)

            forged = {"status": "complete", "mode": "smoke", "bundle_sha256": digest}
            (smoke / "attempt-manifest.json").write_text(
                json.dumps(forged) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "attempt_id"):
                execution_contract.verify_smoke_evidence(smoke, digest, fingerprint)

            execution_contract.finalize_attempt(
                smoke, smoke / "source", digest, "smoke", "fixture-job")
            result_path = smoke / "result" / "result.json"
            result_path.write_text(result_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                execution_contract.verify_smoke_evidence(smoke, digest, fingerprint)

    def test_failed_formal_control_is_complete_uninterpretable(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary).resolve()
            source = base / "source"
            source.mkdir()
            digest, hashes = make_tiny_bundle(source)
            attempt = base / "runs" / digest[:16] / "formal-primary"
            (attempt / "result").mkdir(parents=True)
            (attempt / "result" / "result.json").write_text(
                json.dumps(tiny_result(hashes, mode="formal", controls_pass=False)) + "\n",
                encoding="utf-8")
            (attempt / "runtime-fingerprint.json").write_text(
                json.dumps({"schema": "fixture"}) + "\n", encoding="utf-8")
            record = execution_contract.finalize_attempt(
                attempt, source, digest, "formal", "fixture-job")
            self.assertEqual(record["status"], "complete_uninterpretable")
            gate = json.loads((attempt / "scientific-gate.json").read_text(encoding="utf-8"))
            self.assertEqual(gate["interpretability_status"], "failed_positive_control")


if __name__ == "__main__":
    unittest.main()
