import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import analyze
import integrity
import modulation
import run_regeneration as regen
import run_revision as base
import verify_result

HERE = Path(__file__).resolve().parent


class RegenerationTests(unittest.TestCase):
    @staticmethod
    def runtime_fixture():
        return {"python_version": "3.11.9", "python_implementation": "CPython",
                "packages": {name: "fixture-version" for name in integrity.RUNTIME_PACKAGES}}

    def test_runtime_requires_all_versions_and_binds_formal_to_smoke(self):
        runtime = self.runtime_fixture()
        integrity.require_same_runtime(runtime, self.runtime_fixture())
        changed = self.runtime_fixture()
        changed["packages"]["diffusers"] = "changed-version"
        with self.assertRaisesRegex(ValueError, "Smoke runtime differs"):
            integrity.require_same_runtime(runtime, changed)
        changed["packages"]["diffusers"] = None
        with self.assertRaisesRegex(ValueError, "Missing regeneration runtime"):
            integrity.validate_runtime(changed)
        with patch.object(base, "package_versions", return_value={k: "fixture-version" for k in integrity.RUNTIME_PACKAGES if k != "torchvision"}), patch.object(
                integrity.importlib.metadata, "version", return_value="fixture-version"):
            self.assertEqual(set(integrity.runtime_fingerprint()["packages"]), set(integrity.RUNTIME_PACKAGES))

    def test_selection_and_method_blind_seed(self):
        self.assertEqual(len([x for k in range(8) for x in regen.selected_cases("formal", k)]), 32)
        self.assertEqual(regen.selected_cases("smoke", 10), [(10, 20)])
        for mode, key in (("formal", 10), ("smoke", 0)):
            with self.assertRaises(ValueError):
                regen.selected_cases(mode, key)
        self.assertEqual(regen.attack_seed("k00-p000", .1), regen.attack_seed("k00-p000", .1))
        self.assertNotEqual(regen.attack_seed("k00-p000", .1), regen.attack_seed("k00-p000", .3))

    def test_pixel_metrics_closed_form(self):
        a = np.full((512, 512, 3), 64, np.uint8)
        b = np.full_like(a, 128)
        result = regen.image_metrics(a, b)
        self.assertAlmostEqual(result["psnr_db"], -20*np.log10(64/255))
        expected = (2*(64/255)*(128/255)+.01**2)/((64/255)**2+(128/255)**2+.01**2)
        self.assertAlmostEqual(result["ssim"], expected)
        same = regen.image_metrics(a, a)
        self.assertIsNone(same["psnr_db"])
        self.assertTrue(same["identical_pixels"])
        self.assertAlmostEqual(same["ssim"], 1)

    def make_parent(self, root):
        config = base.read_json(HERE / "parent_protocol.json")
        cases = [base.case_inputs(config, "sd15", "test", 0, p)[0] for p in range(8)]
        identity = {"config_semantic_sha256": base.digest_json(config),
                    "config_sha256": base.sha256_file(HERE / "parent_protocol.json"),
                    "source_sha256": base.source_hashes(), "protocol_version": base.PROTOCOL_VERSION,
                    "model_label": "sd15", "split": "test", "case_start": 0, "case_count": 8,
                    "cases": cases, "model": config["models"]["sd15"]}
        run = root / "sd15-test-0-8-a1"
        source = run / "cases/k00-p000/half_normal/source"
        generation = source.parent / "generation"
        source.mkdir(parents=True)
        generation.mkdir()
        identity_hash = base.digest_json(identity)
        base.write_json(run / "run_manifest.json", {"identity": identity, "identity_sha256": identity_hash})
        (run / "records.jsonl").write_text("fixture\n")
        base.write_json(run / "complete.json", {"status": "completed", "identity_sha256": identity_hash,
                         "rows": 160, "records_sha256": base.sha256_file(run / "records.jsonl")})
        descriptor, key, nonce, message = base.case_inputs(config, "sd15", "test", 0, 0)
        latent, state = modulation.encode("half_normal", message, key, nonce, descriptor["amplitude_seed"])
        np.savez_compressed(source / "source.npz", original=latent, message=message)
        base.write_json(source / "decoder-state.json", state)
        base.write_json(source / "metadata.json", {
            "input_sha256": base.digest_json({"run": identity_hash, "case": descriptor, "method": "half_normal"}),
            "files": {name: base.sha256_file(source / name) for name in ("source.npz", "decoder-state.json")}})
        Image.new("RGB", (512, 512), (80, 90, 100)).save(generation / "original.png")
        base.write_json(generation / "metadata.json", {
            "input_sha256": base.digest_json({"source": base.sha256_file(source / "metadata.json"),
                                             "prompt": descriptor["prompt"], "seed": descriptor["generation_seed"]}),
            "files": {"original.png": base.sha256_file(generation / "original.png")}, "safety_flag": False})
        return run, source, generation

    def test_parent_binds_descriptor_source_and_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, source, generation = self.make_parent(root)
            out = integrity.parent_inputs(root, "formal", 0, 0, "half_normal")
            self.assertEqual(out[0]["case_id"], "k00-p000")
            meta = base.read_json(generation / "metadata.json")
            meta["input_sha256"] = "0"*64
            base.write_json(generation / "metadata.json", meta)
            with self.assertRaisesRegex(ValueError, "input hash"):
                integrity.parent_inputs(root, "formal", 0, 0, "half_normal")

    def test_parent_rejects_mutated_manifest_and_false_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, _, _ = self.make_parent(root)
            manifest = base.read_json(run / "run_manifest.json")
            manifest["identity"]["cases"][0]["prompt"] = "changed prompt"
            manifest["identity_sha256"] = base.digest_json(manifest["identity"])
            base.write_json(run / "run_manifest.json", manifest)
            complete = base.read_json(run / "complete.json")
            complete["identity_sha256"] = manifest["identity_sha256"]
            base.write_json(run / "complete.json", complete)
            with self.assertRaisesRegex(ValueError, "descriptors"):
                integrity.parent_inputs(root, "formal", 0, 0, "half_normal")

    def test_parent_rejects_altered_state_even_after_file_rehash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, source, _ = self.make_parent(root)
            state = base.read_json(source / "decoder-state.json")
            state["nonce_hex"] = "0"*24
            base.write_json(source / "decoder-state.json", state)
            meta = base.read_json(source / "metadata.json")
            meta["files"]["decoder-state.json"] = base.sha256_file(source / "decoder-state.json")
            base.write_json(source / "metadata.json", meta)
            with self.assertRaisesRegex(ValueError, "decoder identity"):
                integrity.parent_inputs(root, "formal", 0, 0, "half_normal")

    def test_crossed_bootstrap_pairing_and_safe_denominators(self):
        rows = []
        for k in range(8):
            for p in (0, 4, 8, 12):
                for m in ("half_normal", "esm"):
                    for s in (.1, .3):
                        erased = k == 0 and p == 0 and m == "esm"
                        rows.append({"key_index": k, "prompt_index": p, "method": m, "strength": s,
                                     "status": "attack_erasure" if erased else "decoded",
                                     "delivered_native_bit_accuracy": 0 if erased else .8,
                                     "delivered_native_exact": False,
                                     "psnr_db": None if erased else 20., "ssim": None if erased else .8,
                                     "lpips": None if erased else .2})
        report = analyze.summarize(rows)["results"]
        esm = report[1]
        self.assertEqual(esm["delivered_native_bit_accuracy"]["n"], 32)
        self.assertAlmostEqual(esm["delivered_native_bit_accuracy"]["mean"], 31*.8/32)
        self.assertEqual(esm["lpips"]["n"], 31)
        self.assertEqual(report[2]["lpips"]["n"], 31)
        self.assertEqual(report[2]["lpips"]["ci95"], [0., 0.])
        with self.assertRaises(ValueError):
            analyze.summarize(rows + [rows[0]])

    def test_bootstrap_empty_quality(self):
        indices = (np.zeros((5000, 8), int), np.zeros((5000, 4), int))
        self.assertIsNone(analyze.interval(np.full((8, 4), np.nan), indices)["mean"])
        constant = analyze.interval(np.full((8, 4), .25), indices)
        self.assertEqual(constant["ci95"], [.25, .25])

    def test_asset_corruption_is_rejected_before_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pin = base.read_json(HERE / "metric_assets_pin.json")
            pin["squeezenet_sha256"] = "0"*64
            base.write_json(root / "asset-manifest.json", pin)
            with self.assertRaisesRegex(ValueError, "asset pin"):
                integrity.verify_assets(root)

    def test_missing_complete_is_not_a_finished_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base.write_json(root / "manifest.json", {})
            base.write_json(root / "results.json", {})
            with self.assertRaises(FileNotFoundError):
                verify_result.verify_run(root, root)

    def make_result(self, root):
        config = base.read_json(HERE / "parent_protocol.json")
        descriptor, key, nonce, message = base.case_inputs(config, "sd15", "smoke", 10, 20)
        original_path = root / "original.png"
        original = Image.new("RGB", (512, 512), (80, 90, 100))
        changed = Image.new("RGB", (512, 512), (90, 90, 100))
        original.save(original_path)
        original_hash = base.sha256_file(original_path)
        source, generation = {"files": {"source.npz": "fixture"}}, {"files": {"original.png": original_hash}, "safety_flag": False}
        parents, rows = {}, []
        for method in ("half_normal", "esm"):
            latent, state = modulation.encode(method, message, key, nonce, descriptor["amplitude_seed"])
            parents[method] = (descriptor, message, state, original_path, source, generation, "parent-identity")
            for strength in (.1, .3):
                cell = root / descriptor["case_id"] / method / str(strength)
                cell.mkdir(parents=True)
                changed.save(cell / "attacked.png")
                np.savez_compressed(cell / "recovered.npz", recovered=latent)
                row = {"case_id": descriptor["case_id"], "key_index": 10, "prompt_index": 20,
                       "method": method, "strength": strength, "attack_seed": regen.attack_seed(descriptor["case_id"], strength),
                       "source_safety_flag": False, "safety_flag": False, "parent_identity": "parent-identity",
                       "source_checkpoint": source["files"], "original_sha256": original_hash,
                       "status": "decoded", "regeneration_seconds": 0., "inversion_seconds": 0., "lpips": .1,
                       "attacked_sha256": base.sha256_file(cell / "attacked.png"),
                       "recovered_sha256": base.sha256_file(cell / "recovered.npz"),
                       **regen.image_metrics(original, changed), **base.evaluate_predictions(modulation.decode(method, latent, state), message)}
                base.write_json(cell / "record.json", row)
                rows.append(row)
        pin = base.read_json(HERE / "metric_assets_pin.json")
        base.write_json(root / "manifest.json", {"mode": "smoke", "key": 10, "protocol": base.read_json(HERE / "protocol.json"),
                       "source_digest": "fixture", "model": {}, "runtime": self.runtime_fixture(),
                       "assets": {"package": pin["packages"][0], "squeezenet_sha256": pin["squeezenet_sha256"]}})
        base.write_json(root / "results.json", {"mode": "smoke", "status": "complete", "expected_records": 4, "records": rows})
        self.complete_result(root)
        return parents, rows

    def complete_result(self, root):
        base.write_json(root / "complete.json", {"records": 4, "results_sha256": base.sha256_file(root / "results.json"),
                       "manifest_sha256": base.sha256_file(root / "manifest.json")})

    def test_raw_verifier_recomputes_real_payloads_and_detects_forged_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parents, rows = self.make_result(root)
            with patch.object(integrity, "bundle_digest", return_value="fixture"), patch.object(
                    integrity, "parent_inputs", side_effect=lambda r, mode, k, p, method, model: parents[method]):
                self.assertEqual(verify_result.verify_run(root, root, "smoke")["records"], 4)
                rows[0]["delivered_native_bit_accuracy"] = .5
                cell = root / rows[0]["case_id"] / rows[0]["method"] / str(rows[0]["strength"])
                base.write_json(cell / "record.json", rows[0])
                results = base.read_json(root / "results.json")
                results["records"] = rows
                base.write_json(root / "results.json", results)
                self.complete_result(root)
                with self.assertRaisesRegex(ValueError, "Recomputed decoding"):
                    verify_result.verify_run(root, root, "smoke")

    def test_raw_verifier_rejects_invalid_lpips(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parents, rows = self.make_result(root)
            with patch.object(integrity, "bundle_digest", return_value="fixture"), patch.object(
                    integrity, "parent_inputs", side_effect=lambda r, mode, k, p, method, model: parents[method]):
                rows[0]["lpips"] = -1.
                cell = root / rows[0]["case_id"] / rows[0]["method"] / str(rows[0]["strength"])
                base.write_json(cell / "record.json", rows[0])
                results = base.read_json(root / "results.json")
                results["records"] = rows
                base.write_json(root / "results.json", results)
                self.complete_result(root)
                with self.assertRaisesRegex(ValueError, "Invalid LPIPS"):
                    verify_result.verify_run(root, root, "smoke")


if __name__ == "__main__":
    unittest.main()
