import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.models import EfficientNet_B0_Weights

from src.dataset.calibration import assign_roles, read_roles, validation_groups, write_roles
from src.dataset.loaders import PrepareImage, build_loaders, class_statistics
from src.dataset.realwaste import RealWasteDataset, Sample, read_catalog
from src.dataset.transforms import EfficientNetInput, build_transforms

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/data_pipeline.yaml"
MANIFESTS = ROOT / "manifests"
REAL_DATA = ROOT / "datasets/raw/realwaste/realwaste-main/RealWaste"


class TransformsTest(unittest.TestCase):
    def test_rgb_letterbox_and_imagenet_normalization(self):
        image = np.full((30, 60, 3), (255, 0, 0), dtype=np.uint8)
        transform = EfficientNetInput()
        tensor = transform(image)
        reference = EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()
        mean, std = torch.tensor(reference.mean), torch.tensor(reference.std)
        self.assertEqual(tensor.shape, (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)
        torch.testing.assert_close(tensor[:, 112, 112], (torch.tensor([1, 0, 0]) - mean) / std)
        self.assertTrue((tensor[:, 0, 112].abs() < 0.01).all().item())
        self.assertTrue((tensor[:, 55, 112].abs() < 0.01).all().item())
        torch.testing.assert_close(tensor[:, 56, 112], tensor[:, 112, 112])
        torch.testing.assert_close(tensor[:, 167, 112], tensor[:, 112, 112])
        self.assertTrue((tensor[:, 168, 112].abs() < 0.01).all().item())

    def test_training_flip_and_deterministic_evaluation(self):
        image = np.zeros((35, 18, 3), dtype=np.uint8)
        image[:, :9, 0] = 255
        image[:, 9:, 2] = 255
        transforms = build_transforms(flip_probability=1.0)
        normal = transforms["validation"](image)
        torch.testing.assert_close(transforms["train"](image), normal.flip(-1))
        torch.testing.assert_close(transforms["validation"](image), normal, atol=0, rtol=0)
        torch.testing.assert_close(transforms["test"](image), normal, atol=0, rtol=0)

    def test_hybrid_callback_receives_rgb_and_shares_tensor_contract(self):
        image = np.zeros((11, 51, 3), dtype=np.uint8)

        def enhance(rgb):
            self.assertEqual(rgb.mode, "RGB")
            return np.full((11, 51, 3), (0, 255, 0), dtype=np.uint8)

        transform = EfficientNetInput()
        tensor = PrepareImage(transform, enhance)(image)
        expected = transform(np.full((11, 51, 3), (0, 255, 0), dtype=np.uint8))
        torch.testing.assert_close(tensor, expected)

    def test_invalid_array_inputs_are_rejected(self):
        for array in (np.zeros((2, 2)), np.zeros((0, 2, 3), dtype=np.uint8),
                      np.zeros((2, 2, 3), dtype=np.float32)):
            with self.subTest(shape=array.shape, dtype=array.dtype):
                with self.assertRaisesRegex(ValueError, "uint8 RGB"):
                    EfficientNetInput()(array)


class DatasetFixtureTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "configs/data.yaml"
        self.config.parent.mkdir()
        path_names = ("dataset", "manifest", "metadata", "classes", "groups", "roles")
        paths = {key: key for key in path_names}
        self.config.write_text(yaml.safe_dump({
            "paths": paths, "seed": 42, "train_horizontal_flip": 0.5,
            "calibration_percent": 30,
            "loader": {"batch_size": 4, "num_workers": 0, "pin_memory_if_cuda": False},
        }), encoding="utf-8")
        classes = {f"Class {index}": index for index in range(9)}
        (self.root / "classes").write_text(json.dumps(classes), encoding="utf-8")
        manifest = self.root / "manifest"
        split_counts = Counter()
        with manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("relative_path", "class_name", "class_id", "split"))
            for label, index in classes.items():
                folder = self.root / "dataset" / label
                folder.mkdir(parents=True)
                for split, amount in (("train", 1), ("validation", 4), ("test", 1)):
                    for number in range(amount):
                        filename = f"{split}_{number}.png"
                        Image.new("L", (24, 12), 128).save(folder / filename)
                        writer.writerow((f"{label}/{filename}", label, index, split))
                        split_counts[split] += 1
        (self.root / "metadata").write_text(json.dumps({
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "split_totals": dict(split_counts), "class_to_id": classes,
        }), encoding="utf-8")
        (self.root / "groups").write_text(
            "group_id,relative_path,split\n"
            "G1,Class 0/validation_0.png,validation\n"
            "G1,Class 1/validation_0.png,validation\n", encoding="utf-8",
        )
        self.samples, self.classes = read_catalog(
            manifest, self.root / "classes", self.root / "metadata",
        )
        self.validation = [sample for sample in self.samples if sample.split == "validation"]
        self.groups = validation_groups(self.samples, self.root / "groups")
        self.roles = assign_roles(self.validation, self.groups)
        write_roles(self.root / "roles", self.roles)

    def test_grayscale_decoding_and_scalar_target(self):
        def inspect(image):
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.getpixel((0, 0)), (128, 128, 128))
            return EfficientNetInput()(image)

        sample = self.samples[6]
        item = RealWasteDataset(self.root / "dataset", [sample], inspect)[0]
        self.assertEqual(item["image"].shape, (3, 224, 224))
        self.assertEqual(item["target"].shape, ())
        self.assertEqual(item["target"].dtype, torch.long)
        self.assertEqual(item["target"].item(), sample.class_id)
        self.assertEqual(item["sample_id"], sample.relative_path)

    def test_image_read_failure_names_the_sample(self):
        bad = self.root / "dataset/Class 0/bad.png"
        bad.write_bytes(b"not an image")
        dataset = RealWasteDataset(
            self.root / "dataset", [Sample("Class 0/bad.png", 0, "train")], EfficientNetInput(),
        )
        with self.assertRaisesRegex(OSError, "bad.png"):
            dataset[0]

    def test_grouped_split_reproduces_and_covers_all_classes(self):
        self.assertEqual(assign_roles(self.validation, self.groups), self.roles)
        self.assertEqual(Counter(self.roles.values()), {"selection": 25, "calibration": 11})
        self.assertEqual(len({self.roles[path] for path in self.groups[0]}), 1)
        for role in ("selection", "calibration"):
            self.assertEqual(
                {sample.class_id for sample in self.validation
                 if self.roles[sample.relative_path] == role}, set(range(9)),
            )

    def test_rejects_modified_manifest_and_accepts_windows_line_endings(self):
        manifest = self.root / "manifest"
        original = manifest.read_bytes()
        manifest.write_bytes(original.replace(b"\n", b"\r\n"))
        args = (manifest, self.root / "classes", self.root / "metadata")
        self.assertEqual(read_catalog(*args)[0], self.samples)
        manifest.write_bytes(original.replace(b",train\n", b",test\n", 1))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_catalog(*args)

    def test_rejects_validation_role_leakage(self):
        roles = self.roles.copy()
        first, second = self.groups[0]
        roles[second] = "selection" if roles[first] == "calibration" else "calibration"
        path = self.root / "bad_roles"
        write_roles(path, roles)
        with self.assertRaisesRegex(ValueError, "group crosses"):
            read_roles(path, self.validation, self.groups)

    def test_batch_shapes_counts_and_final_partial_batch(self):
        loaders, stats = build_loaders(self.config)
        self.assertEqual(
            {name: len(loader) for name, loader in loaders.items()},
            {"train": 3, "selection": 7, "calibration": 3, "test": 3},
        )
        batches = list(loaders["test"])
        self.assertEqual([batch["image"].shape[0] for batch in batches], [4, 4, 1])
        self.assertEqual(batches[0]["image"].shape, (4, 3, 224, 224))
        self.assertEqual(batches[0]["target"].shape, (4,))
        self.assertEqual(batches[0]["target"].dtype, torch.long)
        self.assertEqual(batches[-1]["target"].tolist(), [8])
        self.assertEqual(len({sample for batch in batches for sample in batch["sample_id"]}), 9)
        self.assertEqual(stats["Class 0"]["candidate_weight"], 1)

    def test_training_order_is_seeded_and_eval_is_sequential(self):
        first, _ = build_loaders(self.config)
        second, _ = build_loaders(self.config)
        self.assertEqual(list(first["train"].sampler), list(second["train"].sampler))
        self.assertEqual(list(first["selection"].sampler), list(range(25)))

    def test_weight_suggestion_uses_train_counts_only(self):
        samples = [*self.samples, Sample("Class 0/extra.png", 0, "train")]
        stats = class_statistics(samples, self.classes)
        self.assertEqual(stats["Class 0"]["count"], 2)
        self.assertAlmostEqual(stats["Class 0"]["candidate_weight"], 10 / 18)
        self.assertAlmostEqual(stats["Class 1"]["candidate_weight"], 10 / 9)


class RealWasteManifestTest(unittest.TestCase):
    def test_frozen_real_manifest_and_role_reproduction(self):
        samples, classes = read_catalog(
            MANIFESTS / "realwaste_v1.csv", MANIFESTS / "realwaste_v1_classes.json",
            MANIFESTS / "realwaste_v1_metadata.json",
        )
        self.assertEqual(Counter(item.split for item in samples),
                         {"train": 3326, "validation": 713, "test": 713})
        self.assertEqual(list(classes.values()), list(range(9)))
        validation = [item for item in samples if item.split == "validation"]
        groups = validation_groups(samples, MANIFESTS / "realwaste_v1_groups.csv")
        frozen = read_roles(MANIFESTS / "realwaste_v1_validation_roles.csv", validation, groups)
        self.assertEqual(Counter(frozen.values()), {"selection": 499, "calibration": 214})
        self.assertEqual(assign_roles(validation, groups), frozen)

    @unittest.skipUnless(REAL_DATA.is_dir(), "Extracted RealWaste is absent")
    def test_real_batches_and_non_square_crop(self):
        loaders, stats = build_loaders(CONFIG, num_workers=0)
        self.assertEqual({name: len(loader) for name, loader in loaders.items()},
                         {"train": 104, "selection": 16, "calibration": 7, "test": 23})
        for role, loader in loaders.items():
            with self.subTest(role=role):
                batch = next(iter(loader))
                self.assertEqual(batch["image"].shape, (32, 3, 224, 224))
                self.assertEqual(batch["target"].shape, (32,))
                self.assertTrue(((batch["target"] >= 0) & (batch["target"] < 9)).all().item())
                self.assertTrue(torch.isfinite(batch["image"]).all().item())
        self.assertEqual(stats["Plastic"]["count"], 645)
        self.assertEqual(stats["Textile Trash"]["count"], 222)
        photo = REAL_DATA / "Plastic/Plastic_1.jpg"
        with Image.open(photo) as image:
            crop = np.asarray(image.convert("RGB").crop((0, 0, 300, 180)))
        self.assertEqual(EfficientNetInput()(crop).shape, (3, 224, 224))


if __name__ == "__main__":
    unittest.main()
