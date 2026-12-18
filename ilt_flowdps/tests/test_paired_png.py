"""CPU data-contract tests. Fixtures remain under work/ for inspection."""

import hashlib
from pathlib import Path
import unittest
import uuid

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from ilt_flowdps.data.paired_png import PairedPngDataset


class PairedPngTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("work/sft_cpu_tests") / uuid.uuid4().hex
        self.masks = self.root / "masks"
        self.targets = self.root / "targets"
        self.masks.mkdir(parents=True)
        self.targets.mkdir()

    def write_pair(self, name="a.png", *, mask=None, target=None):
        if mask is None:
            mask = np.full((32, 32), 255, dtype=np.uint8)
            mask[8:24, 12:20] = 0
        if target is None:
            target = mask.copy()
        for root, array in ((self.masks, mask), (self.targets, target)):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array).save(path)

    def test_batch_polarity_relative_ids_and_inputs_unchanged(self):
        self.write_pair("nested/b.png")
        self.write_pair("a.png")
        path = self.masks / "a.png"
        original = hashlib.sha256(path.read_bytes()).hexdigest()
        dataset = PairedPngDataset(self.masks, self.targets, image_size=32)
        batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
        self.assertEqual(batch["sample_id"], ["a", "nested/b"])
        self.assertEqual(tuple(batch["image"].shape), (2, 1, 32, 32))
        self.assertEqual(batch["image"].dtype, torch.float32)
        self.assertEqual(float(batch["image"][0, 0, 10, 15]), -1)
        self.assertEqual(float(batch["image"][0, 0, 0, 0]), 1)
        self.assertEqual(float(batch["target"][0, 0, 10, 15]), 1)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), original)
        before = dataset.fingerprint()
        self.write_pair("a.png", target=np.zeros((32, 32), dtype=np.uint8))
        self.assertNotEqual(dataset.fingerprint(), before)

    def test_missing_pairs_and_duplicate_ids_are_rejected(self):
        self.write_pair()
        Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(self.masks / "extra.png")
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            PairedPngDataset(self.masks, self.targets, image_size=32)

    def test_shape_gray_and_color_are_not_silently_converted(self):
        for array in (np.zeros((16, 16), dtype=np.uint8),
                      np.full((32, 32), 128, dtype=np.uint8),
                      np.zeros((32, 32, 3), dtype=np.uint8)):
            self.write_pair(mask=array)
            dataset = PairedPngDataset(self.masks, self.targets, image_size=32)
            with self.assertRaises(ValueError):
                dataset[0]

    def test_explicit_suffix_pairing_and_grayscale_target(self):
        mask = np.zeros((32, 32), dtype=np.uint8)
        Image.fromarray(mask).save(self.masks / "a_mask.png")
        Image.fromarray(np.full((32, 32), 128, dtype=np.uint8)).save(self.targets / "a_print.png")
        dataset = PairedPngDataset(self.masks, self.targets, image_size=32,
                                  mask_suffix="_mask", target_suffix="_print",
                                  binary_target=False)
        self.assertEqual(dataset[0]["sample_id"], "a")
        self.assertAlmostEqual(float(dataset[0]["target"].mean()), 1 - 128 / 255, places=6)

    def test_number_pairing_matches_prefixes_padding_and_sorts_numerically(self):
        pixels = np.zeros((32, 32), dtype=np.uint8)
        for mask_name, target_name in (("mask_00011.png", "layout_11.png"),
                                       ("mask_8.png", "layout_00008.png"),
                                       ("mask_00002.png", "layout_00002.png")):
            Image.fromarray(pixels).save(self.masks / mask_name)
            Image.fromarray(pixels).save(self.targets / target_name)
        dataset = PairedPngDataset(self.masks, self.targets, image_size=32, pairing="number")
        self.assertEqual(dataset.ids, ["2", "8", "11"])
        self.assertEqual(Path(dataset[1]["mask_path"]).name, "mask_8.png")
        self.assertEqual(Path(dataset[1]["target_path"]).name, "layout_00008.png")

    def test_number_pairing_rejects_duplicates(self):
        pixels = np.zeros((32, 32), dtype=np.uint8)
        for name in ("mask_00008.png", "another_8.png"):
            Image.fromarray(pixels).save(self.masks / name)
        Image.fromarray(pixels).save(self.targets / "layout_00008.png")
        with self.assertRaisesRegex(ValueError, "Duplicate PNG sample ID '8'"):
            PairedPngDataset(self.masks, self.targets, image_size=32, pairing="number")

    def test_number_pairing_does_not_zip_different_numbers(self):
        pixels = np.zeros((32, 32), dtype=np.uint8)
        Image.fromarray(pixels).save(self.masks / "mask_00011.png")
        Image.fromarray(pixels).save(self.targets / "layout_00008.png")
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            PairedPngDataset(self.masks, self.targets, image_size=32, pairing="number")

    def test_number_pairing_rejects_filenames_without_a_final_number(self):
        self.write_pair("layout.png")
        with self.assertRaisesRegex(ValueError, "numeric sample ID"):
            PairedPngDataset(self.masks, self.targets, image_size=32, pairing="number")


if __name__ == "__main__":
    unittest.main()
