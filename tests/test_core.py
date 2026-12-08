"""Regression tests for the data transformations and comparisons used in the paper."""
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch

from cross_cell import check_transfer
from tokki.data import CONDITIONS, WindowDataset
from tokki.metrics import profile_metrics
from tokki.training import evaluate


class CenterCodeProfile(torch.nn.Module):
    """A predictable model: the numerical label at each base is log(1 + its code)."""

    def forward(self, sequence):
        start = (sequence.shape[1] - 256) // 2
        return sequence[:, start:start + 256].float().log1p()


class WindowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "assay.h5"
        rng = np.random.default_rng(42)
        self.sequence = rng.integers(0, 4, (2, 2304), dtype=np.uint8)
        self.sequence[:, ::97] = 4
        self.center = self.sequence[:, 128:-128]
        with h5py.File(self.path, "w") as source:
            test = source.create_group("test")
            test.create_dataset("sequence", data=self.sequence)
            # The two replicate signals are 0 and 2x. Their average is x.
            replicates = np.zeros((2, 2, 2048), dtype=np.float32)
            replicates[:, 1] = 2 * self.center
            test.create_dataset("ip_raw_replicates", data=replicates)

    def test_average_replicates_before_log(self):
        data = WindowDataset(self.path, "test", "256-native")
        _, observed = next(data.batches(batch_size=2))
        expected = np.log1p(self.center.astype(np.float32))
        np.testing.assert_allclose(observed.numpy(), expected, rtol=1e-6)

    def test_stitch_all_conditions_in_original_window_order(self):
        for condition in CONDITIONS:
            with self.subTest(condition=condition):
                data = WindowDataset(self.path, "test", condition)
                tiles, _ = next(data.batches(batch_size=2))
                self.assertEqual(len(tiles), 16)
                offset = (tiles.shape[1] - 256) // 2
                stitched = tiles[:, offset:offset + 256].numpy().reshape(2, 2048)
                np.testing.assert_array_equal(stitched, self.center)
                scores = evaluate(CenterCodeProfile(), data, 1, "cpu", "fp32")
                self.assertEqual(scores["samples"], 2)
                self.assertEqual(scores["mse"], 0.0)
                self.assertAlmostEqual(scores["pearson"], 1.0)
                self.assertAlmostEqual(scores["lins_ccc"], 1.0)

    def test_shuffling_preserves_each_flanks_pairs_and_ambiguous_bases(self):
        native = WindowDataset(self.path, "test", "512-native")
        shuffled = WindowDataset(self.path, "test", "512-shuffled")
        original, _ = next(native.batches(2))
        control, _ = next(shuffled.batches(2))
        for flank in (slice(0, 128), slice(384, 512)):
            original_flanks = original[:, flank].numpy()
            shuffled_flanks = control[:, flank].numpy()
            self.assertFalse(np.array_equal(original_flanks, shuffled_flanks))
            for before, after in zip(original_flanks, shuffled_flanks):
                np.testing.assert_array_equal(before == 4, after == 4)
                np.testing.assert_array_equal(before[[0, -1]], after[[0, -1]])
                self.assertEqual(Counter(zip(before[:-1], before[1:])),
                                 Counter(zip(after[:-1], after[1:])))


class TransferAndMetricTests(unittest.TestCase):
    def test_transfer_excludes_source_chromosomes_and_requires_distinct_cells(self):
        source_assay = {"rbp": "QKI", "cell": "K562", "encode": "ENCODE3"}
        source = {"assay": source_assay, "chromosomes": {"train": ["chr2"], "validation": ["chr3"]}}
        target = dict(source_assay, cell="HepG2")
        check_transfer(source, target, ["chr1"])
        with self.assertRaisesRegex(ValueError, "different cell"):
            check_transfer(source, source_assay, ["chr1"])
        for chromosome in ("chr2", "chr3"):
            with self.subTest(chromosome=chromosome):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    check_transfer(source, target, [chromosome])

    def test_global_rank_and_constant_metrics(self):
        # Average ranks [1.5, 1.5, 3, 4] and [1, 2.5, 2.5, 4] give 5/6.
        p = np.array([[0, 0], [1, 2]])
        y = np.array([[0, 1], [1, 2]])
        self.assertAlmostEqual(profile_metrics(p, y)["spearman"], 5 / 6)
        constant = np.ones_like(y)
        scores = profile_metrics(constant, y)
        self.assertIsNone(scores["pearson"])
        self.assertIsNone(scores["spearman"])
        self.assertEqual(scores["lins_ccc"], 0.0)
        self.assertIsNone(profile_metrics(constant, constant)["lins_ccc"])


if __name__ == "__main__":
    unittest.main()
