import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from experiments import aluminium, crystal, local_data, masks, probes, registration


class ExperimentalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = cls.enterClassContext(local_data()) / "inputs"

    def inputs(self):
        if not self.folder.is_dir():
            self.skipTest("Set FIELDNET_REVISION_DATA to the experiment ZIP or directory")
        return self.folder

    def test_post_selection(self):
        df = masks.extract(
            self.inputs() / "fig05.pdf", pd.read_csv(self.inputs() / "fig09_contrasts.csv")
        )
        stats, values = masks.summarize(df)
        holdout = values[values["sample"] == "masks_2_3"]
        np.testing.assert_allclose(
            holdout.sort_values("metric").reduction_pct,
            [84.62276, 59.90064, 82.84906, 69.32196],
            atol=0.001,
        )
        ti = stats[
            (stats.method == "fieldnet_assisted") & (stats.metric == "I_M")
        ].iloc[0]
        self.assertEqual(ti.n, 32)
        np.testing.assert_allclose(
            [ti.mean_error, ti.sample_sd, ti.squared_mean_share_pct],
            [-0.062299, 0.564139, 1.243204],
            atol=1e-5,
        )

    def test_morphology(self):
        phase = np.load(self.inputs() / "ti64.npz")["phase"]
        items = probes.morphology(phase, pd.read_csv(self.inputs() / "fig04_points.csv"))
        self.assertEqual(
            tuple(items[["components", "complete", "recovered"]].sum()), (425, 125, 119)
        )
        np.testing.assert_allclose(
            np.mean([probes.mark(g).mean() for g in probes.windows(phase)]),
            24.0667371444,
            atol=1e-8,
        )

    def test_constant_and_layer(self):
        grid = np.ones((80, 96, 96), dtype="u1")
        self.assertFalse(probes.mark(grid).any())
        grid[1, :, :] = 2
        self.assertAlmostEqual(probes.mark(grid).mean(), 2000 / (3 * 79))
        self.assertEqual(probes.blocks(grid).shape, (5760, 128))
        self.assertFalse((probes.nearest(grid) == 2).any())

    def test_in718(self):
        with tempfile.TemporaryDirectory() as d:
            registration.run(self.inputs(), Path(d))
            row = pd.read_csv(Path(d) / "in718_registration.csv").iloc[0]
            self.assertEqual((row.pairs, row.zero_minimum), (79, 62))
            np.testing.assert_allclose(
                [row.archived_full, row.archived_interior, row.minimum_interior],
                [3.38766517, 3.36578122, 2.96580643],
                atol=1e-7,
            )

    def test_thresholds_and_symmetry(self):
        a = np.zeros((5, 1, 1, 3))
        a[:, 0, 0, 0] = np.deg2rad([0, 9, 14, 16, 90])
        q, c, v = crystal.orientation(a, np.ones(a.shape[:3], bool))
        np.testing.assert_array_equal(c[:, 0, 0], [True, True, False, False, True])
        np.testing.assert_array_equal(
            crystal.high_angle(q[:, :1], q)[:, 0, 0], [False, False, False, True, False]
        )

    def test_resampling_and_halo(self):
        rng = np.random.default_rng(38)
        shape = (13, 11, 19)
        e = rng.random((*shape, 3), dtype="f4")
        valid = rng.random(shape) > 0.1
        step = (0.75, 1.0, 0.75)
        with (
            tempfile.TemporaryDirectory() as directory,
            h5py.File(Path(directory) / "fixture.h5", "w") as f,
        ):
            eu = f.create_dataset("euler", data=e)
            ph = f.create_dataset("phase", data=valid[..., None])
            actual, counts = aluminium.accumulate(eu, ph, step, chunk_size=3)
            field = crystal.orientation(e, valid)
            np.testing.assert_allclose(actual, crystal.density(field, step))
            np.testing.assert_array_equal(counts, crystal.shifts(field))
            target = (9, 11, 12)
            for pos in aluminium.PLACEMENTS:
                actual, _ = aluminium.accumulate(
                    eu, ph, step, target, pos, chunk_size=4
                )
                grid = np.ix_(*aluminium.indices(shape, step, target, pos))
                expected = crystal.density(
                    crystal.orientation(e[grid], valid[grid]), (1.0, 1.0, 1.0)
                )
                np.testing.assert_allclose(actual, expected)

    def test_table_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            aluminium.run(self.inputs(), dest)
            table = pd.read_csv(dest / "aa6014_table2.csv")
            np.testing.assert_allclose(
                table[table.population == "total"][["normal", "in_plane", "depth"]],
                [[11.06, 0.30, 10.76], [11.23, 0.25, 10.98]],
                atol=0.005,
            )
            pos = pd.read_csv(dest / "aa6014_placements.csv")
            self.assertEqual(len(pos), 25)
            self.assertTrue(pos.ranking_preserved.all())
            np.testing.assert_allclose(
                pos.loc[0, ["normal_share_pct", "depth_share_pct"]].astype(float),
                [57.6, 23.4],
                atol=0.05,
            )
            checks = pd.read_csv(dest / "aa6014_registration.csv")
            np.testing.assert_array_equal(checks.unique_zero, [539, 546])


if __name__ == "__main__":
    unittest.main()
